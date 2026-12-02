"""Freeze independent manual target-face references and score aligned crop evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "iemocap"))
from native_3dcnn import CANONICAL_SHA256, clip_indices, decode, file_sha256, resize_panel, speaker_panel  # noqa: E402

MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
SEED = "iemocap-face-crop-review-20261202-v1"
ROLES = ("train", "validation")
FRACTIONS = (.15, .50, .85)
REFERENCE = HERE.parent / "formal/iemocap/reference_48px.json"
MANIFEST = ROOT / "features_reconstructed/train_validation_input_manifest.jsonl"
CANONICAL = ROOT / "canonical_split/canonical_split_manifest.json"
FFMPEG = ROOT / ("features_reconstructed/assets/visual/venv/lib/python3.10/site-packages/"
                 "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
DETECTOR = ROOT / "features_reconstructed/assets/visual/face_detection_yunet_2023mar.onnx"
BLIND = HERE / "blind_face_reference.json"
BLIND_SHA = "67156656c9d47e4a14909af6e59531b778e7ee8b411d626c4584368bc2564202"
W, H = 512, 288
GRID_BOUNDS = (16, 200)
FIELDS = (
    "split", "session", "dialogue_id", "utterance_id", "utterance_index", "case", "frame_index",
    "frame_sha256", "video_sha256", "media_start_seconds", "media_end_seconds", "speaker", "target_panel",
    "reference_status", "reference_face_x1", "reference_face_y1", "reference_face_x2", "reference_face_y2",
    "forehead_x", "forehead_y", "eyes_x", "eyes_y", "mouth_x", "mouth_y", "reference_note",
    "A_target_face_present", "A_full_face_retained", "A_face_width_px", "A_face_height_px",
    "face_frame_state", "face_frame_reason", "candidate_count", "plausible_count", "utterance_valid",
    "utterance_missing_reason", "participates_in_aligned_window", "selected_bbox_x", "selected_bbox_y",
    "selected_bbox_w", "selected_bbox_h", "reference_iou", "target_match",
    "B_geometry_retained", "B_forehead_retained", "B_eyes_retained", "B_mouth_retained",
    "B_face_width_px", "B_face_height_px", "C_geometry_retained", "C_forehead_retained",
    "C_eyes_retained", "C_mouth_retained", "C_face_width_px", "C_face_height_px",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, content):
    with path.open("x", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def order(*keys):
    return sha(json.dumps([SEED, *keys], separators=(",", ":")).encode())


def locked_rows():
    if file_sha256(MANIFEST) != MANIFEST_SHA256 or file_sha256(CANONICAL) != CANONICAL_SHA256:
        raise ValueError("Canonical Train/Validation manifest hash changed")
    grouped = {split: {} for split in ROLES}
    splits = json.loads(CANONICAL.read_bytes())["datasets"]["IEMOCAP"]["splits"]
    ids = {split: set(splits[split]["dialogue_ids"]) for split in ROLES}
    with MANIFEST.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            split = row["split"]
            if split not in grouped:
                raise ValueError("Raw audit accepts only Train and Validation")
            if row["dataset"] != "IEMOCAP":
                continue
            dialogue = row["dialogue_id"]
            if dialogue not in ids[split]:
                raise ValueError(f"Dialogue outside the declared role: {dialogue}")
            key = (dialogue, row["utterance_id"])
            if key in grouped[split]:
                raise ValueError(f"Duplicate utterance: {key}")
            marker = re.fullmatch(r"(Ses0[1-4])([FM])_.+", dialogue)
            turn = re.fullmatch(re.escape(dialogue) + r"_([FM])\d+", row["utterance_id"])
            if not marker or not turn or row["speaker"] != turn[1]:
                raise ValueError(f"Malformed IEMOCAP speaker role: {key}")
            row["session"] = marker[1]
            row["target_panel"] = "left" if marker[2] == turn[1] else "right"
            grouped[split][key] = row
    if any({key[0] for key in grouped[split]} != ids[split] for split in ROLES):
        raise ValueError("Dialogue IDs are missing from TV metadata")
    return grouped


def sample_rows(grouped):
    selected = {}
    for split in ROLES:
        pool = grouped[split].values()
        chosen_dialogues = set()
        for session in ("Ses01", "Ses02", "Ses03", "Ses04"):
            session_rows = [r for r in pool if r["session"] == session]
            total = 4 if split == "train" else len({r["dialogue_id"] for r in session_rows})
            sides = ("left", "right") if order(split, session).startswith(tuple("01234567")) else ("right", "left")
            for sample in range(total):
                side = sides[sample % 2]
                candidates = [r for r in session_rows if r["dialogue_id"] not in chosen_dialogues]
                row = min(candidates, key=lambda r: (
                    r["target_panel"] != side,
                    order(split, session, sample, r["dialogue_id"], r["utterance_id"]),
                ))
                chosen_dialogues.add(row["dialogue_id"])
                case = ("tr" if split == "train" else "va") + f"{1 + sum(x['split'] == split for x in selected.values()):02d}"
                selected[case] = row
    return selected


def caption(raw, index):
    return f'{raw["case"]} k{index}  {raw["session"]} {raw["speaker"]}  {raw["target_panel"]}'


def make_tile(raw, frame, index, grid):
    font = ImageFont.load_default(size=14)
    if not grid:
        image = Image.new("RGB", (W, H + 18))
        image.paste(Image.fromarray(frame), (0, 18))
        ImageDraw.Draw(image).text((4, 1), caption(raw, index),
                                  font=font, fill=(255, 255, 255))
        return image
    left = 0 if raw["target_panel"] == "left" else W // 2
    top, bottom = GRID_BOUNDS
    cut = Image.fromarray(frame[top:bottom, left:left+W//2]).resize((W, (bottom-top)*2))
    image = Image.new("RGB", (W, cut.height + 38))
    image.paste(cut, (0, 38))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.text((4, 1), caption(raw, index), font=font, fill=(255, 255, 255))
    for x in range(0, W//2, 16):
        draw.line((x*2, 38, x*2, image.height-1), fill=(135, 176, 230, 85), width=1)
        draw.text((x*2, 21), str(left+x), fill=(214, 227, 255), font=font)
    for y in range(top, bottom, 8):
        draw.line((0, 38+(y-top)*2, W-1, 38+(y-top)*2), fill=(125, 220, 134, 55), width=1)
        draw.text((W-29, 38+(y-top)*2), str(y), fill=(241, 255, 242), font=font)
    return image


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(REFERENCE.read_bytes())
    if file_sha256(FFMPEG) != config["ffmpeg_sha256"]:
        raise ValueError("Pinned FFmpeg digest differs")
    selected = sample_rows(locked_rows())
    output.mkdir(parents=True)
    inventory = {}
    pages = []
    for split in ROLES:
        ordered = [(case, row) for case, row in selected.items() if row["split"] == split]
        for page, offset in enumerate(range(0, len(ordered), 3), 1):
            grid, full = [], []
            for case, row in ordered[offset:offset+3]:
                video = row["video_path"]
                if not video or file_sha256(video) != row["video_sha256"]:
                    raise ValueError(f"Missing or changed raw video: {case}")
                frames = decode(FFMPEG, Path(video), row["media_start_seconds"], row["media_end_seconds"], config["video"])
                if not len(frames):
                    raise ValueError(f"No source frames for {case}")
                anchors = sorted({round((len(frames)-1)*ratio) for ratio in FRACTIONS})
                raw = {k: row[k] for k in ("split", "session", "dialogue_id", "utterance_id", "utterance_index",
                                           "speaker", "target_panel", "video_sha256", "media_start_seconds",
                                           "media_end_seconds")}
                raw.update(case=case, frame_count=len(frames), anchors=anchors,
                           anchor_sha256={str(k): sha(frames[k].tobytes()) for k in anchors})
                inventory[case] = raw
                grid.append([make_tile(raw, frames[k], k, True) for k in anchors])
                full.append([make_tile(raw, frames[k], k, False) for k in anchors])
            for tag, images in (("grid", grid), ("full", full)):
                height = images[0][0].height
                sheet = Image.new("RGB", (W * 3, height * len(images)))
                for r, items in enumerate(images):
                    for c, image in enumerate(items):
                        sheet.paste(image, (c*W, r*height))
                path = output / f"{split}_{page:02d}_{tag}.jpg"
                sheet.save(path, quality=94, subsampling=0)
                pages.append({"name": path.name, "sha256": file_sha256(path)})
    write_json(output / "raw_inventory.json",
               {"scope": list(ROLES), "sampling_seed": SEED, "fractions": FRACTIONS,
                "reference_config_sha256": file_sha256(REFERENCE), "input_manifest_sha256": MANIFEST_SHA256,
                "ffmpeg_sha256": config["ffmpeg_sha256"], "raw_size": [W, H],
                "sheet_sha256": pages, "roster": inventory})
    print(f"{len(inventory)} utterances, {sum(len(x['anchors']) for x in inventory.values())} reference anchors")


def inside(points, bounds):
    a = np.asarray(points)
    return bool(np.all(a >= bounds[:2]) and np.all(a <= bounds[2:]))


def corners(box):
    x1, y1, x2, y2 = box
    return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.float64)


def target_match(reference, detection):
    ref = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(detection, dtype=np.float64)
    predicted[2:] += predicted[:2]
    intersect = np.prod(np.maximum(np.minimum(ref[2:], predicted[2:]) - np.maximum(ref[:2], predicted[:2]), 0))
    union = np.prod(ref[2:] - ref[:2]) + np.prod(predicted[2:] - predicted[:2]) - intersect
    iou = float(intersect / union)
    center_inside = inside((predicted[:2] + predicted[2:]) / 2, ref) or inside((ref[:2] + ref[2:]) / 2, predicted)
    return iou, iou >= .25 and center_inside


def baseline_view(record, panel, size):
    reference = corners(record["reference_box"])
    center = reference.mean(axis=0)
    present = inside(center, panel)
    width, height = panel[2] - panel[0], panel[3] - panel[1]
    scale = size / max(width, height)
    measured = np.ptp(reference, axis=0) * [round(width*scale) / width, round(height*scale) / height]
    return dict(A_target_face_present=int(present), A_full_face_retained=int(inside(reference, panel)),
                A_face_width_px=round(measured[0], 4) if present else "",
                A_face_height_px=round(measured[1], 4) if present else "")


def aligned_view(record, face, view, size, match):
    points = corners(record["reference_box"])
    matrix = np.asarray(face[f"{view}_affine"])
    transformed = points @ matrix[:, :2].T + matrix[:, 2]
    support = (-.5, -.5, size-.5, size-.5)
    raw_panel = face["panel_xyxy"]
    width, height = np.ptp(transformed, axis=0)
    output = {
        f"{view}_geometry_retained": int(match and inside(points, raw_panel) and inside(transformed, support)),
        f"{view}_face_width_px": round(float(width), 4) if match else "",
        f"{view}_face_height_px": round(float(height), 4) if match else "",
    }
    for part in ("forehead", "eyes", "mouth"):
        source = np.asarray(record[part])
        mapped = source @ matrix[:, :2].T + matrix[:, 2]
        output[f"{view}_{part}_retained"] = int(match and inside(source, raw_panel) and inside(mapped, support))
    return output


def normalized_frame(stored):
    return np.rint(np.asarray(stored).transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)


def inspect_case(case, reference, row, settings, detector, crop_frame, track_clip, cache):
    video = Path(row["video_path"])
    for key in (
        "split", "dialogue_id", "utterance_id", "video_sha256", "utterance_index",
        "media_start_seconds", "media_end_seconds", "speaker", "target_panel",
    ):
        if row[key] != reference[key]:
            raise ValueError(f"Source metadata differs for {case}: {key}")
    if file_sha256(video) != reference["video_sha256"]:
        raise ValueError(f"Source video bytes differ for {case}")
    raw = decode(FFMPEG, video, row["media_start_seconds"], row["media_end_seconds"], settings["video"])
    if len(raw) != reference["frame_count"] or any(
        sha(raw[int(k)].tobytes()) != expected for k, expected in reference["anchor_sha256"].items()
    ):
        raise ValueError(f"Raw anchor changed at {case}")
    panel, panel_reason, meta = speaker_panel(raw, row, settings["panel"])
    if panel is None:
        raise ValueError(f"Historical A baseline did not extract {case}: {panel_reason}")
    result = track_clip(raw, row, settings, detector)
    if cache:
        sidecar = cache / "evidence" / row["split"] / f'{row["dialogue_id"]}.jsonl'
        rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
        existing = next(value for value in rows if value["utterance_id"] == row["utterance_id"])
        if any(existing[key] != result[key] for key in ("missing_reason", "frames", "window_count")):
            raise ValueError(f"Saved tracking evidence differs from raw replay for {case}")
    valid = np.asarray([f["frame_state"] != "invalid" for f in result["frames"]], dtype=bool)
    windows = settings["video"]
    indices = clip_indices(len(raw), windows["clip_frames"], windows["clip_stride_frames"])
    consumed = {i for window in indices if np.all(valid[window]) for i in window}
    if bool(consumed) != (not result["missing_reason"]):
        raise ValueError(f"Track support conflicts with utterance flag at {case}")
    size = windows["crop_size"]
    images = {}
    output = []
    for mark in reference["marks"]:
        frame_idx = mark["frame_index"]
        record = {key: reference[key] for key in (
            "split", "session", "dialogue_id", "utterance_id", "utterance_index", "case", "video_sha256",
            "media_start_seconds", "media_end_seconds", "speaker", "target_panel",
        )}
        face = result["frames"][frame_idx]
        record.update(
            frame_index=frame_idx, frame_sha256=reference["anchor_sha256"][str(frame_idx)], reference_status=mark["status"],
            reference_note=mark["note"], face_frame_state=face["frame_state"], face_frame_reason=face["reason"],
            candidate_count=face["candidate_count"], plausible_count=face["plausible_count"],
            utterance_valid=int(not result["missing_reason"]), utterance_missing_reason=result["missing_reason"],
            participates_in_aligned_window=int(frame_idx in consumed),
        )
        if mark["status"] != "visible_target":
            raise ValueError(f"Visible reference expected for the sealed roster at {case}")
        record.update(zip(("reference_face_x1", "reference_face_y1", "reference_face_x2", "reference_face_y2"), mark["face_xyxy"]))
        for part in ("forehead", "eyes", "mouth"):
            record.update({f"{part}_x": mark[part][0], f"{part}_y": mark[part][1]})
        geometry = {"reference_box": mark["face_xyxy"], **{part: mark[part] for part in ("forehead", "eyes", "mouth")}}
        record.update(baseline_view(geometry, meta["crop_xyxy"], size))
        views = {"A": normalized_frame(resize_panel(panel[frame_idx:frame_idx+1], size)[:, 0].numpy())}
        if valid[frame_idx]:
            overlap, match = target_match(mark["face_xyxy"], face["bbox_xywh"])
            record.update(reference_iou=round(overlap, 4), target_match=int(match))
            record.update(zip(("selected_bbox_x", "selected_bbox_y", "selected_bbox_w", "selected_bbox_h"),
                              (round(v, 4) for v in face["bbox_xywh"])))
            for name in ("B", "C"):
                record.update(aligned_view(geometry, face, name, size, match))
                views[name] = crop_frame(raw[frame_idx], face, name)
        images[frame_idx] = views
        output.append(record)
    if cache:
        for view in ("B", "C"):
            path = cache / view / row["split"] / f'{row["dialogue_id"]}.npz'
            with np.load(path, allow_pickle=False) as entry:
                rank = row["utterance_index"]
                if entry["utterance_ids"][rank] != row["utterance_id"] or bool(entry["valid"][rank]) != bool(consumed):
                    raise ValueError(f"Saved utterance order or validity differs from raw replay for {case}")
                lo, hi = entry["offsets"][rank:rank+2]
                if hi-lo != len(raw) or not np.array_equal(entry["frame_valid"][lo:hi], valid):
                    raise ValueError(f"Saved frame grid differs from raw replay for {case}")
                frame_store = entry["frames"]
                for frame_idx, views in images.items():
                    saved = frame_store[lo + frame_idx]
                    if view in views and not np.array_equal(saved, views[view].transpose(2, 0, 1) / np.float32(255)):
                        raise ValueError(f"{view} saved crop bytes differ from raw replay for {case}:{frame_idx}")
                    if view not in views and np.any(saved):
                        raise ValueError(f"{view} rejected anchor is not masked at {case}:{frame_idx}")
    return output, images


def render_comparison(output, cases):
    output.mkdir(parents=True, exist_ok=False)
    tile = 160
    font = ImageFont.load_default(size=13)
    for page, offset in enumerate(range(0, len(cases), 6), 1):
        selected = cases[offset:offset+6]
        sheet = Image.new("RGB", (tile * 3, (tile+24)*len(selected)))
        draw = ImageDraw.Draw(sheet)
        for row, (case, images) in enumerate(selected):
            anchor = sorted(images)[len(images)//2]
            for col, view in enumerate(("A", "B", "C")):
                x, y = col*tile, row*(tile+24)
                crop = images[anchor].get(view)
                draw.text((x+3, y+3), f"{case} frame {anchor} {view}" + (" rejected" if crop is None else ""),
                          fill=(255, 255, 255), font=font)
                if crop is not None:
                    sheet.paste(Image.fromarray(crop).resize((tile, tile), Image.Resampling.NEAREST), (x, y+24))
        sheet.save(output / f"actual_center_crop_{page}.jpg", quality=94, subsampling=0)


def score(destination, cache, images):
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT))
    if str(ROOT / "features_reconstructed/assets/visual/venv/lib/python3.10/site-packages") not in sys.path:
        sys.path.append(str(ROOT / "features_reconstructed/assets/visual/venv/lib/python3.10/site-packages"))
    from extractor_reconstruction_v2.iemocap_face_crop.face_pipeline import (
        DETECTOR_SHA256, crop_frame, new_detector, track_clip,
    )

    if file_sha256(BLIND) != BLIND_SHA or file_sha256(DETECTOR) != DETECTOR_SHA256:
        raise ValueError("Manual reference or detector bytes changed after registration")
    manual = json.loads(BLIND.read_bytes())
    settings = json.loads(REFERENCE.read_bytes())
    if (file_sha256(FFMPEG) != settings["ffmpeg_sha256"] or file_sha256(REFERENCE) != manual["reference_config_sha256"]
            or list(manual["scope"]) != list(ROLES)):
        raise ValueError("Blinded frame decode settings changed")
    roles = locked_rows()
    detector = new_detector(DETECTOR)
    output, preview = [], []
    for case, reference in manual["roster"].items():
        row = roles[reference["split"]][reference["dialogue_id"], reference["utterance_id"]]
        selected, crops = inspect_case(case, reference, row, settings, detector, crop_frame, track_clip, cache)
        output.extend(selected)
        preview.append((case, crops))
    if len(output) != 84 or len(preview) != 28:
        raise ValueError("Fixed blinded roster is incomplete")
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    if images:
        render_comparison(images, preview)
    print(f"{len(output)} scored raw anchors, cache cross-check={bool(cache)}, SHA-256 {file_sha256(destination)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--score", type=Path)
    parser.add_argument("--verify-cache", type=Path)
    parser.add_argument("--local-crop-sheets", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        score(args.score, args.verify_cache, args.local_crop_sheets)
