"""Audit speaker localization separately from visual feature availability."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "features_reconstructed"
PROTOCOL = Path(__file__).with_name("protocol.json")
DATASETS = ("IEMOCAP", "MELD")
ROLES = ("train", "validation")
THUMBNAIL_WIDTH = 384
THUMBNAIL_HEIGHT = 216
CAPTION_HEIGHT = 32


def sha256(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_digest(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def read_json(path):
    return json.loads(path.read_bytes())


def lock_inputs(root):
    protocol = read_json(PROTOCOL)
    inputs = root / "train_validation_input_manifest.jsonl"
    require_digest(inputs, protocol["input_manifest_sha256"])
    source = ROOT / "extractor_reconstruction" / "visual" / "extract_visual.py"
    require_digest(source, protocol["matcher_source_sha256"])
    config_path = root / "assets" / "visual" / "visual_extractor_config.json"
    require_digest(config_path, protocol["matcher_configuration_sha256"])
    config = read_json(config_path)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    require_digest(ffmpeg, config["ffmpeg"]["sha256"])
    detector = config_path.parent / "face_detection_yunet_2023mar.onnx"
    require_digest(detector, config["assets"][detector.name]["sha256"])
    sys.path.insert(0, str(source.parent))
    import extract_visual as matcher

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    return protocol, inputs, matcher, config, ffmpeg, detector


def rows_for_sample(inputs, protocol):
    pools = {(dataset, split): [] for dataset in DATASETS for split in ROLES}
    with inputs.open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            key = raw["dataset"], raw["split"]
            if key not in pools:
                raise ValueError("Speaker audit expects a manifest limited to Train and Validation")
            pools[key].append({name: raw.get(name) for name in (
                "dataset", "split", "dialogue_id", "utterance_id", "speaker", "video_path", "video_sha256",
                "media_start_seconds", "media_end_seconds",
            )})
    selected = {}
    for (dataset, split), pool in pools.items():
        def order(row):
            identities = [protocol["sampling_seed"], dataset, split, row["dialogue_id"], row["utterance_id"]]
            key = json.dumps(identities, ensure_ascii=False, separators=(",", ":")).encode()
            return hashlib.sha256(key).hexdigest()

        seen = set()
        selected[(dataset, split)] = []
        for row in sorted(pool, key=order):
            if row["dialogue_id"] in seen:
                continue
            seen.add(row["dialogue_id"])
            row["case"] = f"{dataset}-{split}-{len(seen):02d}"
            selected[(dataset, split)].append(row)
            if len(seen) == protocol["rows_per_split"][dataset]:
                break
    return selected


def source_frames(row, matcher, config, ffmpeg):
    source = row["video_path"]
    if not source or not Path(source).is_file():
        return np.empty((0, 0, 0, 3), dtype=np.uint8)
    if matcher.sha256(source) != row["video_sha256"]:
        raise ValueError(f"Video SHA-256 changed for {row['case']}")
    segment = row["media_start_seconds"], row["media_end_seconds"]
    return matcher.video_frames(ffmpeg, source, segment, config["video"])


def anchors(frames, protocol):
    return sorted({round((len(frames) - 1) * fraction) for fraction in protocol["anchor_fractions"]}) if len(frames) else []


def prepare(root, output):
    protocol, inputs, matcher, config, ffmpeg, _ = lock_inputs(root)
    output.mkdir(parents=True, exist_ok=False)
    references = {}
    for (dataset, split), rows in rows_for_sample(inputs, protocol).items():
        rows_per_page = 4
        columns = len(protocol["anchor_fractions"])
        row_height = THUMBNAIL_HEIGHT + CAPTION_HEIGHT
        for page_start in range(0, len(rows), rows_per_page):
            page = rows[page_start:page_start + rows_per_page]
            sheet = np.zeros((row_height * len(page), THUMBNAIL_WIDTH * columns, 3), dtype=np.uint8)
            for row_index, row in enumerate(page):
                frames = source_frames(row, matcher, config, ffmpeg)
                sample = anchors(frames, protocol)
                references[row["case"]] = {key: row[key] for key in (
                    "dataset", "split", "dialogue_id", "utterance_id", "speaker", "video_sha256",
                )}
                references[row["case"]].update({
                    "sampled_frames": len(frames), "anchors": sample,
                })
                for column, index in enumerate(sample):
                    x, y = column * THUMBNAIL_WIDTH, row_index * row_height
                    tile = cv2.resize(frames[index], (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))
                    sheet[y + CAPTION_HEIGHT:y + row_height, x:x + THUMBNAIL_WIDTH] = tile
                    caption = f'{row["case"]} | {row["speaker"]} | frame {index}'
                    cv2.putText(sheet, caption, (x + 4, y + 21), cv2.FONT_HERSHEY_SIMPLEX,
                                .53, (255, 255, 255), 1, cv2.LINE_AA)
            name = f"{dataset}_{split}_{page_start // rows_per_page + 1}.jpg"
            if not cv2.imwrite(str(output / name), sheet):
                raise OSError(f"Could not write {name}")
    write_json(output / "reference_inventory.json", references)


def read_reference(path, requested):
    data = read_json(path)
    if set(data) != set(requested):
        raise ValueError("Independent reference must cover exactly the fixed roster")
    for case, row in data.items():
        reference = requested[case]
        if any(row[key] != value for key, value in reference.items()):
            raise ValueError(f"Reference input inventory drift at {case}")
        if [mark["frame"] for mark in row["annotations"]] != row["anchors"]:
            raise ValueError(f"Reference must include each anchor exactly once at {case}")
        for mark in row["annotations"]:
            if mark["status"] not in ("visible_target", "target_face_not_visible", "indeterminate"):
                raise ValueError(f"Unrecognized status for {case}")
            if mark["status"] == "visible_target":
                x, y = mark["normalized_face_center"]
                if not (0 <= x < 1 and 0 <= y < 1):
                    raise ValueError(f"Reference face center outside source frame at {case}")
    return data


def index_receipts(root, dataset, split):
    file = root / dataset / "visual" / f"{split}.rows.jsonl"
    rows = {}
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["dataset"], row["split"]) != (dataset, split):
                raise ValueError(f"Unexpected scope in {file}")
            rows[(row["dialogue_id"], row["utterance_id"])] = row
    return rows


def compare_selected(marks, track, width, height):
    boxes = {face.frame: face.box.tolist() for face in track}
    outcomes = []
    for mark in marks:
        if mark["status"] == "indeterminate" or mark["frame"] not in boxes:
            continue
        left, top, box_width, box_height = boxes[mark["frame"]]
        correct = False
        if mark["status"] == "visible_target":
            x, y = mark["normalized_face_center"]
            correct = (left <= width * x <= left + box_width and top <= height * y <= top + box_height)
        normalized_box = [left / width, top / height, box_width / width, box_height / height]
        outcomes.append({"frame": mark["frame"], "reference_status": mark["status"],
                         "predicted_normalized_box_xywh": [round(value, 6) for value in normalized_box],
                         "correct": bool(correct)})
    return outcomes


def score(root, inventory, reference, output):
    protocol, inputs, matcher, config, ffmpeg, detector_path = lock_inputs(root)
    requested = read_json(inventory)
    labels = read_reference(reference, requested)
    video, speaker = config["video"], config["speaker"]
    detector = cv2.FaceDetectorYN.create(str(detector_path), "", (video["width"], video["height"]),
                                         video["face_score"], video["nms_threshold"], 100)
    grouped = {}
    for (dataset, split), rows in rows_for_sample(inputs, protocol).items():
        original = index_receipts(root, dataset, split)
        cases = []
        for row in rows:
            case = row["case"]
            marks = labels[case]["annotations"]
            if any(labels[case][field] != row[field] for field in (
                "dataset", "split", "dialogue_id", "utterance_id", "speaker", "video_sha256",
            )):
                raise ValueError(f"Reference does not match frozen canonical input for {case}")
            frames = source_frames(row, matcher, config, ffmpeg)
            if anchors(frames, protocol) != labels[case]["anchors"] or len(frames) != labels[case]["sampled_frames"]:
                raise ValueError(f"Decoded anchor positions differ at {case}")
            tracks = matcher.face_tracks(frames, detector, video, panel_search=dataset == "IEMOCAP")
            chosen, reason = None, "MISSING_VIDEO" if not len(frames) else "NO_DETECTED_FACE"
            details = {}
            if tracks and dataset == "IEMOCAP":
                chosen, reason, details = matcher.choose_iemocap_track(frames, tracks, row, speaker)
            elif tracks:
                bounds = row["media_start_seconds"], row["media_end_seconds"]
                envelope = matcher.audio_envelope(ffmpeg, row["video_path"], bounds, speaker["sample_rate"], video["fps"])
                chosen, reason, details = matcher.choose_track(tracks, envelope, len(frames), speaker)
            track = tracks[chosen] if chosen is not None else []
            receipt = original[(row["dialogue_id"], row["utterance_id"])]
            if bool(track) != receipt["valid"] or (
                [face.frame for face in track] != receipt.get("selected_relative_frame_indices", []) or
                reason != (receipt.get("speaker_match") or receipt["missing_reason"])
            ):
                raise ValueError(f"Replay differs from the immutable V1 receipt at {case}")
            comparisons = compare_selected(marks, track, video["width"], video["height"])
            geometry = []
            if dataset == "IEMOCAP" and "expected_panel" in details:
                for mark in marks:
                    if mark["status"] == "visible_target":
                        observed = "left" if mark["normalized_face_center"][0] < .5 else "right"
                        geometry.append(observed == details["expected_panel"])
            cases.append({"case": case, "accepted": bool(track), "decision": reason,
                          "visible_reference": any(mark["status"] == "visible_target" for mark in marks),
                          "geometry": geometry, "comparisons": comparisons})
        utterance_outcomes = Counter()
        for case in cases:
            if case["comparisons"]:
                label = "all_compared_anchors_correct" if all(hit["correct"] for hit in case["comparisons"]) else "incorrect"
            elif case["accepted"]:
                label = "accepted_unscorable"
            elif case["visible_reference"]:
                label = "rejected_visible_target"
            else:
                label = "rejected_other_or_unknown"
            utterance_outcomes[label] += 1
        comparisons = [hit["correct"] for case in cases for hit in case["comparisons"]]
        geometry = [hit for case in cases for hit in case["geometry"]]
        grouped[f"{dataset}/{split}"] = {
            "total": len(cases), "accepted": sum(case["accepted"] for case in cases),
            "v1_receipts_sha256": sha256(root / dataset / "visual" / f"{split}.rows.jsonl"),
            "annotated_anchor_counts": dict(Counter(mark["status"] for c in cases for mark in labels[c["case"]]["annotations"])),
            "conditional_anchor_correct": sum(comparisons), "conditional_anchor_total": len(comparisons),
            "expected_panel_correct": sum(geometry), "expected_panel_total": len(geometry),
            "utterance_outcomes": dict(utterance_outcomes), "cases": cases,
        }
    write_json(output, {"protocol_sha256": sha256(PROTOCOL), "references_sha256": sha256(reference),
                        "reference_inventory_sha256": sha256(inventory),
                        "grouped": grouped})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=V1)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score"):
        command = commands.add_parser(name)
        command.add_argument("--output", required=True, type=Path)
        if name == "score":
            command.add_argument("--inventory", required=True, type=Path)
            command.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.feature_root, args.output)
    else:
        score(args.feature_root, args.inventory, args.reference, args.output)


if __name__ == "__main__":
    main()
