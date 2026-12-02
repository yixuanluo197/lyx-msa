"""Re-decode a bounded Canonical Train/Validation roster and replay native embeddings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from extractor_reconstruction_v2.formal.iemocap.prepare_video import groups
from extractor_reconstruction_v2.iemocap.native_3dcnn import (
    CANONICAL_SHA256, MODES, clip_indices, decode, file_sha256, resize_panel, speaker_panel,
)
from extractor_reconstruction_v2.iemocap_optimization.replay_selected import model_from_weights


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME = ROOT / "features_reconstructed_v2/iemocap_face_crop"
MANIFEST = ROOT / "features_reconstructed/train_validation_input_manifest.jsonl"
CANONICAL = ROOT / "canonical_split/canonical_split_manifest.json"
REFERENCE = HERE.parent / "formal/iemocap/reference_48px.json"
REFERENCE_SHA256 = "9fdf939cf0096f1a37ba34789c55bc7da46d89b09697be6b7edc980ada30cd01"
NATIVE = HERE.parent / "iemocap/native_3dcnn.py"
NATIVE_SHA256 = "afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1"
BASE_A = ROOT / "features_reconstructed_v2/formal/iemocap/sensitivity48/cache"
TOOLS = ROOT / "features_reconstructed/assets/visual"
SITE = TOOLS / "venv/lib/python3.10/site-packages"
FFMPEG = SITE / "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
DETECTOR = TOOLS / "face_detection_yunet_2023mar.onnx"
VIEWS = ("A", "B", "C")


def write(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def fingerprint(array):
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(json.dumps((array.shape, array.dtype.str), separators=(",", ":")).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def roster(ordered, cohort):
    picked = {}
    indexed = {(item["role"], item["dialogue_id"]): item for item in cohort["dialogues"]} if cohort else {}
    for role, dialogues in ordered.items():
        buckets = [[], []]
        for dialogue, rows in dialogues.items():
            entry = indexed.get((role, dialogue))
            if cohort and entry is None:
                raise ValueError(f"Missing Canonical dialogue in cohort {role}/{dialogue}")
            if entry and len(entry["utterances"]) != len(rows):
                raise ValueError("Cohort and raw utterance counts differ")
            for idx, row in enumerate(rows):
                info = entry["utterances"][idx] if entry else None
                if info and info["id"] != row["utterance_id"]:
                    raise ValueError("Cohort and raw utterance orders differ")
                key = hashlib.sha256(f"face-replay-v1|{role}|{row['utterance_id']}".encode()).hexdigest()
                buckets[int(bool(info and not info["common"]))].append((key, row, entry, info))
        used, sample = set(), []
        groups_and_limits = ((buckets[1], 2), (buckets[0], 8)) if cohort else ((buckets[0], 4),)
        for group, limit in groups_and_limits:
            selected, deferred = [], []
            for _, row, entry, info in sorted(group, key=lambda item: item[0]):
                if len(selected) == limit:
                    break
                item = (row, entry, info)
                if row["dialogue_id"] in used:
                    deferred.append(item)
                    continue
                selected.append(item)
                used.add(row["dialogue_id"])
            sample.extend(selected + deferred[:limit-len(selected)])
        picked[role] = sample
    return picked


def model_descriptors(entries, legacy, cohort_sha):
    output = {}
    for item in entries:
        view, path = item.split("=", maxsplit=1)
        if view not in VIEWS:
            raise ValueError(f"Unknown view {view}")
        directory = Path(path).resolve()
        receipt_path = directory/"training_receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        configuration = receipt["effective"]
        weights = directory/"selected_weights.npz"
        digest = file_sha256(weights)
        if configuration["test_used"] or receipt["sha256"][weights.name] != digest:
            raise ValueError("Selected weights or Train/Validation scope differs from the receipt")
        if legacy:
            if configuration.get("resolution") != 48 or configuration.get("frames") != 16:
                raise ValueError("Mechanics pilot needs the prior 48px/16-frame checkpoint")
        elif (configuration["stage"] != "confirmation" or configuration["cohort_sha256"] != cohort_sha
              or configuration["model_sha256"] != NATIVE_SHA256
              or configuration["view"] != view or configuration["pixels"] != 48 or configuration["frames"] != 16):
            raise ValueError("Checkpoint is outside the requested face-crop confirmation")
        width = configuration["width"]
        key = f"{view}{width}"
        if width not in (100, 512) or key in output:
            raise ValueError("Expected one native 100/512-width checkpoint per requested view/readout")
        model = model_from_weights(weights, {"frames":16, "resolution":48, "width":width})
        output[key] = (view, width, model, {"run": configuration["name"], "weights_sha256":digest,
            "training_receipt_sha256":file_sha256(receipt_path)})
    return output


def raw_views(row, args, reference, detector, pipeline):
    path = Path(row["video_path"])
    digest = file_sha256(path)
    if digest != row["video_sha256"]:
        raise ValueError("Raw video SHA-256 differs from the Canonical manifest")
    video = reference["video"]
    start, end = row["media_start_seconds"], row["media_end_seconds"]
    if not 0 <= start < end:
        raise ValueError("Malformed Canonical media boundaries")
    raw = decode(args.ffmpeg, path, start, end, video)
    count, size = len(raw), video["crop_size"]
    matrices = {}
    for view in VIEWS:
        matrices[view] = np.zeros((count, 3, size, size), dtype=np.float32)
    masks, reasons = {}, {}
    panel, reasons["A"], _ = speaker_panel(raw, row, reference["panel"]) if count else (None, "NO_SAMPLEABLE_FRAMES", {})
    masks["A"] = np.full(count, panel is not None, dtype=bool)
    if panel is not None:
        matrices["A"] = resize_panel(panel, size).permute(1,0,2,3).contiguous().numpy()
    tracking = pipeline.track_clip(raw, row, reference, detector)
    states = [item["frame_state"] for item in tracking["frames"]]
    mask = np.asarray([state != "invalid" for state in states], dtype=bool)
    if mask.shape != (count,):
        raise ValueError("Face tracker did not preserve the raw temporal grid")
    for view in ("B","C"):
        masks[view] = mask
        reasons[view] = tracking["missing_reason"]
        for i in np.flatnonzero(mask):
            matrices[view][i] = pipeline.crop_frame(raw[i], tracking["frames"][i], view).transpose(2,0,1)/np.float32(255)
    spans = clip_indices(count, video["clip_frames"], video["clip_stride_frames"]) if count else []
    available = {view:[i for i, span in enumerate(spans) if masks[view][span].all()] if not reasons[view] else []
                 for view in VIEWS}
    common = sorted(set.intersection(*(set(available[view]) for view in VIEWS)))
    if tracking["window_count"] != len(available["B"]):
        raise ValueError("Raw face masks only permit a different set of temporal windows")
    details = {"split":row["split"], "dialogue_id":row["dialogue_id"], "utterance_id":row["utterance_id"],
               "video_sha256":digest,"media_start_seconds":start,"media_end_seconds":end,
               "frames":count, "full_frame_rgb_sha256":fingerprint(raw),
               "frame_states":states, "native_windows":len(spans),
               "views":{view:{"rgb_sha256":fingerprint(matrices[view]),"frame_valid_sha256":fingerprint(masks[view]),
                              "valid":bool(available[view]),"missing_reason":reasons[view],
                              "window_indices":available[view]} for view in VIEWS},
               "common_window_indices":common}
    return matrices, masks, reasons, spans, available, details


def compare_to_cache(row, entry, info, roots, matrices, masks, reasons, available, details):
    if (info["windows"] != available or info["common"] != details["common_window_indices"]
            or info["missing_reasons"] != reasons or info["frames"] != details["frames"]):
        raise ValueError(f"Raw rows disagree with the cohort for {row['utterance_id']}")
    position = row["utterance_index"]
    for view in VIEWS:
        member = entry["members"][view]
        path = roots[view]/member["path"]
        if file_sha256(path) != member["sha256"]:
            raise ValueError(f"Cache member SHA-256 changed: {path}")
        with np.load(path, allow_pickle=False) as cache:
            start, end = cache["offsets"][position:position+2]
            if (cache["utterance_ids"][position] != row["utterance_id"]
                    or cache["missing_reason"][position] != reasons[view]
                    or not np.array_equal(cache["frames"][start:end], matrices[view])):
                raise ValueError(f"Freshly decoded {view} frames differ from signed cache for {row['utterance_id']}")
            if view != "A" and (bool(cache["valid"][position]) != bool(available[view])
                    or not np.array_equal(cache["frame_valid"][start:end], masks[view])):
                raise ValueError(f"Freshly decoded {view} validity differs from cache for {row['utterance_id']}")


def encode(model, rgb, spans, available, width):
    if not available:
        return np.zeros(width, dtype=np.float32)
    packed = torch.from_numpy(rgb)
    values = []
    with torch.inference_mode():
        for i in available:
            clip = packed[spans[i]].permute(1,0,2,3).contiguous().unsqueeze(0)
            values.append(model.encode(clip).numpy()[0])
    out = np.asarray(values).mean(axis=0,dtype=np.float64).astype(np.float32)
    if out.shape != (width,) or not np.isfinite(out).all():
        raise ValueError("Unexpected per-utterance native embedding")
    return out


def replay(args):
    if args.opencv_site.is_dir():
        sys.path.append(str(args.opencv_site))
    import cv2
    from extractor_reconstruction_v2.iemocap_face_crop import face_pipeline as pipeline

    torch.set_num_threads(1)
    if (file_sha256(REFERENCE) != REFERENCE_SHA256 or file_sha256(CANONICAL) != CANONICAL_SHA256
            or file_sha256(NATIVE) != NATIVE_SHA256):
        raise ValueError("Canonical input or replay configuration changed")
    reference = json.loads(REFERENCE.read_bytes())
    if file_sha256(args.ffmpeg) != reference["ffmpeg_sha256"] or file_sha256(args.detector) != pipeline.DETECTOR_SHA256:
        raise ValueError("Canonical detector or decoder binary changed")
    cohort_sha = file_sha256(args.cohort) if args.cohort else None
    cohort = json.loads(args.cohort.read_bytes()) if args.cohort else None
    if (cohort is None) != args.legacy_mechanics:
        raise ValueError("Only the explicitly separate legacy mechanics pilot can omit the registered cohort")
    models = model_descriptors(args.run, args.legacy_mechanics, cohort_sha)
    ordered = groups(MANIFEST, CANONICAL)
    selection = roster(ordered, cohort)
    roots = {view:args.caches/view for view in VIEWS}
    if not (roots["A"]/"receipt.json").is_file():
        roots["A"] = BASE_A
    pipeline_sha = file_sha256(Path(pipeline.__file__))
    if cohort:
        if cohort["roles"] != list(MODES) or cohort["test_used"] or cohort["canonical_sha256"] != CANONICAL_SHA256:
            raise ValueError("Replaying only Canonical Train/Validation")
        for view in VIEWS:
            receipt = roots[view]/"receipt.json"
            payload = json.loads(receipt.read_bytes())
            if file_sha256(receipt) != cohort["cache_receipts"][view]:
                raise ValueError(f"{view} cache receipt hash changed")
            if view != "A" and (payload["face_pipeline_sha256"] != pipeline_sha or payload["opencv"] != cv2.__version__):
                raise ValueError(f"{view} replay detector / source did not reproduce the training cache implementation")
    output = args.output.resolve()
    if not output.is_relative_to(RUNTIME) or output == RUNTIME:
        raise ValueError("Replay output must be a new directory under the face-crop runtime")
    output.mkdir(parents=True,exist_ok=False)
    detector = pipeline.new_detector(args.detector)
    summary = {key:metadata for key,(*_,metadata) in models.items()}
    role_counts, files = {}, {}
    for role, sample in selection.items():
        values = {key:[] for key in models}
        valid = {key:[] for key in models}
        missing = {key:[] for key in models}
        details = []
        for row, entry, info in sample:
            matrices, masks, reasons, spans, available, metadata = raw_views(row,args,reference,detector,pipeline)
            if cohort:
                compare_to_cache(row,entry,info,roots,matrices,masks,reasons,available,metadata)
            for key,(view,width,model,_) in models.items():
                values[key].append(encode(model,matrices[view],spans,available[view],width))
                valid[key].append(bool(available[view]))
                missing[key].append(reasons[view])
            details.append(metadata)
        for key,(view,width,_,_) in models.items():
            matrix = np.stack(values[key])
            masks = np.asarray(valid[key],dtype=bool)
            reason = np.asarray(missing[key],dtype=str)
            if (matrix.shape != (len(sample),width) or matrix.dtype != np.float32
                    or not np.isfinite(matrix).all() or np.any(matrix[~masks] != 0) or not masks.any()
                    or not np.array_equal(masks, reason == "")):
                raise ValueError(f"Output shape, finiteness or missingness differs for {role} {key}")
            path = output/f"{role}_{key}.npz"
            np.savez(path, features=matrix, valid=masks, missing_reason=reason,
                     utterance_ids=np.asarray([row["utterance_id"] for row, *_ in sample]))
            files[path.name] = file_sha256(path)
            role_counts.setdefault(role,{})[key] = {"shape":list(matrix.shape),"dtype":str(matrix.dtype),
                "valid":int(masks.sum()),"nonzero_valid":int(np.any(matrix[masks]!=0,axis=1).sum()),
                "missing_reasons":dict(Counter(reason[~masks]))}
        path = output/f"{role}_raw_receipt.json"
        write(path,details)
        files[path.name] = file_sha256(path)
    result = {"test_used":False,"legacy_mechanics_only":args.legacy_mechanics, "scope":list(MODES),
              "cache_equality_verified":cohort is not None,"canonical_sha256":CANONICAL_SHA256,
              "source_manifest_sha256":file_sha256(MANIFEST), "native_model_sha256":NATIVE_SHA256,
              "reference_sha256":REFERENCE_SHA256,"replay_code_sha256":file_sha256(Path(__file__)),
              "cohort_sha256":cohort_sha,"face_pipeline_sha256":pipeline_sha,"face_detector_sha256":pipeline.DETECTOR_SHA256,
              "ffmpeg_sha256":reference["ffmpeg_sha256"],"opencv":cv2.__version__,"torch":str(torch.__version__),
              "numpy":np.__version__,"models":summary,"roles":role_counts,"files":files}
    write(output/"receipt.json",result)
    print(json.dumps(result,indent=2,allow_nan=False))


def compare(first, second, output):
    one, two = (json.loads((directory/"receipt.json").read_bytes()) for directory in (first,second))
    if one != two or one["test_used"]:
        raise ValueError("Independent raw-media replay receipts differ")
    for name, digest in one["files"].items():
        if Path(name).name != name or any(file_sha256(directory/name) != digest for directory in (first,second)):
            raise ValueError(f"Independent output differs: {name}")
    if file_sha256(first/"receipt.json") != file_sha256(second/"receipt.json"):
        raise ValueError("Independent receipt bytes differ")
    result = {"byte_identical_independent_replays":2,"receipt_sha256":file_sha256(first/"receipt.json"),**one}
    if output.exists():
        raise FileExistsError(output)
    write(output,result)
    print(json.dumps(result,indent=2,allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    run = commands.add_parser("run")
    run.add_argument("--run",action="append",required=True,metavar="VIEW=DIRECTORY")
    run.add_argument("--cohort",type=Path)
    run.add_argument("--legacy-mechanics",action="store_true")
    run.add_argument("--caches",type=Path,default=RUNTIME/"cache")
    run.add_argument("--ffmpeg",type=Path,default=FFMPEG)
    run.add_argument("--detector",type=Path,default=DETECTOR)
    run.add_argument("--opencv-site",type=Path,default=SITE)
    run.add_argument("--output",type=Path,required=True)
    check = commands.add_parser("compare")
    for name in ("first","second","output"):
        check.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "run":
        replay(args)
    else:
        compare(args.first,args.second,args.output)


if __name__ == "__main__":
    main()
