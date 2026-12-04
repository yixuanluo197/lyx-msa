"""Extract face-aligned native 342-dimensional DenseFace features from IEMOCAP AVI."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import groupby
import json
from multiprocessing import get_context
import os
from pathlib import Path
from subprocess import SubprocessError
import sys
from time import monotonic

import numpy as np
import torch

from audio_visual_reconstruction.denseface import CHECKPOINT_SHA256, Encoder, SIZE, WIDTH
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, open_job, read_json, sha256, write_json
from extractor_reconstruction_v2.iemocap.native_3dcnn import decode


REPO = Path(__file__).resolve().parents[1]
V2 = REPO / "extractor_reconstruction_v2"
REFERENCE = V2 / "formal/iemocap/reference_48px.json"
ASSETS = REPO / "features_reconstructed/assets/visual"
SITE = ASSETS / "venv/lib/python3.10/site-packages"
FFMPEG = SITE / "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
DETECTOR = ASSETS / "face_detection_yunet_2023mar.onnx"
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
FACE_PIPELINE = V2 / "iemocap_face_crop/face_pipeline.py"
NATIVE = V2 / "iemocap/native_3dcnn.py"
TRACK_DEPENDENCIES = {"face_pipeline": FACE_PIPELINE, "reference": REFERENCE, "decoder": NATIVE}
KEYS = ("dialogue_id", "utterance_id", "utterance_index", "source_utterance_index")
_WORKER = {}


def require_sha(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return actual


def load_reference(ffmpeg, detector):
    frozen = read_json(V2 / "iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json")["selected_extractor"]
    prep = frozen["preprocessing"]
    hashes = {
        "face_pipeline": prep["face_pipeline_sha256"], "reference": prep["reference_sha256"],
        "decoder": frozen["native_model_sha256"], "ffmpeg": prep["ffmpeg_sha256"],
        "detector": prep["detector_sha256"],
    }
    for name, path in {**TRACK_DEPENDENCIES, "ffmpeg": ffmpeg, "detector": detector}.items():
        require_sha(path, hashes[name])
    reference = deepcopy(read_json(REFERENCE))
    reference["video"]["crop_size"] = SIZE
    return reference, hashes


def initialize(ffmpeg, detector, opencv_site, reference):
    sys.path.append(str(opencv_site))
    import cv2
    from extractor_reconstruction_v2.iemocap_face_crop import face_pipeline

    if cv2.__version__ != "4.12.0":
        raise RuntimeError(f"Unverified YuNet OpenCV runtime {cv2.__version__}")
    torch.set_num_threads(1)
    _WORKER.update(detector=face_pipeline.new_detector(detector), pipeline=face_pipeline, ffmpeg=ffmpeg,
                   gray=lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), reference=reference)


def prepare_crops(row, source):
    """Use the same actor panel and geometry for any verified AVI bytes at this key."""
    frames = np.empty((0, SIZE, SIZE), dtype=np.uint8)
    stats = {"sampled": 0, "candidate": 0, "plausible": 0, "direct": 0, "interpolated": 0}
    if source is None:
        return frames, "MISSING_VIDEO", stats
    start, end = row["media_start_seconds"], row["media_end_seconds"]
    if start is None or end is None or not 0 <= start < end:
        return frames, "INVALID_TIME_BOUNDS", stats
    reference = _WORKER["reference"]
    try:
        raw = decode(_WORKER["ffmpeg"], source, start, end, reference["video"])
    except (SubprocessError, ValueError):
        return frames, "VIDEO_DECODE_FAILURE", stats
    pipeline = _WORKER["pipeline"]
    track = pipeline.track_clip(raw, row, reference, _WORKER["detector"])
    evidence = track["frames"]
    if len(evidence) != len(raw):
        raise RuntimeError("Panel tracker changed the utterance frame grid")
    stats.update(sampled=len(raw), candidate=sum(item["candidate_count"] > 0 for item in evidence),
                 plausible=sum(item["plausible_count"] > 0 for item in evidence),
                 interpolated=sum(item["frame_state"] == "interpolated" for item in evidence))
    direct = [i for i, item in enumerate(evidence) if item["frame_state"] == "direct"]
    stats["direct"] = len(direct)
    if not direct:
        reason = track["missing_reason"]
        if not reason or reason == "NO_ALIGNED_CONTIGUOUS_WINDOW":
            reason = "NO_DIRECT_ALIGNED_OBSERVATION"
        return frames, reason, stats
    frames = np.stack([_WORKER["gray"](pipeline.crop_frame(raw[i], evidence[i], "B", size=SIZE)) for i in direct])
    return frames, "", stats


def verified_dialogue(rows):
    """Hash an AVI once per dialogue and fail closed on drift."""
    source, digest = rows[0]["video_path"], rows[0]["video_sha256"]
    if any(row["video_path"] != source or row["video_sha256"] != digest for row in rows):
        raise ValueError("Mixed source provenance inside one dialogue")
    if bool(source) != bool(digest):
        raise ValueError("Incomplete source video and hash pair")
    if source:
        require_sha(source, digest)
    return [prepare_crops(row, source) for row in rows]


def apply_media_overrides(rows, overrides):
    if not overrides:
        return rows
    replacements = read_json(overrides)
    expected = {row["dialogue_id"]: row["video_sha256"] for row in rows}
    if not isinstance(replacements, dict) or not set(replacements) <= set(expected):
        raise ValueError("Replacement source has a dialogue outside this Canonical role")
    for key, record in replacements.items():
        if (set(record) != {"original_sha256", "path", "sha256"} or not expected[key]
                or record["original_sha256"] != expected[key] or not record["path"] or not record["sha256"]):
            raise ValueError("Replacement must bind one dialogue, original SHA-256 and replacement SHA-256")
    return [{**row, "video_path": replacements[row["dialogue_id"]]["path"],
             "video_sha256": replacements[row["dialogue_id"]]["sha256"]}
            if row["dialogue_id"] in replacements else row for row in rows]


def encode_dialogue(crops, encoder):
    offsets = np.r_[0, np.cumsum([len(item[0]) for item in crops], dtype=np.int64)]
    values = encoder.encode(np.concatenate([item[0] for item in crops]))
    result = np.zeros((len(crops), WIDTH), dtype=np.float32)
    reasons = [item[1] for item in crops]
    for index, (first, last) in enumerate(zip(offsets, offsets[1:])):
        if last > first:
            result[index] = values[first:last].mean(axis=0, dtype=np.float64)
            if not np.any(result[index]):
                reasons[index] = "ZERO_DENSEFACE_ACTIVATION"
    return result, reasons


def verify_test_permission(args):
    if args.role != "test":
        return
    if not args.freeze_manifest or not args.freeze_sha256 or args.limit_dialogues:
        raise ValueError("Test video inference requires the final frozen media permit")
    require_sha(args.freeze_manifest, args.freeze_sha256)
    permit = read_json(args.freeze_manifest)
    lane = permit.get("lanes", {}).get("IEMOCAP/visual", {})
    validation_receipt = args.validation_receipt or args.output.with_name("validation.json")
    if (permit.get("status") != "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
            or permit.get("canonical_sha256") != CANONICAL_SHA or permit.get("downstream_selection_count") != 80
            or permit.get("test_labels_accessed") is not False or lane.get("approved") is not True
            or lane.get("weight_sha256") != CHECKPOINT_SHA256 or lane.get("code_sha256") != sha256(__file__)
            or lane.get("validation_receipt_sha256") != sha256(validation_receipt)):
        raise ValueError("The media permit does not authenticate the frozen IEMOCAP visual lane")
    chosen = read_json(validation_receipt)
    if (chosen["split"] != "validation" or chosen["rows"] != 647 or chosen["media_overrides_sha256"] is not None
            or chosen["encoder"]["frame_batch_size"] != args.frame_batch_size
            or chosen["encoder"]["device"] != args.device or chosen["encoder"]["torch"] != str(torch.__version__)):
        raise ValueError("Test video inference must use the frozen Validation inference configuration")


def run(args):
    started = monotonic()
    verify_test_permission(args)
    reference, hashes = load_reference(args.ffmpeg, args.detector)
    rows = open_job(args.runtime, "IEMOCAP", "visual", args.role)
    rows = apply_media_overrides(rows, args.media_overrides)
    groups = [list(group) for _, group in groupby(rows, key=lambda row: row["dialogue_id"])]
    if args.limit_dialogues:
        groups = groups[: args.limit_dialogues]
    rows = [row for group in groups for row in group]
    if not rows:
        raise ValueError("The requested input group is empty")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    encoder = Encoder.load(device=args.device, frame_batch_size=args.frame_batch_size)
    values, reasons, receipts = [], [], []
    replay = {}
    raw_args = (args.ffmpeg, args.detector, args.opencv_site, reference)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=initialize, initargs=raw_args) as pool:
        jobs = pool.map(verified_dialogue, [groups[0], *groups])
        repeated = next(jobs)
        repeated_values, repeated_missing = encode_dialogue(repeated, encoder)
        for index, crops in enumerate(jobs, 1):
            features, missing = encode_dialogue(crops, encoder)
            values.append(features)
            reasons.extend(missing)
            receipts.extend(item[2] for item in crops)
            if index == 1:
                if (missing != repeated_missing or not np.array_equal(features, repeated_values)
                        or any(why != rwhy or stats != rstats or not np.array_equal(frame, rframe)
                               for (frame, why, stats), (rframe, rwhy, rstats) in zip(crops, repeated, strict=True))):
                    raise ValueError("Frozen AVI replay changed frames, masks or features")
                replay = {"first_dialogue": groups[0][0]["dialogue_id"], "rows": len(features), "bitwise_equal": True}
            print(f"{args.role}: {index}/{len(groups)} complete dialogues", flush=True)

    features = np.concatenate(values)
    reasons = np.asarray(reasons, dtype=str)
    valid = reasons == ""
    if (features.shape != (len(rows), WIDTH) or features.dtype != np.float32
            or not np.isfinite(features).all() or not np.array_equal(np.any(features != 0, axis=1), valid)):
        raise ValueError("Expected one finite feature row per key and one reason per invalid observation")
    input_sha = np.asarray([row["video_sha256"] or "" for row in rows], dtype="U64")
    counters = {name: np.asarray([record[name] for record in receipts], dtype=np.int64) for name in receipts[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez(handle, **{key: np.asarray([row[key] for row in rows]) for key in KEYS},
                 features=features, valid=valid, missing_reason=reasons, input_sha256=input_sha,
                 label_mask=np.asarray([row["label_mask"] for row in rows], dtype=bool),
                 **{f"frames_{key}": value for key, value in counters.items()})
    receipt = {
        "dataset": "IEMOCAP", "split": args.role, "rows": len(rows), "dialogues": len(groups),
        "valid": int(valid.sum()), "missing_reasons": dict(Counter(reasons[~valid].tolist())),
        "utterances_with_detection": int(np.count_nonzero(counters["candidate"])),
        "utterances_with_plausible_detection": int(np.count_nonzero(counters["plausible"])),
        "frame_counts": {name: int(value.sum()) for name, value in counters.items()},
        "canonical_sha256": CANONICAL_SHA, "inference_input_sha256": sha256(args.runtime / "inference_inputs.jsonl"),
        "media_overrides_sha256": sha256(args.media_overrides) if args.media_overrides else None,
        "output_sha256": sha256(args.output), "feature_sha256": sha256(args.output),
        "code_sha256": sha256(__file__), "shape": list(features.shape), "dtype": str(features.dtype),
        "stage": "raw_video_to_canonical_denseface", "encoder": encoder.receipt(),
        "weight_sha256": CHECKPOINT_SHA256, "front_end_sha256": hashes,
        "front_end": {"panel": reference["panel"], "video": {key: reference["video"][key]
                      for key in ("decode_width", "decode_height", "fps", "crop_size")}},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()) if encoder.device.type == "cuda" else None,
        "crop": "B face-only affine from the target actor's verified panel, 64px, RGB to grayscale",
        "aggregation": "float64 mean of directly observed aligned frame activations, save float32",
        "repeat": replay, "test_labels_accessed": False, "seconds": round(monotonic() - started, 3),
    }
    write_json(args.output.with_suffix(".json"), receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=("train", "validation", "test"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--frame-batch-size", type=int, default=16)
    cli.add_argument("--limit-dialogues", type=int)
    cli.add_argument("--freeze-manifest", type=Path)
    cli.add_argument("--freeze-sha256")
    cli.add_argument("--validation-receipt", type=Path)
    cli.add_argument("--media-overrides", type=Path)
    for key, default in {"ffmpeg": FFMPEG, "detector": DETECTOR, "opencv-site": SITE, "runtime": RUNTIME}.items():
        cli.add_argument(f"--{key}", type=Path, default=default)
    args = cli.parse_args()
    if args.workers < 1 or (args.limit_dialogues is not None and args.limit_dialogues < 1):
        cli.error("Positive worker and optional dialogue counts required")
    run(args)


if __name__ == "__main__":
    main()
