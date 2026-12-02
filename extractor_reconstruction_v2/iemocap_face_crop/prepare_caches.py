"""Build time-aligned B/C training caches and an auditable target-track sidecar."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time
import zipfile

import cv2
import numpy as np

from extractor_reconstruction_v2.formal.iemocap.prepare_video import groups
from extractor_reconstruction_v2.iemocap.native_3dcnn import (
    CANONICAL_SHA256, clip_indices, decode, file_sha256,
)
from extractor_reconstruction_v2.iemocap_face_crop.face_pipeline import (
    DETECTOR_SHA256, SETTINGS, crop_frame, new_detector, track_clip,
)


HOME = Path(__file__).resolve().parents[2]
V2 = HOME / "extractor_reconstruction_v2"
RUNTIME = HOME / "features_reconstructed_v2/iemocap_face_crop"
REFERENCE = V2 / "formal/iemocap/reference_48px.json"
REFERENCE_SHA256 = "9fdf939cf0096f1a37ba34789c55bc7da46d89b09697be6b7edc980ada30cd01"
NATIVE_MODEL_SHA256 = "afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1"
A_RECEIPT_SHA256 = "d286c25035ad1208d23927c0b5257f1b910a9dc2b6ee8b5668365501b1e3e13a"
BASE = HOME / "features_reconstructed_v2/formal/iemocap/sensitivity48/cache"
MANIFEST = HOME / "features_reconstructed/train_validation_input_manifest.jsonl"
CANONICAL = HOME / "canonical_split/canonical_split_manifest.json"
_DETECTOR = None


def write_npz(destination, data):
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as handle:
        partial = Path(handle.name)
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in data.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as target:
                    np.lib.format.write_array(target, np.asarray(value), allow_pickle=False)
        partial.rename(destination)
    finally:
        partial.unlink(missing_ok=True)


def initialize(model):
    global _DETECTOR
    _DETECTOR = new_detector(model)


def gather_dialogue(task):
    role, dialogue, rows, ffmpeg, reference, output, base = task
    started = time.monotonic()
    clips = {view: [] for view in ("B", "C")}
    counts = []
    reasons, ids, labels, supports, validity, masks = [], [], [], [], [], []
    video_sha = base["source_video_sha256"]
    sidecar = output / "evidence" / role / f"{dialogue}.jsonl"
    split_path = f"{role}/{dialogue}.npz"
    with (sidecar.with_suffix(".jsonl.partial")).open("x", encoding="utf-8") as evidence:
        for row in rows:
            path = Path(row["video_path"])
            if row["video_sha256"] != video_sha or file_sha256(path) != video_sha:
                raise ValueError(f"Changed video for {dialogue}")
            bounds = row["media_start_seconds"], row["media_end_seconds"]
            raw = decode(ffmpeg, path, *bounds, reference["video"])
            track = track_clip(raw, row, reference, _DETECTOR)
            counts.append(len(raw))
            missing = track["missing_reason"]
            keep = np.asarray([f["frame_state"] != "invalid" for f in track["frames"]], dtype=bool)
            if len(keep) != len(raw):
                raise ValueError(f"Track time grid changed for {row['utterance_id']}")
            for view, tensors in clips.items():
                frames = np.zeros((len(raw), 3, 48, 48), dtype=np.float32)
                for i in np.flatnonzero(keep):
                    frames[i] = crop_frame(raw[i], track["frames"][i], view).transpose(2, 0, 1) / np.float32(255)
                tensors.append(frames)
            label = row["label"] if row["label"] is not None else -1
            ids.append(row["utterance_id"])
            labels.append(label)
            masks.append(keep)
            supports.append(track["window_count"])
            validity.append(not missing)
            reasons.append(missing)
            record = {
                "split": role, "dialogue_id": dialogue, "utterance_id": row["utterance_id"],
                "speaker": row["speaker"], "label": label, "video_sha256": video_sha,
                "media_start_seconds": bounds[0], "media_end_seconds": bounds[1],
                "valid": not missing, "offset_count": len(raw), **track,
            }
            evidence.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    sidecar.with_suffix(".jsonl.partial").rename(sidecar)
    offset = np.asarray([0, *np.cumsum(counts)], dtype=np.int64)
    a_path = BASE / base["path"]
    if file_sha256(a_path) != base["sha256"]:
        raise ValueError(f"Legacy A cache changed: {dialogue}")
    with np.load(a_path, allow_pickle=False) as old:
        if (old["utterance_ids"].tolist() != ids or old["labels"].tolist() != labels
                or not np.array_equal(old["offsets"], offset)):
            raise ValueError(f"A/B/C Canonical ID, label or time grid drift: {dialogue}")
    mask = np.concatenate(masks)
    data = {
        "offsets": offset, "utterance_ids": np.asarray(ids), "labels": np.asarray(labels, dtype=np.int64),
        "missing_reason": np.asarray(reasons), "valid": np.asarray(validity), "frame_valid": mask,
        "valid_windows": np.asarray(supports, dtype=np.int64),
    }
    video = reference["video"]
    for lo, hi, valid, n_windows in zip(offset[:-1], offset[1:], validity, supports):
        checked = 0
        if hi > lo:
            windows = clip_indices(hi-lo, video["clip_frames"], video["clip_stride_frames"])
            checked = sum(bool(np.all(mask[lo:hi][window])) for window in windows)
        if valid != bool(checked) or checked != n_windows:
            raise ValueError(f"Frame and window mask disagreement: {dialogue}")
    out = {}
    for view in ("B", "C"):
        frames = np.concatenate(clips[view])
        if not np.all(frames[~mask] == 0) or np.any(frames[mask].max(axis=(1,2,3)) == 0):
            raise ValueError(f"Invalid or blank {view} frame from {dialogue}")
        destination = output / view / split_path
        write_npz(destination, {**data, "frames": frames})
        out[view] = file_sha256(destination)
    return dict(
        role=role, dialogue_id=dialogue, rows=len(rows), frames=int(offset[-1]),
        unknown_labels=labels.count(-1), missing=dict(Counter(r for r in reasons if r)),
        usable_by_class=dict(Counter(y for y, ok in zip(labels, validity) if ok and y >= 0)),
        source_video_sha256=video_sha, path=split_path, view_sha256=out,
        evidence_path=sidecar.relative_to(output).as_posix(), evidence_sha256=file_sha256(sidecar),
        valid_utterances=sum(validity), valid_frames=int(mask.sum()), valid_windows=sum(supports),
        seconds=round(time.monotonic()-started, 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path, default=RUNTIME/"cache")
    parser.add_argument("--pilot-dialogues", type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("Workers must be between 1 and 32")
    output = args.output.resolve()
    if not output.is_relative_to(RUNTIME) or output == RUNTIME:
        raise ValueError("Only a new isolated IEMOCAP face-crop cache is supported")
    reference = json.loads(REFERENCE.read_bytes())
    if (
        file_sha256(REFERENCE) != REFERENCE_SHA256
        or file_sha256(BASE/"receipt.json") != A_RECEIPT_SHA256
        or file_sha256(args.ffmpeg) != reference["ffmpeg_sha256"]
        or file_sha256(args.detector) != DETECTOR_SHA256
        or file_sha256(V2/"iemocap/native_3dcnn.py") != NATIVE_MODEL_SHA256
    ):
        raise ValueError("Pinned reference, baseline, detector or FFmpeg changed")
    ordered = groups(MANIFEST, CANONICAL)
    if args.pilot_dialogues:
        pool = list(ordered["train"])
        positions = np.linspace(0, len(pool)-1, args.pilot_dialogues, dtype=np.int64)
        ordered = {"train": {pool[i]: ordered["train"][pool[i]] for i in positions}}
    receipts = json.loads((BASE/"receipt.json").read_bytes())
    lookup = {(m["role"], m["dialogue_id"]): m for m in receipts["dialogues"]}
    output.mkdir(parents=True, exist_ok=False)
    for subset in ("B", "C", "evidence"):
        for role in ordered:
            (output/subset/role).mkdir(parents=True)
    entries = []
    tasks = [(role, dialogue, rows, args.ffmpeg, reference, output, lookup[role, dialogue])
             for role, members in ordered.items() for dialogue, rows in members.items()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.detector,)) as workers:
        for idx, item in enumerate(workers.map(gather_dialogue, tasks), 1):
            entries.append(item)
            print(json.dumps({"completed_dialogues": idx, **item}), flush=True)
    receipt = {
        "canonical_sha256": CANONICAL_SHA256, "source_manifest_sha256": file_sha256(MANIFEST),
        "native_model_sha256": NATIVE_MODEL_SHA256, "reference_config_sha256": REFERENCE_SHA256,
        "ffmpeg_sha256": reference["ffmpeg_sha256"], "detector_sha256": DETECTOR_SHA256,
        "A_receipt_sha256": A_RECEIPT_SHA256, "implementation_sha256": file_sha256(__file__),
        "face_pipeline_sha256": file_sha256(Path(__file__).with_name("face_pipeline.py")),
        "detector_settings": SETTINGS, "video": reference["video"], "panel": reference["panel"],
        "opencv": cv2.__version__, "numpy": np.__version__, "pilot": bool(args.pilot_dialogues),
        "test_used": False,
    }
    for view in ("B", "C"):
        dialogues = []
        for item in entries:
            copied = item.copy()
            copied["sha256"] = copied.pop("view_sha256")[view]
            dialogues.append(copied)
        (output / view / "receipt.json").write_text(
            json.dumps({**receipt, "view": view, "dialogues": dialogues}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
