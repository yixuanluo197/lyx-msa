"""Build only the Canonical IEMOCAP Train/Validation 3D-CNN input cache."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

V2_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2_DIR / "iemocap"))
from native_3dcnn import (CANONICAL_SHA256, MODES, decode, file_sha256, resize_panel, speaker_panel)

MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
OUTPUT_ROOT = V2_DIR.parent / "features_reconstructed_v2" / "formal" / "iemocap"
PROTOCOL = Path(__file__).with_name("protocol.json")


def groups(manifest, canonical):
    if file_sha256(canonical) != CANONICAL_SHA256 or file_sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("Unexpected Canonical or Train/Validation input manifest digest")
    canonical_splits = json.loads(canonical.read_bytes())["datasets"]["IEMOCAP"]["splits"]
    ordered = {role: {key: [] for key in canonical_splits[role]["dialogue_ids"]} for role in MODES}
    identities = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            mode = row["split"]
            if mode not in MODES:
                raise ValueError("Preparation accepts only Train/Validation")
            if row["dataset"] != "IEMOCAP":
                continue
            identity = (row["dialogue_id"], row["utterance_id"])
            if identity in identities or identity[0] not in ordered[mode]:
                raise ValueError(f"Unexpected Canonical row: {identity}")
            if row["label"] not in {*range(6), None}:
                raise ValueError(f"Invalid class for {identity}")
            members = ordered[mode][identity[0]]
            if row["utterance_index"] != len(members):
                raise ValueError(f"Unexpected utterance index for {identity}")
            members.append(row)
            identities.add(identity)
    for role, dialogues in ordered.items():
        if not all(dialogues.values()) or sum(map(len, dialogues.values())) != canonical_splits[role]["utterance_count"]:
            raise ValueError(f"Incomplete Canonical {role} rows")
    return ordered


def decode_dialogue(task):
    role, dialogue, rows, ffmpeg, config, output = task
    torch.set_num_threads(1)
    dtype = np.float32
    crop_size = config["video"]["crop_size"]
    pieces, offset, labels, ids, reasons = [], [0], [], [], []
    raw_video_hashes = set()
    for row in rows:
        path = Path(row["video_path"]) if row["video_path"] else None
        start, end = row["media_start_seconds"], row["media_end_seconds"]
        reason, resized = "", None
        if path is None or not path.is_file():
            reason = "MISSING_VIDEO"
        elif start is None or end is None or not 0 <= start < end:
            reason = "INVALID_TIME_BOUNDS"
        else:
            video_hash = file_sha256(path)
            if video_hash != row["video_sha256"]:
                raise ValueError(f"Source video hash mismatch: {dialogue}")
            raw_video_hashes.add(video_hash)
            try:
                raw = decode(ffmpeg, path, start, end, config["video"])
            except (subprocess.SubprocessError, ValueError):
                reason = "VIDEO_DECODE_FAILURE"
            else:
                if not len(raw):
                    reason = "NO_SAMPLEABLE_FRAMES"
                else:
                    crop, reason, _ = speaker_panel(raw, row, config["panel"])
                    if crop is not None:
                        resized = resize_panel(crop, crop_size).permute(1, 0, 2, 3).contiguous().numpy()
                        if not resized.size or not np.isfinite(resized).all():
                            raise ValueError(f"Invalid resized clip: {row['utterance_id']}")
        if resized is not None:
            pieces.append(resized)
        offset.append(offset[-1] + (len(resized) if resized is not None else 0))
        labels.append(row["label"] if row["label"] is not None else -1)
        ids.append(row["utterance_id"])
        reasons.append(reason)
    if len(raw_video_hashes) > 1:
        raise ValueError(f"Dialogue maps to multiple raw videos: {dialogue}")
    destination = output / role / f"{dialogue}.npz"
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary,
            frames=np.concatenate(pieces, axis=0) if pieces else np.empty((0, 3, crop_size, crop_size), dtype=dtype),
            offsets=np.asarray(offset, dtype=np.int64), labels=np.asarray(labels, dtype=np.int64),
            utterance_ids=np.asarray(ids), missing_reason=np.asarray(reasons))
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "role": role, "dialogue_id": dialogue, "rows": len(ids), "frames": offset[-1],
        "unknown_labels": labels.count(-1), "missing": dict(Counter(r for r in reasons if r)),
        "usable_by_class": dict(Counter(int(y) for y, r in zip(labels, reasons) if not r and y >= 0)),
        "source_video_sha256": next(iter(raw_video_hashes), None),
        "path": destination.relative_to(output).as_posix(), "sha256": file_sha256(destination),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "canonical", "ffmpeg", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--reference-config", type=Path, default=V2_DIR / "iemocap/cmn_style_100.json")
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 17))
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT) or output == OUTPUT_ROOT:
        raise ValueError("Only a new IEMOCAP V2 formal runtime subdirectory may be used")
    protocol = json.loads(args.protocol.read_bytes())
    config_path = args.reference_config
    config = json.loads(config_path.read_bytes())
    if file_sha256(config_path) != protocol["reference_config_sha256"]:
        raise ValueError("Reference video configuration changed")
    if file_sha256(args.ffmpeg) != config["ffmpeg_sha256"]:
        raise ValueError("Unexpected ffmpeg digest")
    grouped = groups(args.manifest, args.canonical)
    output.mkdir(parents=True, exist_ok=False)
    for role in MODES:
        (output / role).mkdir()
    tasks = [(role, key, rows, args.ffmpeg, config, output)
             for role, dialogues in grouped.items() for key, rows in dialogues.items()]
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, record in enumerate(pool.map(decode_dialogue, tasks), 1):
            entries.append(record)
            print(json.dumps({"completed_dialogues": idx, **record}), flush=True)
    receipt = {
        "source_manifest_sha256": MANIFEST_SHA256, "canonical_sha256": CANONICAL_SHA256,
        "ffmpeg_sha256": file_sha256(args.ffmpeg), "reference_config_sha256": file_sha256(config_path),
        "protocol_sha256": file_sha256(args.protocol), "implementation_sha256": file_sha256(__file__),
        "native_model_sha256": file_sha256(V2_DIR / "iemocap/native_3dcnn.py"),
        "torch": str(torch.__version__), "numpy": str(np.__version__), "dialogues": entries,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
