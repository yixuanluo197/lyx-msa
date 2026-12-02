"""Rebuild only the IEMOCAP Canonical Train/Validation resize and FPS controls."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from extractor_reconstruction_v2.formal.iemocap.prepare_video import (
    CANONICAL_SHA256,
    MANIFEST_SHA256,
    MODES,
    V2_DIR,
    decode_dialogue,
    file_sha256,
    groups,
)


ROOT = V2_DIR.parent
RUNTIME = ROOT / "features_reconstructed_v2/iemocap_optimization"
REFERENCE = V2_DIR / "formal/iemocap/reference_48px.json"
REFERENCE_SHA256 = "9fdf939cf0096f1a37ba34789c55bc7da46d89b09697be6b7edc980ada30cd01"
BASE_CACHE = ROOT / "features_reconstructed_v2/formal/iemocap/sensitivity48/cache"
BASE_RECEIPT_SHA256 = "d286c25035ad1208d23927c0b5257f1b910a9dc2b6ee8b5668365501b1e3e13a"
RECIPES = {"64x8": (64, 8), "48x16": (48, 16)}


def compare_metadata(cache, baseline, entries, base_entries, grouped, fps):
    compared = {}
    for role in MODES:
        compared[role] = Counter()
    for item, old in zip(entries, base_entries, strict=True):
        role, dialogue_id = item["role"], item["dialogue_id"]
        if any(item[k] != old[k] for k in ("role", "dialogue_id", "rows", "source_video_sha256")):
            raise ValueError(f"Historical and new source metadata disagree: {role}/{dialogue_id}")
        expected_ids = [row["utterance_id"] for row in grouped[role][dialogue_id]]
        with (np.load(cache / item["path"], allow_pickle=False) as current,
              np.load(baseline / old["path"], allow_pickle=False) as previous):
            if current["utterance_ids"].tolist() != expected_ids:
                raise ValueError(f"Video preparation changed Canonical utterance order: {role}/{dialogue_id}")
            if any(not np.array_equal(current[k], previous[k]) for k in ("utterance_ids", "labels")):
                raise ValueError(f"Historical and new labels or utterance IDs disagree: {role}/{dialogue_id}")
            if fps == 8 and any(not np.array_equal(current[k], previous[k]) for k in ("offsets", "missing_reason")):
                raise ValueError(f"Resize-only control changed temporal or geometry eligibility: {role}/{dialogue_id}")
            compared[role].update({
                "dialogues": 1,
                "utterances": item["rows"],
                "same_missing_reason": int(np.count_nonzero(current["missing_reason"] == previous["missing_reason"])),
                "frames": item["frames"],
                "baseline_frames": old["frames"],
            })
            compared[role].update("missing:" + reason for reason in current["missing_reason"] if reason)
    return compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_key", choices=RECIPES)
    for name in ("manifest", "canonical", "ffmpeg"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    args = parser.parse_args()
    if file_sha256(REFERENCE) != REFERENCE_SHA256:
        raise ValueError("V2 reference preprocessing file changed")
    if file_sha256(BASE_CACHE / "receipt.json") != BASE_RECEIPT_SHA256:
        raise ValueError("Historical V2 cache receipt changed")
    old_receipt = json.loads((BASE_CACHE / "receipt.json").read_bytes())
    reference = json.loads(REFERENCE.read_bytes())
    if file_sha256(args.ffmpeg) != reference["ffmpeg_sha256"]:
        raise ValueError("Unexpected FFmpeg digest")
    grouped = groups(args.manifest, args.canonical)
    size, fps = RECIPES[args.cache_key]
    reference["video"].update(crop_size=size, fps=fps)

    output = RUNTIME / "cache" / args.cache_key
    output.mkdir(parents=True, exist_ok=False)
    for role in MODES:
        (output / role).mkdir()
    tasks = [(role, key, rows, args.ffmpeg, reference, output)
             for role, dialogues in grouped.items() for key, rows in dialogues.items()]
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, record in enumerate(pool.map(decode_dialogue, tasks), 1):
            entries.append(record)
            print(json.dumps({"completed_dialogues": idx, **record}), flush=True)
    metadata = compare_metadata(output, BASE_CACHE, entries, old_receipt["dialogues"], grouped, fps)
    (output / "receipt.json").write_text(json.dumps({
        "roles": list(MODES), "video": reference["video"], "panel": reference["panel"],
        "baseline_cache_receipt_sha256": BASE_RECEIPT_SHA256,
        "canonical_sha256": CANONICAL_SHA256, "source_manifest_sha256": MANIFEST_SHA256,
        "ffmpeg_sha256": reference["ffmpeg_sha256"], "reference_config_sha256": REFERENCE_SHA256,
        "native_model_sha256": file_sha256(V2_DIR / "iemocap/native_3dcnn.py"),
        "v2_prepare_sha256": file_sha256(V2_DIR / "formal/iemocap/prepare_video.py"),
        "implementation_sha256": file_sha256(__file__),
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "metadata_comparison": metadata, "dialogues": entries,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
