"""Bind all input views to identical Canonical utterances and admissible windows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "iemocap"))
from native_3dcnn import CANONICAL_SHA256, MODES, clip_indices, file_sha256

INPUT_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
MODEL_SHA = "afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1"
REFERENCE_SHA = "9fdf939cf0096f1a37ba34789c55bc7da46d89b09697be6b7edc980ada30cd01"
VIEWS = ("A", "B", "C")
SIZE, CLIP, STRIDE = 48, 16, 8


def load(path):
    return json.loads(path.read_bytes())


def member(cache, entry):
    path = cache / entry["path"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Cache byte drift at {path}")
    return np.load(path, allow_pickle=False)


def validate_receipts(root, canonical):
    if file_sha256(canonical) != CANONICAL_SHA256 or file_sha256(V2 / "iemocap/native_3dcnn.py") != MODEL_SHA:
        raise ValueError("Canonical manifest or architecture differs from the experiment")
    splits = load(canonical)["datasets"]["IEMOCAP"]["splits"]
    order = [(role, key) for role in MODES for key in splits[role]["dialogue_ids"]]
    caches = {}
    for view in VIEWS:
        entries = load(root / view / "receipt.json")
        if (entries["canonical_sha256"], entries["source_manifest_sha256"], entries["native_model_sha256"],
            entries["reference_config_sha256"]) != (CANONICAL_SHA256, INPUT_SHA, MODEL_SHA, REFERENCE_SHA):
            raise ValueError(f"{view} uses a different source or geometry provenance")
        rows = entries["dialogues"]
        if [(item["role"], item["dialogue_id"]) for item in rows] != order:
            raise ValueError(f"{view} split membership or order mismatch")
        if any(item["path"] != f'{item["role"]}/{item["dialogue_id"]}.npz' for item in rows):
            raise ValueError(f"{view} cache member filename mismatch")
        if any(sum(row["rows"] for row in rows if row["role"]==role) != splits[role]["utterance_count"] for role in MODES):
            raise ValueError(f"{view} cache utterance count differs")
        caches[view] = rows
    return caches


def available_spans(frame_count, valid):
    if frame_count == 0:
        return [], []
    candidates = clip_indices(frame_count, CLIP, STRIDE)
    blocks = [index for index, span in enumerate(candidates) if valid[span].all()]
    return candidates, blocks


def checked_metadata(data, item, view):
    offsets, labels, ids, reasons = (data[key] for key in ("offsets", "labels", "utterance_ids", "missing_reason"))
    n = item["rows"]
    if (offsets.shape != (n+1,) or labels.shape != (n,) or ids.shape != (n,) or reasons.shape != (n,)
            or offsets[0] != 0 or offsets[-1] != item["frames"] or np.any(np.diff(offsets) < 0)
            or np.any((labels < -1) | (labels > 5)) or len(set(ids.tolist())) != n):
        raise ValueError(f"Invalid {view} metadata in {item['path']}")
    mask = data["frame_valid"] if view != "A" else np.ones(offsets[-1], dtype=bool)
    accepted = data["valid"] if view != "A" else (np.diff(offsets) > 0)
    if (mask.dtype != np.bool_ or mask.shape != (offsets[-1],) or accepted.dtype != np.bool_
            or accepted.shape != (n,) or np.any(accepted != (reasons == ""))):
        raise ValueError(f"Invalid {view} validity/missing reasons in {item['path']}")
    return offsets, labels, ids, reasons, mask, accepted


def build_dialogue(root, entries):
    receipt = entries[0]
    if any(entry["source_video_sha256"] != receipt["source_video_sha256"] for entry in entries):
        raise ValueError(f'Views do not share source video for {receipt["path"]}')
    metadata = {}
    for view, entry in zip(VIEWS, entries):
        with member(root / view, entry) as data:
            metadata[view] = checked_metadata(data, entry, view)
    base_offsets, labels, ids = metadata["A"][:3]
    records = []
    for index, (label, key) in enumerate(zip(labels.tolist(), ids.tolist())):
        duration = int(base_offsets[index+1]-base_offsets[index])
        native, _ = available_spans(duration, np.ones(duration, dtype=bool))
        windows = {}
        reasons = {}
        for view, (offsets, target, current, missing, mask, accepted) in metadata.items():
            if current[index] != key or target[index] != label:
                raise ValueError(f"{view} changed Canonical utterance {key}")
            begin, end = offsets[index:index+2]
            if accepted[index] and end-begin != duration:
                raise ValueError(f"{view} reindexed timestamp grid for {key}")
            if end-begin not in (0, duration):
                raise ValueError(f"{view} partially compacted timestamp grid for {key}")
            _, available = available_spans(duration, mask[begin:end]) if accepted[index] else (None, [])
            windows[view] = available
            reasons[view] = str(missing[index]) or ("" if available else "NO_CONTIGUOUS_MODEL_WINDOW")
        common = sorted(set.intersection(*(set(windows[view]) for view in VIEWS)))
        records.append({"id": key, "label": label, "frames": duration, "native_windows": len(native),
                        "common": common, "windows": windows, "missing_reasons": reasons})
    return {"role": receipt["role"], "dialogue_id": receipt["dialogue_id"], "members": dict(zip(VIEWS, entries)),
            "utterances": records}


def counts(dialogues):
    summary = {}
    for role in MODES:
        items = [row for dialogue in dialogues if dialogue["role"] == role for row in dialogue["utterances"]]
        labelled = [row for row in items if row["label"] >= 0]
        common = [row for row in labelled if row["common"]]
        summary[role] = {
            "utterances": len(items), "labeled": len(labelled), "common": len(common),
            "full_support": np.bincount([row["label"] for row in labelled], minlength=6).tolist(),
            "common_support": np.bincount([row["label"] for row in common], minlength=6).tolist(),
            "common_windows": sum(len(row["common"]) for row in common), "views": {
                view: {"labeled_available": sum(bool(row["windows"][view]) for row in labelled),
                       "labeled_windows": sum(len(row["windows"][view]) for row in labelled),
                       "utterance_missing_reasons": dict(Counter(row["missing_reasons"][view] for row in items
                                                                  if row["missing_reasons"][view]))}
                for view in VIEWS
            },
        }
        if not common or not all(summary[role]["common_support"]):
            raise ValueError(f"Matched {role} cohort does not contain all six classes")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("caches", "canonical", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    entries = validate_receipts(args.caches, args.canonical)
    with ThreadPoolExecutor(max_workers=4) as pool:
        dialogues = list(pool.map(lambda group: build_dialogue(args.caches, group), zip(*(entries[v] for v in VIEWS))))
    result = {"roles": list(MODES), "canonical_sha256": CANONICAL_SHA256, "test_used": False,
              "cache_receipts": {view: file_sha256(args.caches/view/"receipt.json") for view in VIEWS},
              "summary": counts(dialogues), "dialogues": dialogues}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: val for key, val in result.items() if key != "dialogues"}, indent=2))


if __name__ == "__main__":
    main()
