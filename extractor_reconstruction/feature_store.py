"""Validate and load canonical utterance-aligned reconstruction shards."""

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np


MODALITIES = ("text", "audio", "visual")
DATASETS = ("IEMOCAP", "MELD")
ROLES = ("train", "validation", "test")
FEATURE_SHAPES = {
    "IEMOCAP": {"text": (4, 1024), "audio": (1582,), "visual": (342,)},
    "MELD": {"text": (4, 1024), "audio": (300,), "visual": (342,)},
}
KEYS = ("dialogue_id", "utterance_id", "utterance_index")
ARRAYS = (*KEYS, "features", "valid", "missing_reason")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path, dataset, split):
    with Path(path).open(encoding="utf-8") as handle:
        rows = [row for line in handle if (row := json.loads(line))["dataset"] == dataset
                and row["split"] == split]
    if not rows:
        raise ValueError(f"{dataset}/{split}: no rows in {path}")
    keys = [(row["dialogue_id"], row["utterance_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{dataset}/{split}: duplicate source key")
    forbidden = {"label", "label_source", "label_source_sha256", "source_emotion"}
    if split == "test" and any(forbidden.intersection(row) for row in rows):
        raise ValueError("test labels present in inference source")
    return rows


def load_shard(path, dataset, modality, rows):
    with np.load(path, allow_pickle=False) as shard:
        arrays = {name: shard[name] for name in ARRAYS}
    n = len(rows)
    for name in KEYS:
        got = arrays[name]
        kind = "iu" if dataset == "MELD" or name == "utterance_index" else "U"
        want = [row[name] for row in rows]
        if got.shape != (n,) or got.dtype.kind not in kind or got.tolist() != want:
            raise ValueError(f"{path}: {name} does not match canonical utterance rows in order")
    features = arrays["features"]
    expected = (n, *FEATURE_SHAPES[dataset][modality])
    if features.dtype != np.float32 or features.shape != expected or not np.isfinite(features).all():
        raise ValueError(f"{path}: expected finite float32 features with shape {expected}")
    valid, reasons = arrays["valid"], arrays["missing_reason"]
    if valid.dtype != np.bool_ or valid.shape != (n,) or reasons.shape != (n,) or reasons.dtype.kind != "U":
        raise ValueError(f"{path}: invalid validity or reason array")
    if np.any(valid == (np.char.str_len(reasons) > 0)):
        raise ValueError(f"{path}: every invalid record needs a reason and every valid record needs an empty reason")
    if np.any(features[~valid] != 0):
        raise ValueError(f"{path}: invalid records must use the documented zero placeholder")
    return arrays


def load_dialogues(root, input_manifest, dataset, split, *, smoke=False):
    """Read a split's three streams, with labels exposed only for Train and Validation."""
    root = Path(root)
    authorize_test(root, input_manifest, split)
    rows = read_rows(input_manifest, dataset, split)
    filename = f"smoke_{split}.npz" if smoke else f"{split}.npz"
    modalities = {
        modality: load_shard(root / dataset / modality / filename, dataset, modality, rows)
        for modality in MODALITIES
    }
    members = OrderedDict()
    for index, row in enumerate(rows):
        members.setdefault(row["dialogue_id"], []).append(index)
    speaker_width = 2 if dataset == "IEMOCAP" else 9
    for dialogue_id, indices in members.items():
        current = [rows[ix] for ix in indices]
        speakers = np.array([row["speaker_index"] for row in current], dtype=np.int64)
        item = {
            "dialogue_id": dialogue_id,
            "utterance_ids": [row["utterance_id"] for row in current],
            "utterance_indices": [row["utterance_index"] for row in current],
            "utterance_time_seconds": np.array(
                [(row["utterance_start_seconds"], row["utterance_end_seconds"]) for row in current],
                dtype=np.float64,
            ),
            "speakers": np.eye(speaker_width, dtype=np.float32)[speakers],
            "text": [modalities["text"]["features"][indices, layer] for layer in range(4)],
            "audio": modalities["audio"]["features"][indices],
            "visual": modalities["visual"]["features"][indices],
            "valid": {name: arrays["valid"][indices] for name, arrays in modalities.items()},
            "missing_reason": {name: arrays["missing_reason"][indices] for name, arrays in modalities.items()},
        }
        if split != "test":
            item["labels"] = np.array([row["label"] if row["label"] is not None else -1 for row in current],
                                      dtype=np.int64)
        yield item


def authorize_test(root, input_manifest, split):
    if split != "test":
        return
    root = Path(root)
    configuration = json.loads((root / "extractor_config.json").read_bytes())
    if not configuration.get("full_generation_approved"):
        raise ValueError("Test is unavailable until all extractor and fit assets pass the shared gate")
    if configuration.get("raw_input_manifest_sha256") != sha256_file(input_manifest):
        raise ValueError("Test input manifest hash differs from the frozen full-generation receipt")
    if configuration.get("asset_hash_manifest_sha256") != sha256_file(root / "asset_hash_manifest.json"):
        raise ValueError("Asset manifest differs from the frozen full-generation receipt")
    for dataset in DATASETS:
        for modality in MODALITIES:
            lane = configuration["extractors"][f"{dataset}/{modality}"]
            if lane.get("state") != "frozen" or not lane.get("full_asset_keys"):
                raise ValueError(f"{dataset}/{modality}: dataset extractor is not frozen")


def shard_evidence(path, dataset, modality, rows):
    arrays = load_shard(path, dataset, modality, rows)
    input_fields = [("text_source", "text_source_sha256")]
    if modality in ("audio", "visual"):
        input_fields.append(("audio_path", "audio_sha256"))
    if modality == "visual":
        input_fields.append(("video_path", "video_sha256"))
    source_files = {}
    for file_field, hash_field in input_fields:
        for row in rows:
            source_path = row[file_field]
            if source_path is None:
                continue
            digest = row[hash_field]
            if source_path in source_files and source_files[source_path] != digest:
                raise ValueError(f"{source_path}: inconsistent source digests within a feature shard")
            source_files[source_path] = digest
    if any(not digest for digest in source_files.values()):
        raise ValueError(f"{path}: missing source digest")
    reasons, counts = np.unique(arrays["missing_reason"][~arrays["valid"]], return_counts=True)
    return {
        "path": str(path), "sha256": sha256_file(path), "shape": list(arrays["features"].shape),
        "dtype": str(arrays["features"].dtype), "valid_utterances": int(arrays["valid"].sum()),
        "invalid_utterances": dict(zip(reasons.tolist(), counts.tolist())),
        "input_file_sha256": source_files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=ROLES, required=True)
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--shard", required=True, type=Path)
    args = parser.parse_args()
    authorize_test(args.root, args.inputs, args.split)
    evidence = shard_evidence(args.shard, args.dataset, args.modality, read_rows(args.inputs, args.dataset, args.split))
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
