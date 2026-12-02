"""Verify freshly generated text features against both approved input and pinned V1 feature bytes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import (
    ROLE, open_job, read_json, sha256, verify_arrays, verify_repeat, write_json,
)

REPO = Path(__file__).resolve().parents[3]
V1_MANIFEST = REPO / "extractor_reconstruction/FEATURE_MANIFEST.json"
V1_MANIFEST_SHA = "741778757e3a52463ec9cd6ea467ffc5c31c6d9515ea269962cb759d088a891d"
DATASETS = ("IEMOCAP", "MELD")


def verify(runtime):
    if sha256(V1_MANIFEST) != V1_MANIFEST_SHA:
        raise ValueError("Historical feature release information changed")
    historical = read_json(V1_MANIFEST)["shards"]
    entries = {}
    for dataset in DATASETS:
        for role in ROLE:
            key = f"{dataset}/text/{role}"
            wanted = historical[key]
            path = runtime / dataset / "text" / f"{role}.npz"
            receipt_path = path.with_suffix(".json")
            receipt = read_json(receipt_path)
            rows = open_job(runtime, dataset, "text", role)
            expected_receipt = {"dataset":dataset, "modality":"text", "split":role, "dtype":"float32",
                                "rows":len(rows), "feature_sha256":sha256(path), "test_labels_accessed":False,
                                "preflight_sha256":sha256(runtime/"preflight.json")}
            if any(receipt[name] != value for name, value in expected_receipt.items()):
                raise ValueError(f"{key}: receipt does not bind the current feature shard")
            matcher = receipt["frozen_lane"]["assets"][f"{dataset.lower()}_text_model.pt"]
            if receipt["execution"]["checkpoint_sha256"] != matcher["sha256"]:
                raise ValueError(f"{key}: checkpoint no longer matches the signed text lane")
            verify_repeat(receipt["repeat"], len(rows))
            old = REPO / wanted["path"]
            if sha256(old) != wanted["sha256"] or old.stat().st_size != wanted["bytes"]:
                raise ValueError(f"{key}: historical feature shard changed")
            with np.load(path, allow_pickle=False) as current, np.load(old, allow_pickle=False) as previous:
                verify_arrays(current, dataset, "text", rows)
                for field in ("dialogue_id", "utterance_id", "utterance_index", "valid", "missing_reason"):
                    if not np.array_equal(current[field], previous[field]):
                        raise ValueError(f"{key}: new and historical text {field} differ")
                values, reference = current["features"], previous["features"]
                if values.shape != tuple(wanted["shape"]) or values.dtype != np.float32 or reference.dtype != np.float32:
                    raise ValueError(f"{key}: vector shape or dtype changed")
                exact = bool(np.array_equal(values, reference))
                delta = 0.0 if exact else float(np.max(np.abs(values - reference)))
                entries[key] = {
                    "shape": list(values.shape), "dtype": str(values.dtype), "new_feature_sha256":receipt["feature_sha256"],
                    "new_receipt_sha256":sha256(receipt_path), "frozen_checkpoint_sha256":matcher["sha256"],
                    "historical_feature_sha256":wanted["sha256"], "row_order_identical":True,
                    "repeated_inference":receipt["repeat"], "array_bitwise_equal_to_historical":exact,
                    "max_absolute_error_vs_historical":delta,
                }
    return {"scope":"New independently generated frozen V2 text, checked against original row keys and V1 feature bytes",
            "fit_performed":False, "test_labels_accessed":False,
            "v1_manifest_sha256":V1_MANIFEST_SHA, "v2_preflight_sha256":sha256(runtime/"preflight.json"),
            "shards":entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, verify(args.runtime))


if __name__ == "__main__":
    main()
