"""Verify Phase 1 delivery and aggregate evidence without loading dataset tensors."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def verify_files(folder, inventory):
    folder = Path(folder).resolve()
    for name, record in inventory.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise ValueError(f"Missing or unsafe audit file: {name}")
        if sha(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Audit artifact changed: {name}")
    actual = {p.name for p in folder.iterdir() if p.is_file()}
    if actual != set(inventory) | {"AUDIT_MANIFEST.json"}:
        raise ValueError("Audit directory and explicit manifest inventory differ")


def verify(folder, source_root=None):
    folder = Path(folder).resolve()
    manifest = read(folder / "AUDIT_MANIFEST.json")
    verify_files(folder, manifest["files"])
    required = {"SOURCE_CODE_AUDIT.md", "FEATURE_INPUT_AUDIT.md", "TRAINING_PROTOCOL_AUDIT.md",
                "METRIC_AUDIT.md", "AUDIT_SUMMARY.md"}
    if not required <= manifest["files"].keys():
        raise ValueError("Missing required Phase 1 reports")
    for path in folder.glob("*.py"):
        ast.parse(path.read_bytes(), filename=str(path))
    scope = read(folder / "AUDIT_SCOPE.json")
    if (scope["test_labels_read"] or scope["test_forwards"] or scope["formal_training_runs"]
            or scope["learning_rate_search_runs"] or scope["official_features_as_model_inputs"]):
        raise ValueError("Phase 1 scope violated")
    features = read(folder / "FEATURE_EVIDENCE.json")
    if (features["test_label_reads"] or features["test_feature_archive_reads"]
            or features["model_forwards"] or features["optimizer_steps"]
            or features["official_feature_array_deserializations"]):
        raise ValueError("Feature audit crossed its input boundary")
    if features["role_allowlist"] != ["train", "validation"]:
        raise ValueError("Unexpected feature roles")
    expected_roles = {f"{d}/{r}" for d in ("IEMOCAP", "MELD") for r in ("train", "validation")}
    if set(features["runtime_loader_probe"]) != expected_roles:
        raise ValueError("Incomplete actual loader audit")
    for record in features["runtime_loader_probe"].values():
        if (not record["official_placeholder_independence_exact"]
                or not record["reconstructed_tensor_equality_exact"]
                or not record["padding_features_labels_masks_verified"]):
            raise ValueError("Runtime input identity/mask verification failed")
    if features["runtime_loader_probe"]["IEMOCAP/train"]["unknown_raw_labels_in_actual_supervision"] != 51:
        raise ValueError("Confirmed IEMOCAP legacy supervision finding changed")
    training = read(folder / "TRAINING_EVIDENCE.json")
    if (training["actual_runs_checked"] != 20 or training["epoch_records_checked"] != 1200
            or training["runtime_source_hash_checks"] != 500
            or not training["all_runtime_source_hashes_match"]
            or training["test_labels_read"] or training["test_forward_runs"]
            or training["training_runs_started"] or training["learning_rate_search_runs"]
            or training["checkpoint_tensors_deserialized"] or training["official_feature_inputs_loaded"]):
        raise ValueError("Training evidence incomplete or outside scope")
    with (folder / "ACTUAL_RUN_CONFIGS.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    actual_runs = {(r["dataset"], r["model"], int(r["seed"])) for r in rows}
    expected_runs = {(d, m, s) for d in ("IEMOCAP", "MELD")
                     for m in ("m3net", "cmerc") for s in range(20261203, 20261208)}
    if actual_runs != expected_runs or len(rows) != 20:
        raise ValueError("Actual configuration inventory is not all twenty runs")
    metric = read(folder / "METRIC_EVIDENCE.json")
    if (metric["probe_groups_passed"] != 9 or not metric["synthetic_only"]
            or metric["test_labels_read"] or metric["test_predictions_read"]
            or metric["test_forward_calls"] or metric["official_features_loaded"]
            or metric["training_started"]):
        raise ValueError("Metric probe failed or accessed forbidden inputs")
    source = read(folder / "SOURCE_PROBES.json")
    if (source["dataset_arrays_opened"] or source["checkpoint_files_loaded"]
            or source["optimizer_steps"] or source["test_labels_read"] or source["test_forwards"]):
        raise ValueError("Source probe is not a synthetic-only audit")
    if source_root is not None:
        source_root = Path(source_root)
        for name, record in training["source_evidence"].items():
            if sha(source_root / name) != record["sha256"]:
                raise ValueError(f"Executed runtime source changed: {name}")
        for name, digest in metric["source_sha256"].items():
            if sha(source_root / name) != digest:
                raise ValueError(f"Metric/history source changed: {name}")
    return {"status": "PASS", "audit_files": len(manifest["files"]) + 1,
            "actual_runs": 20, "epoch_records": 1200, "runtime_source_hash_checks": 500,
            "metric_synthetic_groups": 9, "test_labels_read": False,
            "formal_training_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source-root", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.audit_dir, arguments.source_root), indent=2))
