"""Assemble the completed, independent Train/Validation feature audit."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
from importlib.metadata import version

import numpy as np

from meld_visual_reconstruction_v3.assets import file_sha, row_key
from .independent import DEFAULT_ORIGINAL, DEFAULT_PRIVATE, assemble_independent, plan_reconstruction
from .linear import linear_diagnostics
from .sources import CLASSES, load_sources
from .statistics import statistics_tables

LOCKED_FILES = ("independent.py", "geometry.py", "geometry_statistics.py", "encoder.py",
                "sources.py", "statistics.py", "linear.py", "PROTOCOL.json")
LOCK_DESCRIPTION = ("Freeze independent inference, legacy geometry replay, encoder and metric definitions before final "
                    "V3-only comparisons; presentation-only publication may change separately")


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def freeze_policy(private, package=None):
    """Create a reproducible private source snapshot without overwriting history."""
    private = Path(private)
    package = Path(package) if package is not None else Path(__file__).parent
    hashes = {name: file_sha(package / name) for name in LOCKED_FILES}
    target = private / "AUDIT_LOCKED_INPUT_POLICY.json"
    payload = {"source_sha256": hashes, "policy": LOCK_DESCRIPTION}
    if target.exists() and json.loads(target.read_bytes()) != payload:
        raise ValueError("Existing frozen audit policy differs; preserve it and use a new namespace")
    snapshot = private / "audit_code_snapshot"
    for name in LOCKED_FILES:
        saved = snapshot / name
        if saved.exists() and file_sha(saved) != hashes[name]:
            raise ValueError("Existing frozen audit source differs")
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in LOCKED_FILES:
        saved = snapshot / name
        if not saved.exists():
            saved.write_bytes((package / name).read_bytes())
    if not target.exists():
        target.write_bytes(_json(payload))
    return payload


def _coverage(bundle, independent):
    rows = []
    for split in ("train", "validation"):
        original = bundle["assets"]["baseline"][split]["v0_valid"]
        new = independent["valid"][split]
        n = len(new)
        rows.append({"record_type": "uniform_coverage", "split": split, "method": "independent_v3_only",
                     "cohort": "full_canonical", "total": n, "accepted": int(new.sum()),
                     "coverage": float(new.mean()), "v0_accepted": int(original.sum()),
                     "retained_v0_cohort_independently": int((original & new).sum()),
                     "new_vs_v0": int((~original & new).sum()), "lost_vs_v0": int((original & ~new).sum()),
                     "independently_recomputed": True, "reused_v0_rows": 0,
                     "invalid": int((~new).sum()), "status": "technical_candidate_only",
                     "human_review_status": "PENDING_HUMAN_REVIEW"})
        y = bundle["labels"][split]
        for emotion, name in enumerate(CLASSES):
            selected = y == emotion
            rows.append({"record_type": "uniform_missingness_by_emotion", "split": split,
                         "method": "independent_v3_only", "cohort": "emotion_aggregate", "emotion": name,
                         "total": int(selected.sum()), "accepted": int((selected & new).sum()),
                         "coverage": float(new[selected].mean()) if selected.any() else None,
                         "v0_accepted": int((selected & original).sum()),
                         "new_vs_v0": int((selected & ~original & new).sum()),
                         "lost_vs_v0": int((selected & original & ~new).sum()),
                         "reused_v0_rows": 0, "human_review_status": "PENDING_HUMAN_REVIEW"})
    return rows


def build_feature_tables(bundle, independent):
    """Pair matrices explicitly, run fixed diagnostics, and keep availability strata."""
    features, valid, keys = {}, {}, {}
    for split in ("train", "validation"):
        assets = bundle["assets"]
        features[split] = {"v0": assets["features"][split], "v3": independent["features"][split],
                           "official": bundle["official"][split]["features"]}
        valid[split] = {"v0": assets["baseline"][split]["v0_valid"], "v3": independent["valid"][split],
                       "official": bundle["official"][split]["valid"]}
        reference = [row_key(r) for r in assets["rows"][split]]
        records = independent["records"][split]
        if [row_key(c) for c in records] != reference or any(c["split"] != split for c in records):
            raise ValueError("Independent vectors lost Canonical identities/order")
        keys[split] = {name: reference for name in features[split]}
    tables = statistics_tables(features, valid, keys=keys)
    # Retain all cohort/undefined summaries. Hundreds of dimension rows with no
    # observations add no information, so only these empty dimension rows omit.
    for name, rows in tables.items():
        tables[name] = [row for row in rows if not (row.get("record_type") in
            ("dimension_pair", "dimension_distribution") and row.get("n_rows") == 0)]
    linear = linear_diagnostics(features, valid, bundle["labels"])
    tables["V0_V3_FEATURE_COMPARISON"].extend(r for r in linear if r["comparison"] == "A_v0_v3")
    tables["OFFICIAL_V3_FEATURE_COMPARISON"].extend(r for r in linear if r["comparison"] != "A_v0_v3")
    tables["V3_UNIFORM_COVERAGE"] = _coverage(bundle, independent)
    for split in ("train", "validation"):
        reference = keys[split]["v0"]
        tables["UTTERANCE_ALIGNMENT_AUDIT"].append({"record_type": "source_key_alignment", "split": split,
            "cohort": "full_canonical", "n_rows": len(reference), "keys_unique": len(reference) == len(set(reference)),
            "keys_equal": True, "order_equal": True, "ordered_key_sha256": _digest(reference),
            "reused_v0_rows_as_v3_vectors": 0, "status": "verified"})
    return tables, linear


def public_independent_proof(manifest, private):
    """Keep source hashes while withholding per-utterance cache membership lists."""
    out = deepcopy(manifest)
    details = out.pop("independent_completion_npz_sha256", {})
    out["completion_artifact_hash_summary"] = {"files": len(details), "ordered_digest": _digest(details),
                                              "individual_keys_publicly_exported": False}
    out["private_full_independent_manifest_sha256"] = file_sha(Path(private) / "v3_only/manifest.json")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--private", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--output", type=Path, default=Path("reports/meld_denseface_v0_v3_audit"))
    parser.add_argument("--prepare-only", action="store_true", help="Freeze audit definitions and run/reuse the actual same-crop check")
    parser.add_argument("--encoder-gpu", type=int)
    parser.add_argument("--encoder-gpu-uuid")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    from .geometry_statistics import geometry_tables
    from .report import publish

    if args.prepare_only:
        from meld_visual_reconstruction_v3.assets import load_assets
        from .encoder import run_check
        freeze_policy(args.private)
        evidence = args.private / "ENCODER_SAME_CROP_CHECK.json"
        if not evidence.exists():
            assets = load_assets(args.source_root, repo)
            run_check(assets, args.private, repo, gpu=args.encoder_gpu, gpu_uuid=args.encoder_gpu_uuid)
        saved = json.loads(evidence.read_text())
        if saved["experiment_code_sha256"] != file_sha(Path(__file__).with_name("encoder.py")):
            raise ValueError("Existing same-crop evidence has another experiment source")
        print(json.dumps({"status": "prepared", "policy_sha256": file_sha(args.private / "AUDIT_LOCKED_INPUT_POLICY.json"),
                          "same_crop_check_sha256": file_sha(evidence)}), flush=True)
        return

    protocol_path = Path(__file__).with_name("PROTOCOL.json")
    protocol = json.loads(protocol_path.read_text())
    if protocol["allowed_splits"] != ["train", "validation"] or protocol["linear_diagnostic"]["hyperparameter_search"]:
        raise ValueError("Frozen audit scope or linear protocol changed")
    locked_path = args.private / "AUDIT_LOCKED_INPUT_POLICY.json"
    locked = json.loads(locked_path.read_text())
    if any(file_sha(Path(__file__).with_name(name)) != expected for name, expected in locked["source_sha256"].items()):
        raise ValueError("The frozen inference, encoder or metric definitions changed")
    bundle = load_sources(args.source_root, repo)
    plan = plan_reconstruction(bundle["assets"], args.original_root, args.private, repo)
    expected_code = plan.proof["independent_code_sha256"]
    for shard in range(4):
        receipt = json.loads((args.private / f"completion_receipt_shard{shard}.json").read_text())
        if (receipt["limit"] is not None or receipt["num_shards"] != 4 or receipt["shard_index"] != shard
                or receipt["independent_code_sha256"] != expected_code):
            raise ValueError("Require every unlimited frozen independent completion shard")
    independent = assemble_independent(plan)
    print("Authenticated independent V3-only:", independent["manifest"]["acceptance_counts"], flush=True)
    tables, linear = build_feature_tables(bundle, independent)
    alignment, geometry, geometry_proof = geometry_tables(bundle["assets"], independent, args.private)
    tables["UTTERANCE_ALIGNMENT_AUDIT"].extend(alignment)
    tables["V0_V3_FEATURE_COMPARISON"].extend(geometry)
    encoder_path = args.private / "ENCODER_SAME_CROP_CHECK.json"
    encoder = json.loads(encoder_path.read_text())
    if not encoder["all_within_tolerance"] or encoder["experiment_code_sha256"] != file_sha(Path(__file__).with_name("encoder.py")):
        raise ValueError("Missing or changed actual same-crop encoder evidence")
    cross_device = [r["cpu_vs_device_v3_outputs"] for r in encoder["checks"] if r.get("cpu_vs_device_v3_outputs") is not None]
    manifest = {"schema": "meld_denseface_consistency_audit_v1", "base_commit": protocol["base_commit"],
                "run_status": "completed_feature_audit_pending_human_review", "allowed_splits": ["train", "validation"],
                "source_provenance": bundle["manifest"],
                "independent_v3": public_independent_proof(independent["manifest"], args.private),
                "encoder_same_crop_check": encoder, "encoder_evidence_sha256": file_sha(encoder_path),
                "encoder_cross_device_checks_count": len(cross_device),
                "encoder_cross_device_checks_all_pass": all(r["within_declared_tolerance"] for r in cross_device) if cross_device else None,
                "geometry": geometry_proof, "linear_diagnostics": linear,
                "protocol": protocol, "protocol_sha256": file_sha(protocol_path),
                "locked_source_policy_sha256": file_sha(locked_path),
                "execution": {name: json.loads((args.private / name).read_text()) for name in
                              ("COMPLETIONS_RUNNING.json", "GEOMETRY_RUNNING.json")},
                "publication_code_sha256": {p.name: file_sha(p) for p in Path(__file__).parent.glob("*.py")},
                "runtime": {"host": platform.node(), "python": platform.python_version(),
                            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "opencv-python")}},
                "constraints": {"test_data_accessed_this_audit": False, "cmerc_training_or_forward": False,
                                "denseface_training": False, "e1_e2_fitting": False, "new_corruptions_generated": False,
                                "historical_features_overwritten": False, "v0_vectors_in_v3_only": 0,
                                "linear_probe_models_fitted": len({(r["comparison"], r["train_source"])
                                    for r in linear if r["status"] == "completed"}), "linear_scaler_fit_split": "train"},
                "human_review_status": "PENDING_HUMAN_REVIEW", "human_annotations_received": 0}
    checkpoint = {"tables": tables, "manifest": manifest}
    aggregate = args.private / "AGGREGATE_CHECKPOINT.json"
    raw = _json(checkpoint)
    if aggregate.exists() and aggregate.read_bytes() != raw:
        raise ValueError("Existing aggregate evidence differs; preserve it and choose a new namespace")
    aggregate.write_bytes(raw)
    publish(args.output, tables, manifest)
    print(json.dumps({"status": manifest["run_status"], "coverage": independent["manifest"]["acceptance_counts"],
                      "aggregate_checkpoint_sha256": file_sha(aggregate), "output_files": 8}), flush=True)


if __name__ == "__main__":
    main()
