"""Validation-only source binding and exact historical Logit OOF reuse.

This module deliberately has no Test loader and does not read E1 predictions.
"""

import io
import json
from pathlib import Path
import subprocess

import numpy as np

from cmerc_availability_aware_exploratory.data import load_inputs, sha
from cmerc_availability_aware_exploratory.fit import prepare_folds
from cmerc_availability_aware_exploratory.run import input_digest


BASE = "1675716fcf93bf3af62c999cd821ae7a0499e082"
STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
REPORT = "reports/cmerc_availability_aware_exploratory"
PREVIOUS_BASE = "f5c43c0dec428ad0933916678515298f044b542b"
MODELS = {"D_pred_only": (1, 6, 11), "mu_only": (2, 7, 12), "Bias_only": ()}
CRITICAL_CODE = (
    "cmerc_availability_aware_exploratory/fit.py",
    "cmerc_availability_aware_exploratory/protocol.py",
    "cmerc_availability_aware_exploratory/data.py",
    "cmerc_availability_aware_indicator_screening/core.py",
    "cmerc_behavior_indicator_screening/cv.py",
    "cmerc_behavioral_reliability_calibration/models.py",
    "cmerc_behavioral_reliability_calibration/six_weight.py",
)


def _git(repo, path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=repo)


def _previous_manifest(repo):
    """Read only the committed Validation provenance, never Test data."""
    inventory_path = f"{REPORT}/SHA256_MANIFEST.json"
    inventory_raw = _git(repo, inventory_path)
    inventory = json.loads(inventory_raw)["files"]
    manifest_path = f"{REPORT}/DATA_SOURCE_MANIFEST.json"
    raw = _git(repo, manifest_path)
    if sha(raw) != inventory[manifest_path]:
        raise ValueError("Historical Validation manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if (manifest["base_commit"] != PREVIOUS_BASE or manifest["status"] != STATUS
            or manifest["split"] != "validation" or manifest["visual_version"] != "V0"
            or manifest["target"] != "clean_top1_correct"
            or manifest["human_review_status"] != "PENDING_HUMAN_REVIEW"
            or manifest["formal_approved_versions"] != 0 or manifest["test_data_accessed"]):
        raise ValueError("Historical Logit source violates the frozen V0 Clean Validation scope")
    for name, columns in MODELS.items():
        if columns and tuple(manifest["model_definitions"][name]["columns"]) != columns:
            raise ValueError("Historical Logit feature columns differ")
    hashes = {inventory_path: sha(inventory_raw), manifest_path: sha(raw)}
    lock = manifest["execution_lock"]
    for path in CRITICAL_CODE:
        raw_code = _git(repo, path)
        if sha(raw_code) != lock["code_sha256"][path]:
            raise ValueError("Historical fitting implementation differs from its execution lock")
        hashes[path] = sha(raw_code)
    return manifest, hashes


def _bind_jobs(jobs, manifest):
    expected = manifest["execution_lock"]["job_input_sha256"]
    observed = {}
    for job in jobs:
        if any(str(name).lower().startswith("e1") for name in job):
            raise ValueError("E1 must not enter Validation calibration inputs")
        if not np.array_equal(job["groups"], np.asarray([key[0] for key in job["keys"]])):
            raise ValueError("Dialogue groups do not align with authenticated canonical keys")
        key = f"{job['dataset']}_{job['seed']}"
        if key in observed:
            raise ValueError("Repeated dataset/seed Validation job")
        observed[key] = input_digest(job)
    if observed != expected:
        raise ValueError("Current Clean targets, indicators or canonical keys differ from historical inputs")


def load_validation(source_root, repo, private):
    """Reuse authenticated original Clean targets and 15-column NaN/mask inputs."""
    source_root, repo, private = map(Path, (source_root, repo, private))
    previous, hashes = _previous_manifest(repo)
    jobs, provenance, availability = load_inputs(source_root, repo, private)
    for key in ("signed_behavior_source", "coverage", "old_private_outputs_sha256"):
        if provenance[key] != previous["source"][key]:
            raise ValueError("Fresh Validation provenance differs from the signed exploratory source")
    _bind_jobs(jobs, previous)
    # Preserve the inherited top-level fields for the separate E1 comparator API.
    provenance = {**provenance, "piecewise_base_commit": BASE,
                  "historical_validation_manifest_sha256": hashes,
                  "same_original_clean_targets_as_previous_experiment": True,
                  "historical_logit_scope": list(MODELS),
                  "new_D_plus_mu_logit_requires_new_fit": True,
                  "test_assets_opened": False}
    return jobs, provenance, availability


def _archive(source_root, name, signatures):
    if Path(name).name != name:
        raise ValueError("Unexpected historical private artifact path")
    path = source_root / "formal_modality_interference/local/cmerc_availability_aware_exploratory" / name
    raw = path.read_bytes()
    if sha(raw) != signatures.get(name):
        raise ValueError(f"Historical Validation artifact SHA-256 mismatch: {name}")
    return raw


def load_old_logit(source_root, repo, jobs):
    """Return existing D-only/μ-only/Bias OOF scores, never substitute D+μ.

    Return `(predictions, provenance, folds)`, keyed by `(dataset, seed)`.
    The three reused models are validated against current original endpoints,
    exact columns, routing and the complete shared outer/inner Dialogue design.
    Full private archives authenticate all 310 previous model vectors; only the
    three requested model arrays are decoded for reuse.
    """
    source_root, repo = Path(source_root), Path(repo)
    previous, hashes = _previous_manifest(repo)
    _bind_jobs(jobs, previous)
    arrays = previous["private_output_sha256"]
    records = previous["private_fold_parameter_sha256"]
    expected_stems = {f"{job['dataset']}_{job['seed']}" for job in jobs}
    if set(arrays) != {f"{stem}_oof.npz" for stem in expected_stems} or set(records) != {
            f"{stem}_folds.json" for stem in expected_stems}:
        raise ValueError("Historical Validation archive ledger differs from current jobs")
    result, folds, digests = {}, {}, {}
    for job in jobs:
        dataset, seed = job["dataset"], job["seed"]
        stem = f"{dataset}_{seed}"
        raw = _archive(source_root, stem + "_oof.npz", arrays)
        ledger_raw = _archive(source_root, stem + "_folds.json", records)
        ledger = json.loads(ledger_raw)
        if (ledger["dataset"] != dataset or ledger["seed"] != seed
                or ledger["status"] != STATUS or ledger["human_review_status"] != "PENDING_HUMAN_REVIEW"
                or ledger["target"] != "clean_top1_correct" or ledger["e1_available_during_fit"]
                or ledger["input_sha256"] != input_digest(job)
                or ledger["code_signature"] != previous["execution_lock"]["code_signature"]
                or ledger["oof_sha256"] != sha(raw) or ledger["errors"]):
            raise ValueError("Historical Logit execution ledger does not match current Validation inputs")
        plan = prepare_folds(job["c0"], job["r0"], job["groups"]).receipt()
        if ledger["fold_plan"] != plan:
            raise ValueError("Historical Logit OOF Dialogue design differs")
        selected, selected_folds = {}, {}
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if len(archive.files) != 31 or set(archive.files) != set(ledger["folds"]):
                raise ValueError("Historical 31-model OOF archive is incomplete")
            for model, columns in MODELS.items():
                probability = archive[model]
                route = job["observed"][:, columns].any(axis=1) if columns else job["observed"].any(axis=1)
                if (probability.shape != job["c0"].shape or not np.isfinite(probability).all()
                        or np.any((probability < 0) | (probability > 1))
                        or not np.array_equal(probability[~route], job["c0"][~route])):
                    raise ValueError("Historical Logit probabilities or exact C0 fallback differ")
                model_folds = ledger["folds"][model]
                if len(model_folds) != len(plan["folds"]):
                    raise ValueError("Historical Logit OOF model is missing an outer fold")
                for fit, design in zip(model_folds, plan["folds"], strict=True):
                    if (fit["fold"] != design["fold"] or len(fit["coefficients"]) != len(columns)
                            or fit["held_dialogue_sha256"] != design["held_dialogue_sha256"]
                            or fit["training_dialogues_sha256"] != design["training_dialogues_sha256"]
                            or fit["inner_held_dialogues_sha256"] != design["inner_held_dialogues_sha256"]
                            or fit["inner_training_dialogues_sha256"] != design["inner_training_dialogues_sha256"]):
                        raise ValueError("Historical Logit fold parameters differ from the shared plan")
                selected[model], selected_folds[model] = probability.copy(), model_folds
        result[dataset, seed], folds[dataset, seed] = selected, selected_folds
        digests[stem + "_oof.npz"], digests[stem + "_folds.json"] = sha(raw), sha(ledger_raw)
    provenance = {"source_commit": BASE, "status": STATUS, "split": "validation", "visual": "V0",
                  "target": "clean_top1_correct", "models_reused": list(MODELS),
                  "model_columns": MODELS, "D_plus_mu_reused": False,
                  "signed_source_sha256": hashes, "private_archive_sha256": digests,
                  "n_authenticated_model_vectors": len(jobs) * 31,
                  "n_reused_model_vectors": len(jobs) * len(MODELS),
                  "exact_input_and_fold_match": True, "test_assets_opened": False,
                  "e1_used_for_reuse_or_inputs": False}
    return result, provenance, folds
