"""Fit the 20 Clean Validation calibrators, seal them, and only then evaluate Test."""
import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import sklearn

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json
from scripts.evaluate_checkpoint import classification_metrics, dataset_config

from . import sources
from .core import fit_logistic, grouped_oof, map_confidence, score_correctness


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "protocol.json"
DEFAULT_PARAMETERS = ROOT / "E1_PARAMETERS.json"
RUNS = tuple(f"{dataset}/{model}/{seed}" for dataset, model, seed in
             product(("IEMOCAP", "MELD"), ("m3net", "cmerc"), range(20261203, 20261208)))
FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index", "labels", "probabilities")


def now():
    return datetime.now(timezone.utc).isoformat()


def calibration_arrays(record):
    probs = record["probabilities"]
    labels = record["labels"]
    if (probs.ndim != 2 or labels.shape != (len(probs),) or labels.dtype.kind not in "iu"
            or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))
            or np.any((labels < 0) | (labels >= probs.shape[1]))
            or not np.allclose(probs.sum(axis=1), 1., rtol=0, atol=2e-6)):
        raise ValueError("Need fixed, normalized multiclass predictions with known labels")
    predicted = probs.argmax(axis=1)
    return predicted, probs.max(axis=1), (predicted == labels).astype(np.int8)


def pair_metrics(c, q, r, protocol):
    return {state: score_correctness(values, r, n_bins=protocol["bins"]["count"], epsilon=protocol["nll"]["epsilon"])
            for state, values in (("E0", c), ("E1", q))}


def stash(path, loaded, predicted, raw, correct, calibrated):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **{k: loaded[k] for k in FIELDS}, predicted=predicted, confidence=raw,
                            correct=correct, calibrated=calibrated)
    return sha256(path)


def fit_validation(local, parameter_path, groups, registry, protocol):
    if parameter_path.exists() or (local / "FIT_LOCK.json").exists():
        raise FileExistsError("The frozen calibration artifact already exists")
    config = protocol["logistic_regression"]
    parameters, summaries, archives = {}, {}, {}
    for key in RUNS:
        dataset, model, seed = key.split("/")
        loaded = sources.load_predictions(groups, registry, key, "validation")
        predicted, c, r = calibration_arrays(loaded)
        expected = 646 if dataset == "IEMOCAP" else 1109
        if len(c) != expected:
            raise ValueError(f"{key}: unsupported Validation cohort")
        a, b, iterations = fit_logistic(c, r, config)
        testable, folds = grouped_oof(c, r, loaded["dialogue_id"], config)
        covered = np.isfinite(testable)
        total = 12 if dataset == "IEMOCAP" else 114
        if len(folds) != total or sum(row["holdout_rows"] for row in folds) != expected:
            raise ValueError(f"{key}: the signed Validation dialogues did not partition into complete OOF folds")
        failed = [row for row in folds if row["status"] != "success"]
        summaries[key] = {
            "total_folds": total, "successful_folds": total - len(failed),
            "failed_folds": failed, "covered_rows": int(covered.sum()), "total_rows": len(c),
            **(pair_metrics(c[covered], testable[covered], r[covered], protocol) if covered.any() else {"E0": None, "E1": None}),
        }
        confirmed = registry[key]
        parameters[key] = {
            "dataset": dataset, "model": model, "seed": int(seed),
            "a": a, "b": b, "fit_status": "success", "n_iter": iterations,
            "validation_samples": len(c), "validation_correct": int(r.sum()), "validation_incorrect": int(len(r) - r.sum()),
            "validation_dialogues": total, "validation_predictions_sha256": confirmed["validation_predictions_sha256"],
            "validation_row_keys_sha256": loaded["known_keys_sha256"],
            "checkpoint_sha256": confirmed["checkpoint_sha256"],
        }
        archive = local / "validation" / f"{key}.npz"
        archives[key] = stash(archive, loaded, predicted, c, r, testable)
        write_json(archive.with_suffix(".folds.json"), {"selection": "leave_one_dialogue_out", "folds": folds})
        print(f"{key}: Validation fit and {total - len(failed)}/{total} held-out dialogues complete", flush=True)
    write_json(parameter_path, {
        "schema": "lyx_clean_e1_logistic_v1", "experiment": protocol["experiment"], "fit_split": "validation",
        "calibration_target": protocol["target"], "model": "q = sigmoid(a + b * raw_top1_softmax_confidence)",
        "original_checkpoints_only": True, "fit_config": config, "protocol_sha256": sha256(CONFIG),
        "canonical_split_sha256": CANONICAL_SHA, "sklearn_version": sklearn.__version__,
        "test_predictions_or_targets_opened_before_freeze": False, "calibrators": parameters,
    })
    write_json(local / "oof_summary.json", summaries)
    write_json(local / "FIT_LOCK.json", {
        "complete_records": len(parameters), "parameters_sha256": sha256(parameter_path), "protocol_sha256": sha256(CONFIG),
        "oof_summary_sha256": sha256(local / "oof_summary.json"),
        "validation_prediction_exports_sha256": archives, "test_arrays_opened": False, "sealed_at_utc": now(),
    })
    print("All 20 unconditioned Validation parameters and OOF results sealed before Test array access.", flush=True)


def apply_e1(parameters, dataset, model, seed, checkpoint_sha256, confidence):
    """Load the fixed q mapping for a specific frozen downstream checkpoint."""
    key = f"{dataset}/{model}/{seed}"
    if parameters["schema"] != "lyx_clean_e1_logistic_v1" or parameters["fit_split"] != "validation":
        raise ValueError("Expected the Clean Validation-only E1 parameter bundle")
    record = parameters["calibrators"][key]
    if (record["dataset"], record["model"], record["seed"], record["checkpoint_sha256"], record["fit_status"]) != (
            dataset, model, int(seed), checkpoint_sha256, "success"):
        raise ValueError("E1 cannot be reused on a different model, seed or checkpoint")
    return map_confidence(confidence, record["a"], record["b"])


def evaluate_test(local, parameter_file, groups, registry, protocol):
    lock = read_json(local / "FIT_LOCK.json")
    oof_file = local / "oof_summary.json"
    parameters = read_json(parameter_file)
    if (lock["test_arrays_opened"] is not False or lock["complete_records"] != 20
            or lock["parameters_sha256"] != sha256(parameter_file)
            or lock["protocol_sha256"] != sha256(CONFIG) or lock["oof_summary_sha256"] != sha256(oof_file)
            or set(parameters["calibrators"]) != set(RUNS)):
        raise ValueError("Test must wait for the complete sealed Clean Validation calibrators")
    if (local / "results.json").exists():
        raise FileExistsError("Keep the previous Test output immutable")
    oof = read_json(oof_file)
    rows = {}
    started = now()
    for key in RUNS:
        dataset, model, seed = key.split("/")
        source = registry[key]
        loaded = sources.load_predictions(groups, registry, key, "test")
        predicted, c, r = calibration_arrays(loaded)
        expected = 1622 if dataset == "IEMOCAP" else 2610
        if len(c) != expected:
            raise ValueError(f"{key}: unsupported Test sample cohort")
        q = apply_e1(parameters, dataset, model, int(seed), source["checkpoint_sha256"], c)
        scores = pair_metrics(c, q, r, protocol)
        ece_task_a_difference = abs(100 * scores["E0"]["ece"] - source["test_task_a_ece"])
        if ece_task_a_difference > 1e-10:
            raise ValueError(f"{key}: E0 ECE differs from Task A by {ece_task_a_difference:.9g} percentage points")
        classification = classification_metrics(loaded["labels"], predicted, dataset_config(dataset).class_names)
        cls = {k: classification[k] for k in ("accuracy", "weighted_f1", "macro_f1")}
        if "test_task_a_classification" in source and any(
                abs(cls[field] - value) > 1e-10 for field, value in source["test_task_a_classification"].items()):
            raise ValueError(f"{key}: frozen Test classification differs from Task A")
        rows[key] = {"dataset": dataset, "model": model, "seed": int(seed), "oof": oof[key], "test": {
            **scores, "classification": cls, "classification_E0": cls, "classification_E1": cls,
            "samples": len(c), "known_keys_sha256": loaded["known_keys_sha256"],
            "predictions_sha256": source["test_predictions_sha256"],
            "task_a_ece_delta_percentage_points": ece_task_a_difference,
            "archive_sha256": stash(local / "test" / f"{key}.npz", loaded, predicted, c, r, q),
        }}
    write_json(local / "results.json", {
        "experiment": protocol["experiment"], "status": "complete", "test_access_began_at_utc": started,
        "source_registry": registry, "fit_lock_sha256": sha256(local / "FIT_LOCK.json"), "runs": rows,
    })
    print("All 20 locked E0/E1 Test rows evaluated and verified against Task A E0.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test"))
    parser.add_argument("--asset-root", type=Path, default=sources.task_a.REPO)
    parser.add_argument("--local", type=Path, default=ROOT / "local")
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    options = parser.parse_args()
    local = options.local.resolve()
    local.mkdir(parents=True, exist_ok=True)
    protocol = read_json(CONFIG)
    groups, registry = sources.open_sources(options.asset_root)
    if set(registry) != set(RUNS):
        raise ValueError("Exactly the 20 original Validation-selected sources are required")
    operation = fit_validation if options.phase == "fit" else evaluate_test
    operation(local, options.parameters.resolve(), groups, registry, protocol)


if __name__ == "__main__":
    main()
