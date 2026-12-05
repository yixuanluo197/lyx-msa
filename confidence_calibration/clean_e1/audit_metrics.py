"""Independently replay saved correctness metrics using NumPy and scalar math."""
import argparse
from math import fsum, log, log1p, sqrt
from pathlib import Path
import json

import numpy as np

from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

ROOT = Path(__file__).resolve().parent
REPORTS = REPO / "reports/clean_e1_confidence_calibration"
NAMES = ("ece", "mce", "rmsce", "binary_brier", "binary_nll", "auroc", "auprc",
         "accuracy", "mean_confidence")
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")


def pair_rank(y, q):
    order = np.argsort(-q, kind="stable")
    sorted_y, sorted_q = y[order], q[order]
    thresholds = np.r_[np.flatnonzero(sorted_q[1:] != sorted_q[:-1]), len(y) - 1]
    positives = np.cumsum(sorted_y == 1)[thresholds]
    negatives = thresholds + 1 - positives
    if positives[-1] == 0 or negatives[-1] == 0:
        return None, None
    tpr = np.r_[0., positives / positives[-1]]
    fpr = np.r_[0., negatives / negatives[-1]]
    ap = float(np.diff(tpr) @ (positives / (thresholds + 1)))
    auc = float(np.diff(fpr) @ ((tpr[1:] + tpr[:-1]) / 2))
    return auc, ap


def independent(y, q, epsilon):
    boundaries = np.linspace(0., 1., 16)
    count, abs_error, squared_error, maximum = 0, [], [], []
    for i, (low, high) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        keep = ((q >= low) if i == 0 else (q > low)) & (q <= high)
        n = int(keep.sum())
        count += n
        if n:
            gap = abs(fsum(map(float, q[keep])) / n - float(y[keep].sum()) / n)
            abs_error.append(n * gap)
            squared_error.append(n * gap**2)
            maximum.append(gap)
    if count != len(q) or count == 0:
        raise ValueError("Independent binning lost scored examples")
    auc, ap = pair_rank(y, q)
    clip = np.clip(q, epsilon, 1 - epsilon)
    return {"ece": fsum(abs_error) / count, "mce": max(maximum),
            "rmsce": sqrt(fsum(squared_error) / count), "auroc": auc, "auprc": ap,
            "binary_brier": fsum((float(p) - int(t))**2 for p, t in zip(q, y, strict=True)) / count,
            "binary_nll": -fsum(log(float(p)) if t else log1p(-float(p)) for p, t in zip(clip, y, strict=True)) / count,
            "accuracy": float(y.sum()) / count, "mean_confidence": fsum(map(float, q)) / count}


def same(label, independent_values, reported, maxima):
    for key in NAMES:
        a, b = independent_values[key], reported[key]
        if a is None or b is None:
            if a is not None or b is not None:
                raise ValueError(f"Rank undefined inconsistently: {label}")
            continue
        delta = abs(a - b)
        if delta > 1e-12:
            raise ValueError(f"Independent metric disagrees: {label}/{key} ({delta:.9g})")
        maxima[key] = max(maxima[key], delta)


def open_archive(path, expected):
    if sha256(path) != expected:
        raise ValueError("Private row archive changed before independent replay")
    with np.load(path, allow_pickle=False) as arrays:
        data = {k: arrays[k] for k in arrays.files}
    probs, target = data["probabilities"], data["labels"]
    predicted = probs.argmax(axis=1)
    if (not np.array_equal(predicted, data["predicted"]) or not np.array_equal(data["confidence"], probs.max(axis=1))
            or not np.array_equal(predicted == target, data["correct"])
            or probs.shape[0] != len(target) or len(set(zip(*(data[k].tolist() for k in KEYS)))) != len(target)):
        raise ValueError("Independent argmax, raw confidence or correctness check failed")
    return data


def raw_classification(data):
    labels = data["labels"]
    predicted = data["predicted"]
    classes = data["probabilities"].shape[1]
    matrix = np.bincount(classes * labels + predicted, minlength=classes**2).reshape(classes, classes)
    support, selected = matrix.sum(1), matrix.sum(0)
    same = matrix.diagonal()
    f1 = 2 * same / np.maximum(support + selected, 1)
    return {"accuracy": float(100 * same.sum() / len(labels)),
            "weighted_f1": float(100 * (f1 @ support) / len(labels)),
            "macro_f1": float(100 * f1.mean())}


def logistic_objective_gap(c, y, a, b, regularization_c):
    # Solve the two-parameter convex objective independently by Newton updates.
    design = np.column_stack((np.ones(len(c)), c))
    penalty = np.array([0., 1 / regularization_c])
    beta = np.zeros(2)
    for _ in range(25):
        p = 1 / (1 + np.exp(-(design @ beta)))
        gradient = design.T @ (p - y) + penalty * beta
        if np.max(np.abs(gradient)) / len(y) <= 1e-12:
            break
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + np.diag(penalty)
        beta -= np.linalg.solve(hessian, gradient)
    else:
        raise ValueError("Independent Validation-only Newton audit did not converge")

    def objective(coefficients):
        logits = design @ coefficients
        loss = np.logaddexp(0, logits) - y * logits
        return (loss.sum() + 0.5 * (penalty @ coefficients**2)) / len(y)

    return abs(objective(np.array([a, b])) - objective(beta))


def verify(local, parameter_file, output_file):
    parameters = read_json(parameter_file)
    receipts = read_json(local / "results.json")
    lock = read_json(local / "FIT_LOCK.json")
    config = read_json(ROOT / "protocol.json")
    if (lock["parameters_sha256"] != sha256(parameter_file) or lock["test_arrays_opened"] is not False
            or receipts["fit_lock_sha256"] != sha256(local / "FIT_LOCK.json") or lock["complete_records"] != 20
            or len(receipts["runs"]) != 20 or set(parameters["calibrators"]) != set(receipts["runs"])
            or lock["sealed_at_utc"] >= receipts["test_access_began_at_utc"]):
        raise ValueError("Run chronology does not establish Validation-only sealed fitting")
    maxima = dict.fromkeys(NAMES, 0.)
    coefficient_gradients, objective_gaps, fold_objective_gaps = [], [], []
    oof_count, task_a_max = 0, 0.
    epsilon = config["nll"]["epsilon"]
    for key, record in receipts["runs"].items():
        fit = parameters["calibrators"][key]
        stored = record["test"]
        test = open_archive(local / "test" / f"{key}.npz", stored["archive_sha256"])
        val_path = local / "validation" / f"{key}.npz"
        val = open_archive(val_path, lock["validation_prediction_exports_sha256"][key])
        q = 1 / (1 + np.exp(-fit["a"] - fit["b"] * test["confidence"]))
        if not np.allclose(q, test["calibrated"], rtol=0, atol=5e-15):
            raise ValueError("Stored Test outputs differ from the sealed sigmoid a and b")
        if not (fit["validation_samples"] == len(val["labels"]) and fit["validation_correct"] == int(val["correct"].sum())
                and fit["validation_incorrect"] == int(len(val["labels"]) - val["correct"].sum())):
            raise ValueError("The stored calibration fit counts do not match Validation examples")
        fit_delta = 1 / (1 + np.exp(-fit["a"] - fit["b"] * val["confidence"])) - val["correct"]
        n = len(fit_delta)
        gradient_max = max(abs(fit_delta.sum() / n),
                           abs((fit_delta @ val["confidence"] + fit["b"] / config["logistic_regression"]["C"]) / n))
        objective_gap = logistic_objective_gap(val["confidence"], val["correct"], fit["a"], fit["b"],
                                               config["logistic_regression"]["C"])
        if objective_gap > 1e-10:
            raise ValueError(f"{key}: fixed sklearn fit differs from the independent L2 optimum")
        objective_gaps.append(objective_gap)
        coefficient_gradients.append(gradient_max)

        actual = raw_classification(test)
        for state in ("E0", "E1"):
            if any(abs(actual[k] - stored[f"classification_{state}"][k]) > 1e-10 for k in actual):
                raise ValueError("E0/E1 must retain identical frozen emotion classification")
        same(f"{key}/raw", independent(test["correct"], test["confidence"], epsilon), stored["E0"], maxima)
        same(f"{key}/calibrated", independent(test["correct"], q, epsilon), stored["E1"], maxima)
        task_a_max = max(task_a_max, float(stored["task_a_ece_delta_percentage_points"]))

        folds = read_json(val_path.with_suffix(".folds.json"))["folds"]
        if (len(folds) != len(set(val["dialogue_id"])) or
                {row["dialogue_id"] for row in folds} != set(val["dialogue_id"])):
            raise ValueError("OOF folds do not cover each Validation dialogue exactly once")
        evaluated = np.full_like(val["confidence"], np.nan)
        for fold in folds:
            held = fold["dialogue_id"] == val["dialogue_id"]
            if (held.sum() != fold["holdout_rows"] or (~held).sum() != fold["training_rows"]
                    or val["correct"][~held].sum() != fold["training_correct"]):
                raise ValueError("An OOF fold did not quarantine its entire dialogue")
            if fold["status"] == "success":
                c = val["confidence"][held]
                evaluated[held] = 1 / (1 + np.exp(-fold["a"] - fold["b"] * c))
                gap = logistic_objective_gap(val["confidence"][~held], val["correct"][~held],
                                             fold["a"], fold["b"], config["logistic_regression"]["C"])
                if gap > 1e-10:
                    raise ValueError(f"{key}: OOF fit differs from the held-dialogue-excluded optimum")
                fold_objective_gaps.append(gap)
                oof_count += 1
            elif np.unique(val["correct"][~held]).size != 1:
                raise ValueError("An excluded OOF fold has both correctness classes")
        if not np.allclose(evaluated, val["calibrated"], rtol=0, atol=5e-15, equal_nan=True):
            raise ValueError("Private OOF probabilities do not match exclusive held-out dialogue outputs")
        covered = np.isfinite(evaluated)
        if covered.any():
            for state, p in (("E0", val["confidence"]), ("E1", evaluated)):
                same(f"{key}/OOF/{state}", independent(val["correct"][covered], p[covered], epsilon),
                     record["oof"][state], maxima)
    fields = ("checkpoint_sha256", "effective_config_sha256", "selection_sha256", "selected_epoch",
              "validation_predictions_sha256", "validation_receipt_sha256", "validation_keys_sha256",
              "validation_known_keys_sha256", "validation_features_sha256", "validation_label_reference_sha256",
              "training_feature_manifest_sha256", "tv_alignment_sha256", "difficulty", "test_predictions_sha256",
              "test_receipt_sha256", "test_keys_sha256", "test_known_keys_sha256", "test_features_sha256",
              "test_lock_sha256", "test_label_seal_sha256", "test_reference_features_sha256", "test_task_a_ece",
              "released_source_sha256", "canonical_sha256", "source_index_revision", "source_index_sha256",
              "task_a_revision", "task_a_receipt_sha256", "task_a_metrics_sha256")
    source = {key: {name: item[name] for name in fields} for key, item in receipts["source_registry"].items()}
    output = {"complete_models": 20, "independent_test_state_replays": 40, "successful_oof_folds_checked": oof_count,
              "metric_maximum_absolute_difference": maxima,
              "task_a_ece_maximum_difference_percentage_points": task_a_max,
              "maximum_fit_gradient_absolute_per_row": max(coefficient_gradients),
              "max_validation_objective_gap_per_row": max(objective_gaps),
              "max_oof_objective_gap_per_row": max(fold_objective_gaps, default=None),
              "validation_objective_gap_tolerance_per_row": 1e-10,
              "fit_lock_sha256": receipts["fit_lock_sha256"],
              "fit_sealed_at_utc": lock["sealed_at_utc"],
              "test_access_began_at_utc": receipts["test_access_began_at_utc"],
              "emotion_classification_unchanged": True, "fit_snapshot_preceded_test": True,
              "protocol_sha256": sha256(ROOT / "protocol.json"), "parameters_sha256": sha256(parameter_file), "sources": source}
    output_file.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_file, output)
    print(json.dumps({k: v for k, v in output.items() if k != "sources"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=ROOT / "local")
    parser.add_argument("--parameters", type=Path, default=ROOT / "E1_PARAMETERS.json")
    parser.add_argument("--output", type=Path, default=REPORTS / "INDEPENDENT_AUDIT.json")
    options = parser.parse_args()
    verify(options.local, options.parameters, options.output)


if __name__ == "__main__":
    main()
