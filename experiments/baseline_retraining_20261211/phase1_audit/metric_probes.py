"""Audit metric semantics with synthetic arrays only; never opens experiment data."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(source_root):
    source_root = Path(source_root).resolve()
    sys.path.insert(0, str(source_root))
    from downstream_v2.metrics import CLASSES, VIEWS, evaluate
    from evaluation_metrics import calibration_metrics

    checked = []
    maxima = {"classification": 0., "calibration": 0., "ranking": 0., "cel": 0.}

    def same(name, actual, expected, group, tol=2e-10):
        delta = abs(float(actual)-float(expected))
        maxima[group] = max(maxima[group], delta)
        if not delta <= tol:
            raise AssertionError(f"{name}: {actual} != {expected}")

    def manual_calibration(y, p, bins):
        confidence = p.max(axis=1)
        correct = (p.argmax(axis=1) == y).astype(float)
        edges = np.linspace(0, 1, bins+1)
        errors, weights = [], []
        for left, right in zip(edges[:-1], edges[1:]):
            take = (confidence > left) & (confidence <= right)
            if take.any():
                errors.append(abs(correct[take].mean()-confidence[take].mean()))
                weights.append(take.sum()/len(y))
        return (100*np.dot(weights, errors), 100*max(errors),
                100*np.sqrt(np.dot(weights, np.square(errors))))

    for dataset, classes in CLASSES.items():
        k = len(classes)
        rng = np.random.default_rng(111 if k == 6 else 112)
        p = rng.dirichlet(np.ones(k), size=101)
        y = rng.integers(0, k, size=101)
        # Synthetic unknown row contains unusable probabilities and must be masked first.
        p[-1] = np.nan; y[-1] = -1
        actual = evaluate(y, p, dataset=dataset)
        take = y >= 0; truth = y[take]; pred = p[take].argmax(axis=1)
        cls, cal = actual["classification"], actual["calibration"]
        same(dataset+" Accuracy", cls["accuracy"], 100*accuracy_score(truth, pred), "classification")
        for key, average in (("weighted_f1", "weighted"), ("macro_f1", "macro")):
            same(dataset+" "+key, cls[key], 100*f1_score(truth, pred, average=average,
                 labels=np.arange(k), zero_division=0), "classification")
        manual = manual_calibration(truth, p[take], 15)
        for key, expected in zip(("ece", "mce", "rmsce"), manual):
            same(dataset+" "+key, cal[key], expected, "calibration")
        correct = truth == pred; confidence = p[take].max(axis=1)
        same(dataset+" AUROC", cal["auroc_correctness"], 100*roc_auc_score(correct, confidence), "ranking")
        same(dataset+" AUPRC", cal["auprc_correctness"], 100*average_precision_score(correct, confidence), "ranking")
        assert cls["labeled_rows"] == 100 and cls["excluded_rows"] == 1
        assert [r["class_name"] for r in cls["classwise"]] == list(classes)
        checked.append(dataset+": independent sklearn classification/ranking, hand-calibration, unknown exclusion")

    # Boundary equality goes into the lower interval ((m-1)/M,m/M].
    confidence = np.array([1/3, 2/3, 1.])
    p = np.column_stack([confidence, np.repeat(((1-confidence)/5)[:, None], 5, axis=1)])
    y = np.array([0, 1, 0])
    cal = evaluate(y, p, dataset="IEMOCAP", n_bins=3)["calibration"]
    assert [r["index"] for r in cal["bins"]] == [0, 1, 2]
    for key, expected in zip(("ece", "mce", "rmsce"), manual_calibration(y, p, 3)):
        same("boundary "+key, cal[key], expected, "calibration")
    checked.append("exact confidence-bin boundaries and p=1")

    y = np.array([0, 1, -1])
    p = np.array([[.7, .1, .05, .05, .05, .05], [.8, .1, .025, .025, .025, .025], [np.nan]*6])
    removed = {view: p.copy() for view in VIEWS}
    removed["text"][0] = [.9, .02, .02, .02, .02, .02]
    removed["text"][1] = [.65, .25, .025, .025, .025, .025]
    cal = evaluate(y, p, dataset="IEMOCAP", removed_probabilities=removed)["calibration"]
    same("probability CEL", cal["cel"]["total"], .35, "cel")
    same("logp CEL", cal["cel_reference_logp"]["total"], np.log(.9/.7)+np.log(.25/.1), "cel")
    assert cal["cel"]["by_removal"]["visual"] == 0
    checked.append("five-view probability CEL versus released-logp CEL, mask first")

    q = np.array([.71, .72]); p = np.column_stack([q, np.repeat(((1-q)/5)[:, None], 5, axis=1)])
    cal = evaluate([0, 1], p, dataset="IEMOCAP")["calibration"]
    same("RMSCE is not individual RMSE", cal["rmsce"], 21.5, "calibration")
    assert abs(cal["rmse_correctness"]-cal["rmsce"]) > 20
    checked.append("bin-weighted RMSCE kept distinct from per-utterance correctness RMSE")

    # All correct: neither correctness-ranking metric is estimable.
    cal = evaluate([0], [[1., 0, 0, 0, 0, 0]], dataset="IEMOCAP")["calibration"]
    assert cal["auroc_correctness"] is None and cal["auprc_correctness"] is None
    checked.append("one correctness class -> AUROC/AUPRC None")

    # Unobserved fixed classes still enter macro-F1 with zero F1.
    cls = evaluate([0], [[1., 0, 0, 0, 0, 0]], dataset="IEMOCAP")["classification"]
    same("fixed absent-class MacroF1", cls["macro_f1"], 100/6, "classification")
    checked.append("Macro-F1 over complete fixed class roster, zero-division=0")

    invalids = [([-1], [[1., 0, 0, 0, 0, 0]], {}),
                ([6], [[1., 0, 0, 0, 0, 0]], {}),
                ([0], [[.9, 0, 0, 0, 0, 0]], {}),
                ([0], [[1., 0, 0, 0, 0, 0]], {"removed_probabilities": {"text": [[1., 0, 0, 0, 0, 0]]}})]
    for truth, probability, kwargs in invalids:
        try:
            evaluate(truth, probability, dataset="IEMOCAP", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid metric input silently accepted")
    checked.append("reject empty target cohort, out-of-range labels, nonnormalized probabilities, incomplete CEL views")

    q = np.array([.9, .6]); p_correct = np.column_stack([q, np.repeat(((1-q)/5)[:, None], 5, axis=1)])
    p_wrong = p_correct[:, [1, 0, 2, 3, 4, 5]]
    separate = np.mean([calibration_metrics([0, 0], a)["ece"] for a in (p_correct, p_wrong)])
    pooled = calibration_metrics([0, 0, 0, 0], np.concatenate([p_correct, p_wrong]))["ece"]
    assert abs(separate-pooled) > 20
    checked.append("per-seed mean ECE differs from pooled-seed ECE")

    return {"status": "PASS", "synthetic_only": True, "test_labels_read": False,
            "test_predictions_read": False, "test_forward_calls": 0,
            "official_features_loaded": False, "training_started": False,
            "probe_groups_passed": len(checked), "checks": checked,
            "max_absolute_error": maxima,
            "synthetic_pooled_vs_separate_ece": {"per_seed_mean_percent": float(separate),
                                                 "pooled_percent": float(pooled)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source_root)
    files = ["downstream_v2/metrics.py", "evaluation_metrics.py", "scripts/evaluate_checkpoint.py",
             "reports/baseline_metrics_tables/generate_tables.py", "reports/baseline_metrics_tables/TABLES.md",
             "reports/baseline_metrics_tables/METRIC_AND_DATA_AUDIT.md",
             "reports/baseline_metrics_tables/summary_metrics.csv", "reports/baseline_metrics_tables/per_seed_metrics.csv",
             "reports/baseline_metrics_tables/SOURCE_HASHES.json",
             "reports/clean_e1_confidence_calibration/FINAL_REPORT.md",
             "reports/clean_e1_confidence_calibration/INDEPENDENT_AUDIT.md",
             "audio_visual_reconstruction/downstream.py"]
    result["source_root"] = str(args.source_root.resolve())
    result["script_sha256"] = sha(Path(__file__))
    result["read_boundary"] = {
        "test_labels": "not opened", "test_prediction_arrays": "not opened",
        "train_validation_predictions": "not needed; no dataset arrays opened",
        "historical_test_aggregate_reports": "read only as historical reference",
        "official_model_source": "static git-show comparison only; no officialfeatureinputs"}
    official = subprocess.check_output(
        ["git", "show", "815c7c060914f5b55db816c0ba3662b11d08552f:train_cm.py"], cwd=args.source_root)
    result["official_CEL_reference"] = {
        "repository": "https://github.com/HITSZ-HLT/CMERC",
        "commit": "815c7c060914f5b55db816c0ba3662b11d08552f", "git_object": "train_cm.py",
        "lines": [261, 282], "sha256": hashlib.sha256(official).hexdigest(),
        "read_via": "git show; source text only"}
    result["source_sha256"] = {name: sha(args.source_root/name) for name in files}
    result["class_order"] = {"IEMOCAP": ["happy", "sad", "neutral", "angry", "excited", "frustrated"],
                             "MELD": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]}
    result["limitations"] = ["No fresh historical Test-statistic or Test-bin recomputation.",
                              "Historical signed calibration gaps are reference evidence, not causal identification."]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"probe_groups_passed": result["probe_groups_passed"], "status": result["status"],
                      "max_absolute_error": result["max_absolute_error"]}, indent=2))


if __name__ == "__main__":
    main()
