"""Run the four frozen-Validation CMERC attribution experiments without model inference."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy
from scipy.special import expit

from cmerc_behavior_indicator_screening.cv import digest_groups
from cmerc_behavior_indicator_screening.protocol import DATASETS, PRIMARY, SEEDS
from cmerc_behavioral_reliability_calibration.bidirectional_calidist import BidirectionalFit
from cmerc_behavioral_reliability_calibration.bidirectional_calidist_run import (
    BIDIRECTIONAL, baseline_error, prepare_jobs, reference_artifacts,
)
from cmerc_behavioral_reliability_calibration.models import _logit, _raw_lambda
from cmerc_behavioral_reliability_calibration.report import TAGS, dump_json
from cmerc_behavioral_reliability_calibration.run import (
    CONDITION_MODE, INDICATORS, MODALITIES, PENALTIES, collect_metrics, identity,
)
from cmerc_behavioral_reliability_calibration.six_weight import FEATURES, SixWeightFit
from cmerc_behavioral_reliability_calibration.six_weight_data import load_behavior, load_e1
from cmerc_behavioral_reliability_calibration.six_weight_run import (
    BIAS, PROPOSED, Cohort, old_artifacts, replay_baselines, verify_baseline,
)

from .fit import NotEstimable, nested_lodo, prepare_folds

BASE = "ea94f556f3f62fa5c27abe98bc9d74cdeca1731d"
OLD = "reports/cmerc_behavioral_reliability_calibration"
METHODS = {
    **{f"A_{name}": ("A", (index,)) for index, name in enumerate(FEATURES)},
    **{f"B_{mode}": ("B", (2 * index, 2 * index + 1)) for index, mode in enumerate(MODALITIES)},
    "C_js_only": ("C", (0, 2, 4)), "C_d_only": ("C", (1, 3, 5)),
    "D_mu": ("D", (6,)), "D_delta_signed": ("D", (7,)),
    "D_delta_absolute": ("D", (8,)), "D_mu_delta_signed": ("D", (6, 7)),
    "D_mu_delta_absolute": ("D", (6, 8)),
}
NAMES = (*FEATURES, "mu", "delta_signed", "delta_absolute")
METRICS = ("brier", "nll", "ece", "auroc", "auprc")


def signed_artifacts(repo, directory, files):
    """Read only the explicitly requested artifacts at the frozen base commit."""
    def read(name):
        return subprocess.check_output(["git", "show", f"{BASE}:{OLD}/{directory}/{name}"], cwd=repo)
    raw = read("DATA_SOURCE_MANIFEST.json")
    manifest = json.loads(raw)
    if (manifest["PRIMARY_MODEL"], manifest["split"], manifest["target"], manifest["test_accessed"],
        manifest["human_review_status"]) != (
            "CMERC", "validation", "clean_top1_correct", False, "PENDING_HUMAN_REVIEW"):
        raise ValueError("Frozen reference violates CMERC Clean Validation scope")
    hashes = {"DATA_SOURCE_MANIFEST.json": sha256(raw).hexdigest()}
    out = {}
    for name in files:
        raw = read(name)
        hashes[name] = sha256(raw).hexdigest()
        if hashes[name] != manifest["output_sha256"][name]:
            raise ValueError(f"Frozen reference checksum mismatch: {directory}/{name}")
        out[name] = json.loads(raw) if name.endswith(".json") else raw
    return manifest, out, hashes


def modality_cohort(rows, mode):
    """All valid primary summaries of this modality, with no missing-value imputation.

    Complete means both JS and D are observed for an utterance. As in the frozen
    common cohort, average the available accepted primary conditions equally.
    It does not require a rejected physical condition to be regenerated.
    """
    grouped, endpoints = defaultdict(dict), {}
    for row in rows:
        if "e1" in row:
            raise ValueError("E1 is forbidden in behavior inputs")
        cond = row["condition"]
        if cond not in PRIMARY or CONDITION_MODE[cond] != mode:
            continue
        key = identity(row)
        clean = row["c0"], row["r0"]
        if (row["role"] != "primary" or row["k"] < 1 or cond in grouped[key]
                or endpoints.setdefault(key, clean) != clean):
            raise ValueError("Invalid modality-specific primary condition")
        values = np.asarray([row[name] for name in INDICATORS], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Missing behavior value cannot be filled with zero")
        grouped[key][cond] = values
    keys = tuple(sorted(grouped))
    if not keys:
        raise ValueError(f"No valid {mode} cohort")
    values = np.asarray([np.mean(list(grouped[key].values()), axis=0) for key in keys])
    c0, y = np.asarray([endpoints[key] for key in keys]).T
    return Cohort(keys, c0, y.astype(np.int8), values[:, 2:], values[:, :2])


def tags(dataset, seed, cohort, scope):
    return {**TAGS, "dataset": dataset, "seed": seed, "cohort": scope, "severity": "primary",
            "n_utterances": len(cohort.keys), "n_dialogues": len({key[0] for key in cohort.keys})}


def sanitize(records, tag, method, names):
    return [{**tag, "method": method, "fold": i, "feature_names": list(names),
             **{k: v for k, v in record.items() if k != "held_dialogue"}}
            for i, record in enumerate(records)]


def evaluate_job(job):
    dataset, seed, scope, cohort = job
    c0, y = cohort.confidence, cohort.correct
    groups = np.asarray([key[0] for key in cohort.keys])
    tag = tags(dataset, seed, cohort, scope)
    matrix = (np.c_[cohort.features, cohort.instability, np.abs(cohort.instability[:, 1])]
              if scope == "common" else cohort.features)
    methods = METHODS if scope == "common" else {f"B_{scope.removesuffix('_full')}": ("B", (0, 1))}
    names = NAMES if scope == "common" else (
        f"js_{scope.removesuffix('_full')}", f"d_{scope.removesuffix('_full')}")
    rows, folds = [], []
    try:
        plan = prepare_folds(c0, y, groups)
    except NotEstimable as exc:
        # Preserve the declared protocol and expose the entire unestimable OOF
        # model rather than silently dropping the offending Dialogue.
        for method, (experiment, _) in methods.items():
            rows.append({**tag, "method": method, "experiment": experiment, "status": "not_estimable",
                         "reason": str(exc), **dict.fromkeys(METRICS)})
        return rows, folds
    for method, (experiment, indices) in methods.items():
        q, fits = nested_lodo(c0, y, matrix[:, indices], groups, PENALTIES[dataset], plan=plan)
        rows.append({**tag, "method": method, "experiment": experiment, "status": "OK",
                     "metric_source": "new_nested_brier_fit", **collect_metrics(y, c0, q)})
        folds.extend(sanitize(fits, tag, method, [names[index] for index in indices]))
    if scope != "common":
        q = np.full(len(y), np.nan)
        receipts = []
        for fold in plan.folds:
            q[fold.outer.held] = expit(plan.offset[fold.outer.held] + fold.outer.bias)
            receipts.append({"held_dialogue_sha256": fold.held_digest,
                             "training_dialogues_sha256": fold.train_digest,
                             "inner_held_dialogues_sha256": list(fold.inner_digests),
                             "intercept": fold.outer.bias, "coefficients": [], "feature_mean": [],
                             "feature_scale": [], "l2_penalty": 0.})
        rows.append({**tag, "method": BIAS, "experiment": "reference", "status": "OK",
                     "metric_source": "new_matched_brier_bias", **collect_metrics(y, c0, q)})
        folds.extend(sanitize(receipts, tag, BIAS, ()))
    return rows, folds


def replay_direct(cohort, records):
    q = np.full(len(cohort.keys), np.nan)
    groups = np.asarray([key[0] for key in cohort.keys])
    by_digest = {digest_groups([group]): groups == group for group in np.unique(groups)}
    if len(records) != len(by_digest):
        raise ValueError("Archived direct model fold count changed")
    for record in records:
        held = by_digest[record["held_dialogue_sha256"]]
        fit = SixWeightFit(*(np.asarray(record[k]) for k in ("feature_mean", "feature_scale", "coefficients")),
                           record["intercept"], record["l2_penalty"], record["training_brier"])
        x = cohort.features[held] if len(fit.coefficients) else np.empty((held.sum(), 0))
        q[held] = fit.predict(cohort.confidence[held], x)
    if not np.isfinite(q).all():
        raise ValueError("Incomplete direct model replay")
    return q


def replay_lambda(cohort, records):
    q = np.full(len(cohort.keys), np.nan)
    groups = np.asarray([key[0] for key in cohort.keys])
    by_digest = {digest_groups([group]): groups == group for group in np.unique(groups)}
    if len(records) != len(by_digest):
        raise ValueError("Archived lambda fold count changed")
    for r in records:
        held = by_digest[r["held_dialogue_sha256"]]
        fit = BidirectionalFit(*(r[k] for k in ("bias", "slope", "lambda_min", "lambda_max", "lambda_mean",
                                               "lambda_scale", "l2_penalty", "training_brier")))
        raw = _raw_lambda(*cohort.instability[held].T, r["absolute_delta"])
        q[held] = fit.predict(cohort.confidence[held], raw)
    if not np.isfinite(q).all():
        raise ValueError("Incomplete lambda replay")
    return q


def verify_fold_identity(cohort, records):
    """Every new/historical common fit must use the frozen inner memberships."""
    groups = np.asarray([key[0] for key in cohort.keys])
    plan = prepare_folds(cohort.confidence, cohort.correct, groups)
    reference = {fold.held_digest: fold for fold in plan.folds}
    for r in records:
        f = reference[r["held_dialogue_sha256"]]
        if r["training_dialogues_sha256"] != f.train_digest:
            raise ValueError("Outer fold membership differs from frozen Dialogue groups")
        # Historical Bias-only never selected a penalty and saved no inner folds.
        if r["method"] != BIAS and r["inner_held_dialogues_sha256"] != list(f.inner_digests):
            raise ValueError("Inner Dialogue membership differs between ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--e1-dir", required=True, type=Path)
    parser.add_argument("--raw-roster", type=Path)
    parser.add_argument("--model-source-root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("reports/cmerc_behavior_attribution_ablation"))
    parser.add_argument("--aggregate-checkpoint", type=Path, help="Private, aggregate-only recovery artifact")
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists() and any(args.output.iterdir()):
        parser.error("Need positive workers and an empty output directory")
    repo = Path(__file__).resolve().parents[1]
    start = time.time()
    six_manifest, reference_sha, archived, bias = reference_artifacts(repo)
    _, six, six_sha = signed_artifacts(repo, "six_weight_revision", ("E2_PARAMETERS.json",))
    bid_manifest, bid, bid_sha = signed_artifacts(repo, "bidirectional_calidist", ("FOLD_PARAMETERS.json", "PER_SEED_METRICS.csv"))
    behavior, source = load_behavior(args.stage, repo, raw_roster=args.raw_roster,
                                     model_source_root=args.model_source_root)
    primary_jobs = prepare_jobs(behavior, six_manifest)
    if bid_manifest["evaluation_roster_sha256"] != six_manifest["main_validation_rosters"]:
        raise ValueError("Archived lambda and six-weight evaluation rosters differ")
    replay_error = baseline_error(primary_jobs, archived, bias)
    jobs, rosters = [], []
    for dataset, seed, cohort in primary_jobs:
        for scope in ("common", *(f"{mode}_full" for mode in MODALITIES)):
            current = cohort if scope == "common" else modality_cohort(
                [row for row in behavior[dataset] if row["seed"] == seed], scope.removesuffix("_full"))
            jobs.append((dataset, seed, scope, current))
            rosters.append({"dataset": dataset, "seed": seed, "cohort": scope,
                            "n_utterances": len(current.keys), "n_dialogues": len({k[0] for k in current.keys}),
                            "keys_sha256": sha256(json.dumps(current.keys, separators=(",", ":")).encode()).hexdigest()})
    for dataset in DATASETS:
        for scope in ("common", *(f"{m}_full" for m in MODALITIES)):
            if len({r["keys_sha256"] for r in rosters if (r["dataset"], r["cohort"]) == (dataset, scope)}) != 1:
                raise ValueError("Modality roster changed across seeds")
    print("Authenticated all frozen inputs and common/modality rosters; fitting 16 direct ablations per seed.", flush=True)
    metrics, folds = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate_job, job): job[:3] for job in jobs}
        for future in as_completed(pending):
            rows, receipts = future.result()
            metrics.extend(rows)
            folds.extend(receipts)
            print(f"Completed {pending[future]}: {len(rows)} model metrics, {len(receipts)} folds", flush=True)
    if args.aggregate_checkpoint:
        dump_json(args.aggregate_checkpoint.with_suffix(".fitted.json"), {"metrics": metrics, "folds": folds,
                  "rosters": rosters, "base_commit": BASE})
    # E1 is opened only after all new fits are complete; no E1 object enters jobs.
    e1, e1_proof = load_e1(args.stage, repo, args.e1_dir, source, raw_roster=args.raw_roster,
                           expected_behavior=behavior)
    _, original_calidist, old_proof = old_artifacts(repo)
    import csv
    bid_rows = {(r["dataset"], int(r["seed"]), r["method"]): r
                for r in csv.DictReader(bid["PER_SEED_METRICS.csv"].decode().splitlines())}
    diagnostics_out = defaultdict(list)
    from .diagnostics import _stability, diagnostics
    for dataset, seed, cohort in primary_jobs:
        tag = tags(dataset, seed, cohort, "common")
        historical = []
        scores = replay_baselines(dataset, seed, cohort, original_calidist, e1[dataset][seed])
        for method in (BIAS, PROPOSED):
            records = [r for r in six["E2_PARAMETERS.json"]["folds"]
                       if (r["dataset"], r["seed"], r["method"]) == (dataset, seed, method)]
            scores[method] = replay_direct(cohort, records)
            historical.extend({**r, "feature_names": list(FEATURES) if method == PROPOSED else []} for r in records)
        for method in BIDIRECTIONAL.values():
            records = [r for r in bid["FOLD_PARAMETERS.json"]["folds"]
                       if (r["dataset"], r["seed"], r["method"]) == (dataset, seed, method)]
            scores[method] = replay_lambda(cohort, records)
            historical.extend({**r, "feature_names": ["lambda_absolute" if r["absolute_delta"] else "lambda_signed"]}
                              for r in records)
        for method, q in scores.items():
            row = {**tag, "method": method, "experiment": "C" if method == PROPOSED else "reference",
                   "metric_source": "authenticated_frozen_fold_replay", "status": "OK", **collect_metrics(cohort.correct, cohort.confidence, q)}
            if method in BIDIRECTIONAL.values():
                old = bid_rows[dataset, seed, method]
                old = {k: v for k, v in {**row, **{k: float(old[k]) for k in METRICS}}.items() if v is not None}
            else:
                old = archived[dataset, seed, method]
            replay_error = max(replay_error, verify_baseline(row, old))
            metrics.append(row)
        folds.extend(historical)
        current = [r for r in folds if (r["dataset"], r["seed"], r["cohort"]) == (dataset, seed, "common")]
        verify_fold_identity(cohort, current)
        result = diagnostics(dataset, seed, cohort, [r for r in behavior[dataset] if r["seed"] == seed], current)
        for key, rows in result.items():
            diagnostics_out[key].extend(rows)
    for dataset, seed, scope, cohort in jobs:
        if scope != "common":
            selected = [r for r in folds if (r["dataset"], r["seed"], r["cohort"]) == (dataset, seed, scope)]
            diagnostics_out["COEFFICIENT_STABILITY"].extend(_stability(tags(dataset, seed, cohort, scope), selected))
    metrics.sort(key=lambda r: (r["dataset"], r["cohort"], r["method"], r["seed"]))
    folds.sort(key=lambda r: (r["dataset"], r["cohort"], r["method"], r["seed"], r["fold"]))
    manifest = {
        **source, **TAGS, "base_commit": BASE, "validation_only": True, "test_accessed": False,
        "base_model_forwards": 0, "perturbations_regenerated": 0, "modality_features_reextracted": 0,
        "existing_clean_e1_oof": e1_proof, "e1_used_as_feature_or_for_selection": False, "e1_refitted": False,
        "frozen_references": {"six_weight": six_sha, "bidirectional": bid_sha,
                              "comparison_reference": reference_sha, "original_calidist": old_proof},
        "baseline_replay_max_absolute_metric_difference": replay_error,
        "rosters": rosters, "regularization_grid": PENALTIES,
        "outer_folds": "leave_one_dialogue_out", "inner_folds": 3,
        "inner_grouping_verified_identical_for_all_models": True,
        "objective": "mean Binary Brier + 0.5 * L2 * sum(w**2); unpenalized intercept",
        "standardization": "training-only population mean/std; constant-column scale=1",
        "tie_break": "Minimum pooled inner Brier, exact ties select stronger L2",
        "groups_shared_across_seeds": True, "new_method_columns": {name: [NAMES[i] for i in spec[1]] for name, spec in METHODS.items()},
        "secondary_cohort_definition": "Complete observed JS/D for a modality; equal averaging of available accepted primary conditions, no imputation; compare only its own fitted Bias-only",
        "fit_reuse": {"source": "pre-existing uncommitted modality_ablation_fit.py in reliability worktree",
                      "adaptation": "Generalized 1/2 feature columns to 1..6; explicit NotEstimable; objective, optimizer, splits unchanged"},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                    "host": platform.node(), "device": "CPU only; no CMERC inference", "workers": args.workers,
                    "elapsed_seconds": time.time() - start},
        "command": __import__("sys").argv,
        "code_sha256": {str(p.relative_to(repo)): sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    payload = {"metrics": metrics, "folds": folds, "diagnostics": dict(diagnostics_out), "manifest": manifest}
    if args.aggregate_checkpoint:
        dump_json(args.aggregate_checkpoint, payload)
    from .report import publish
    publish(args.output, **payload)
    print(f"Published {len(metrics)} metrics and {len(folds)} anonymous folds to {args.output}", flush=True)


if __name__ == "__main__":
    main()
