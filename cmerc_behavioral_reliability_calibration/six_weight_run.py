"""Fit the six-coefficient CMERC correction on Clean Validation correctness."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from cmerc_behavior_indicator_screening.cv import digest_groups
from cmerc_behavior_indicator_screening.protocol import DATASETS, JOINT, PRIMARY, SEEDS

from .models import CALIDIST_EPS, CaliDistFit
from .run import CONDITION_MODE, EPS, INDICATORS, MODALITIES, PENALTIES, collect_metrics, identity
from .six_weight import FEATURES, nested_lodo
from .six_weight_data import load_behavior, load_e1

PRIMARY_MODEL = "CMERC"
HISTORICAL = "9484d8371997d728bf6fee9454cd462996c2ba07"
PREVIOUS = "reports/cmerc_behavioral_reliability_calibration"
BASELINES = ("e0", "e1_existing_oof", "calidist_signed", "calidist_absolute")
SCOPES = {*MODALITIES, "common", "joint", *(f"condition:{c}" for c in (*PRIMARY, *JOINT))}
PROPOSED = "proposed_six_weight"
BIAS = "logit_bias"
TALLY = ("negative_delta_count", "zero_or_near_zero_delta_count",
         "lambda_below_zero_before_clip", "lambda_above_ten_before_clip")


@dataclass(frozen=True)
class Cohort:
    keys: tuple
    confidence: np.ndarray
    correct: np.ndarray
    features: np.ndarray
    instability: np.ndarray


def common_primary(rows):
    """Average observed condition summaries equally within each modality."""
    endpoint = {}
    grouped = defaultdict(dict)
    for row in rows:
        if "e1" in row:
            raise ValueError("Behavior input cannot carry E1 outputs")
        if row["condition"] not in PRIMARY:
            continue
        key = identity(row)
        cond = row["condition"]
        clean = (row["c0"], row["r0"])
        if (row["role"] != "primary" or row["k"] < 1 or endpoint.setdefault(key, clean) != clean
                or cond in grouped[key]):
            raise ValueError("Duplicate condition or inconsistent Clean endpoint")
        grouped[key][cond] = row

    keys, features, instability = [], [], []
    for key in sorted(grouped):
        by_mode = defaultdict(list)
        for cond, row in sorted(grouped[key].items()):
            by_mode[CONDITION_MODE[cond]].append([row[f] for f in INDICATORS])
        if set(by_mode) != set(MODALITIES):
            continue
        summary = np.asarray([np.mean(by_mode[m], axis=0) for m in MODALITIES])
        keys.append(key)
        features.append(summary[:, 2:].reshape(-1))  # JS, signed D in T, A, V order.
        instability.append(summary[:, :2].mean(axis=0))  # Used exclusively to verify CaliDist.
    if not keys:
        raise ValueError("No three-modality common Validation cohort")
    c, y = np.asarray([endpoint[key] for key in keys]).T
    return Cohort(tuple(keys), c, y.astype(np.int8), np.asarray(features), np.asarray(instability))


def fit_job(job):
    dataset, seed, cohort = job
    groups = np.asarray([key[0] for key in cohort.keys])
    c0, r0, x = cohort.confidence, cohort.correct, cohort.features
    proposed, folds = nested_lodo(c0, r0, x, groups, PENALTIES[dataset])
    bias, bias_folds = nested_lodo(c0, r0, np.empty((len(r0), 0)), groups, ())
    fold_ids = {group: fold for fold, group in enumerate(np.unique(groups))}
    params, weights = [], []
    for method, records in ((PROPOSED, folds), (BIAS, bias_folds)):
        if {row["held_dialogue"] for row in records} != set(fold_ids):
            raise ValueError("A six-weight or Bias-only prediction fold is missing")
        for record in records:
            group = record["held_dialogue"]
            # Dialogue IDs are private. The digest and deterministic numbered fold are published.
            tag = {"dataset": dataset, "seed": seed, "cohort": "common", "severity": "primary",
                   "method": method, "fold": fold_ids[group]}
            params.append({**tag, **{k: v for k, v in record.items() if k != "held_dialogue"}})
            if method == BIAS:
                continue
            held = groups == group
            values = x[held]
            effects = ((values - record["feature_mean"]) / record["feature_scale"]) * record["coefficients"]
            for i, mode in enumerate(MODALITIES):
                for j, indicator in enumerate(("JS", "D")):
                    k = i * 2 + j
                    weights.append({
                        **tag, "record_type": "coefficient_fold", "modality": mode,
                        "indicator": indicator, "feature": FEATURES[k], "weight": record["coefficients"][k],
                        "mean_raw_feature": float(values[:, k].mean()),
                        "mean_logit_contribution": float(effects[:, k].mean()),
                        "mean_abs_logit_contribution": float(np.abs(effects[:, k]).mean()), "n_holdout": int(held.sum()),
                    })
                contribution = effects[:, 2 * i:2 * i + 2].sum(axis=1)
                weights.append({
                    **tag, "record_type": "modality_contribution_fold", "modality": mode,
                    "indicator": "JS+D", "feature": "modality_total", "weight": None,
                    "mean_logit_contribution": float(contribution.mean()),
                    "mean_abs_logit_contribution": float(np.abs(contribution).mean()), "n_holdout": int(held.sum()),
                })
    return {PROPOSED: proposed, BIAS: bias}, params, weights


def old_artifacts(repo):
    def git_read(path):
        return subprocess.check_output(["git", "show", f"{HISTORICAL}:{PREVIOUS}/{path}"], cwd=repo)

    manifest_blob = git_read("DATA_SOURCE_MANIFEST.json")
    manifest = json.loads(manifest_blob)
    if (manifest["PRIMARY_MODEL"] != PRIMARY_MODEL or manifest["split"] != "validation" or
            manifest["test_accessed"] or manifest["target"] != "clean_top1_correct"):
        raise ValueError("Prior comparison source is outside the signed Clean Validation design")
    digests = {"DATA_SOURCE_MANIFEST.json": sha256(manifest_blob).hexdigest()}
    artifacts = {}
    for file in ("PER_SEED_METRICS.csv", "E2_PARAMETERS.json", "BEHAVIOR_INDICATOR_SUMMARY.csv"):
        raw = git_read(file)
        digests[file] = sha256(raw).hexdigest()
        if digests[file] != manifest["output_sha256"][file]:
            raise ValueError("Prior Clean calibration snapshot does not match its SHA-256")
        artifacts[file] = raw
    table = {}
    strings = {"PRIMARY_MODEL", "target", "split", "corrupted_label_preservation", "dataset",
               "severity", "cohort", "method"}
    integral = {"seed", "n_utterances", "n_dialogues", *TALLY}
    for row in csv.DictReader(io.StringIO(artifacts["PER_SEED_METRICS.csv"].decode())):
        if row["method"] not in BASELINES or row["severity"] != "primary" or row["cohort"] not in SCOPES:
            continue
        record = {key: value if key in strings else (int(value) if key in integral else float(value))
                  for key, value in row.items() if value != ""}
        key = record["dataset"], record["seed"], record["cohort"], record["method"]
        if key in table or record["PRIMARY_MODEL"] != PRIMARY_MODEL or record["split"] != "validation":
            raise ValueError("Repeated or unexpected baseline metric row")
        table[key] = {**record, "metric_source": "signed_previous_fold_aggregate"}
    expected = {(d, s, c, m) for d in DATASETS for s in SEEDS for c in SCOPES for m in BASELINES}
    if set(table) != expected:
        raise ValueError("Signed baseline table is incomplete")
    previous_parameters = json.loads(artifacts["E2_PARAMETERS.json"])
    schema = previous_parameters["schema"]
    folds = [dict(zip(schema["folds"], row, strict=True)) for row in previous_parameters["folds"]]
    variants = [dict(zip(schema["variants"], row, strict=True)) for row in previous_parameters["variants"]]
    models = {}
    for row in previous_parameters["calidist"]:
        record = dict(zip(schema["calidist"], row, strict=True))
        fold = folds[record["fold_index"]]
        if (fold["cohort"], fold["severity"]) != ("common", "primary"):
            continue
        variant = variants[record["variant_index"]]
        key = (fold["dataset"], variant["seed"], variant["method"], fold["held_dialogue_sha256"])
        fields = [record[name] for name in ("alpha", "beta", "lambda_min", "lambda_max")]
        absolute = variant["method"] == "calidist_absolute"
        if (key in models or record["epsilon"] != CALIDIST_EPS or record["absolute_delta"] != absolute
                or not record["clip_inference"]):
            raise ValueError("Wrong historical CaliDist fold")
        models[key] = CaliDistFit(*fields, train_brier=0., absolute=absolute, clip=True)
    return table, models, {
        "commit": HISTORICAL, "source_report_directory": PREVIOUS, "source_sha256": digests,
        "calidist_primary_common": "Replayed signed outer-fold alpha, beta and training MinMax. No refit.",
        "other_primary_baseline_metrics": "Copied authenticated prior aggregates for their original cohorts.",
        "condition_behavior_summary": f"{PREVIOUS}/BEHAVIOR_INDICATOR_SUMMARY.csv",
        "calidist_protocol": manifest["calidist"],
    }


def replay_baselines(dataset, seed, cohort, models, e1):
    groups = np.asarray([key[0] for key in cohort.keys])
    raw = cohort.confidence
    signals = {"e0": raw, "e1_existing_oof": np.asarray([e1[key] for key in cohort.keys])}
    for method in ("calidist_signed", "calidist_absolute"):
        q = np.full(len(raw), np.nan)
        for group in np.unique(groups):
            mask = groups == group
            fit = models[dataset, seed, method, digest_groups([group])]
            q[mask] = fit.predict(raw[mask], *cohort.instability[mask].T)
        signals[method] = q
    return signals


def verify_baseline(new, old):
    if (new["n_utterances"], new["n_dialogues"]) != (old["n_utterances"], old["n_dialogues"]):
        raise ValueError("Same-cohort baseline size changed")
    errors = {}
    for field in ("brier", "nll", "ece", "auroc", "auprc", "up_rate", "down_rate", "unchanged_rate",
                  "over_gap", "under_gap", "e0_over_bin_abs_error", "e0_under_bin_abs_error"):
        if field not in old and new.get(field) is None:
            continue
        error = abs(new[field] - old[field])
        if error > 5e-12:
            raise ValueError(f"Signed baseline replay mismatch ({new['dataset']}/{new['seed']}/"
                             f"{new['method']}/{field}: {error:.5g})")
        errors[field] = error
    return max(errors.values(), default=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="Signed private formal Validation archives")
    parser.add_argument("--e1-dir", required=True, type=Path, help="Signed existing Clean-E1 archive (comparison only)")
    parser.add_argument("--raw-roster", type=Path)
    parser.add_argument("--model-source-root", type=Path, help="Optional root for relocating signed CMERC Validation NPZ")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--output", type=Path, default=Path(PREVIOUS) / "six_weight_revision")
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists() and any(args.output.iterdir()):
        parser.error("Use at least one worker and an empty output directory")
    repo = Path(__file__).resolve().parents[1]
    try:
        behavior, sources = load_behavior(args.stage, repo, raw_roster=args.raw_roster,
                                           model_source_root=args.model_source_root)
        jobs = []
        for dataset in DATASETS:
            reference = None
            for seed in SEEDS:
                cohort = common_primary([r for r in behavior[dataset] if r["seed"] == seed])
                if reference is not None and cohort.keys != reference:
                    raise ValueError("Main fixed-condition sample roster differs across five Seeds")
                reference = cohort.keys
                jobs.append((dataset, seed, cohort))
        print("Authenticated CMERC behavior and original Clean probabilities. Fitting Brier models.", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            trained = list(pool.map(fit_job, jobs))
        print("All six-weight and Bias-only fits complete. Opening existing E1 Validation OOF for comparison.", flush=True)
        e1, e1_proof = load_e1(args.stage, repo, args.e1_dir, sources, raw_roster=args.raw_roster,
                               expected_behavior=behavior)
        archived, calidist, prior = old_artifacts(repo)
        metrics, parameters, weights, curves = [], [], [], defaultdict(list)
        replay_error = 0.
        for (dataset, seed, cohort), (fitted, params, contributions) in zip(jobs, trained, strict=True):
            groups = {key[0] for key in cohort.keys}
            replay = replay_baselines(dataset, seed, cohort, calidist, e1[dataset][seed])
            scores = {**replay, **fitted}
            for method, probability in scores.items():
                stats = collect_metrics(cohort.correct, cohort.confidence, probability)
                record = {
                    "PRIMARY_MODEL": PRIMARY_MODEL, "dataset": dataset, "seed": seed, "cohort": "common",
                    "severity": "primary", "method": method, "n_utterances": len(cohort.keys), "n_dialogues": len(groups),
                    "metric_source": "replay_signed_validation_baseline" if method in replay else "new_grouped_brier_fit",
                    **stats,
                }
                if method in replay:
                    old = archived[dataset, seed, "common", method]
                    replay_error = max(replay_error, verify_baseline(record, old))
                    record.update({k: old[k] for k in TALLY if k in old})
                metrics.append(record)
            parameters.extend(params)
            weights.extend(contributions)
            curves[dataset, "common"].append((cohort.correct, scores))
        metrics.extend(record for (_, _, scope, _), record in archived.items() if scope != "common")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"BLOCKED: {exc}\n")
    provenance = {
        **sources, "PRIMARY_MODEL": PRIMARY_MODEL, "target": "clean_top1_correct",
        "validation_only": True, "test_accessed": False, "base_model_forwards": 0, "regenerated_perturbations": 0,
        "m3net_rows_decoded": 0, "e1_used_as_feature": False, "e1_refitted": False, "e1_corrupted_computed": False,
        "existing_clean_e1_oof": e1_proof, "previous_baselines": prior,
        "primary_baseline_replay_max_absolute_metric_difference": replay_error,
        "main_condition_aggregation": "Average each signed actual-K condition first, then equally average available primary conditions per modality. Use only utterances with all three modality summaries.",
        "main_primary_conditions": list(PRIMARY), "primary_features": list(FEATURES),
        "main_validation_rosters": {f"{d}/{s}": sha256(json.dumps(c.keys, separators=(",", ":")).encode()).hexdigest()
                                    for d, s, c in jobs},
        "regularization_grid": PENALTIES, "outer_folds": "leave_one_dialogue_out", "inner_folds": 3,
        "inner_criterion": "Binary Brier; equal loss selects stronger L2",
        "model_objective": "mean Binary Brier + 0.5 * L2 * sum(six standardized weights squared)",
        "adjustment_tolerance": EPS, "groups_shared_across_seeds": True,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "code_sha256": {str(path.relative_to(repo)): sha256(path.read_bytes()).hexdigest()
                        for path in sorted(Path(__file__).parent.glob("*six_weight*.py"))},
    }
    from .six_weight_report import publish

    publish(args.output, metrics, parameters, weights, curves, provenance)


if __name__ == "__main__":
    main()
