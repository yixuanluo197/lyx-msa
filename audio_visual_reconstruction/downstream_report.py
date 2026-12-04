"""Summarize fixed AV controls without opening supervision or training inputs."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from extractor_reconstruction_v2.full_generation.store import read_json, sha256

from . import downstream as av

COHORTS = ("all_known", "common_visual_known", "official_cache")
COMPARISONS = (("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C"))
CLASSIFICATION = ("accuracy", "weighted_f1", "macro_f1")
CALIBRATION = ("ece", "mce", "nll", "brier_multiclass", "auroc_correctness", "auprc_correctness")
METRICS = (*CLASSIFICATION, *CALIBRATION, "cel", "cel_reference_logp")


def scores(metric):
    cls = metric["classification"]
    cal = metric["calibration"]
    values = {**{k: cls[k] for k in CLASSIFICATION}, **{k: cal[k] for k in CALIBRATION},
              **{k: cal[k]["total"] if cal[k] else None for k in ("cel", "cel_reference_logp")}}
    if not all(value is None or isfinite(value) for value in values.values()):
        raise ValueError("Non-finite AV reporting metric")
    return values


def collect(args, role):
    groups = defaultdict(dict)
    phase = "pretest" if role == "validation" else "evaluation"
    locked = None if role == "validation" else av.verify_barrier(args)
    expected = {dataset: av.binding(args, dataset if role == "validation" else None)
                for dataset in av.DATASETS}
    missed = []
    for arm, dataset, model, seed in av.roster():
        folder = av.run_dir(args, phase, arm, dataset, model, seed)
        metric_file = folder / f"{role}_metrics.json"
        if not metric_file.exists():
            missed.append((arm, dataset, model, seed))
            continue
        entry = read_json(metric_file)
        if ((arm, dataset, model, seed, role) != tuple(entry[k] for k in ("arm", "dataset", "model", "seed", "role"))
                or any(entry.get(k) != v for k, v in expected[dataset].items())
                or entry["predictions_sha256"] != sha256(folder / f"{role}_predictions.npz")):
            raise ValueError(f"Metric lineage mismatch: {metric_file}")
        key = av.key_for(arm, dataset, model, seed)
        if locked:
            if (entry["lock_sha256"] != args.lock_sha256
                    or entry["checkpoint_sha256"] != locked["checkpoints"][key]["checkpoint_sha256"]
                    or entry["selected_epoch"] != locked["checkpoints"][key]["selected_epoch"]):
                raise ValueError(f"Test report differs from the registered checkpoint: {key}")
        else:
            av.checkpoint_record(args, arm, dataset, model, seed)
        for cohort in COHORTS:
            result = entry[cohort]
            if result is not None:
                metric = {**scores(result), "rows": result["classification"]["labeled_rows"],
                          "checkpoint_sha256": entry["checkpoint_sha256"], "chosen_epoch": entry["selected_epoch"],
                          "metrics_sha256": sha256(metric_file)}
                groups[dataset, model, cohort, arm][seed] = metric
    if missed and not args.allow_partial:
        raise ValueError(f"Missing {role} receipts for {len(missed)} of 80 runs")
    return groups


def summarize(data):
    out = {}
    for key in METRICS:
        values = [row[key] for row in data if row[key] is not None]
        out[key] = mean(values) if values else None
        out[f"{key}_sd"] = stdev(values) if len(values) > 1 else None
    return out


def rows(groups, role):
    for dataset, model, cohort in product(av.DATASETS, av.MODELS, COHORTS):
        for arm in av.ARMS:
            available = groups[dataset, model, cohort, arm]
            if not available:
                continue
            base = {"dataset": dataset, "model": model, "role": role, "cohort": cohort, "arm": arm}
            for seed, values in sorted(available.items()):
                yield {**base, "aggregate": "per_seed", "seed": seed, "n_seeds": 1, **values}
            parts = list(available.values())
            rows = {row["rows"] for row in parts}
            if len(rows) != 1:
                raise ValueError("Scored row counts changed between seeds")
            yield {**base, "aggregate": "arm_mean", "n_seeds": len(parts), "rows": next(iter(rows)),
                   **summarize(parts)}
        for high, low in COMPARISONS:
            a, b = groups[dataset, model, cohort, high], groups[dataset, model, cohort, low]
            seeds = sorted(set(a) & set(b))
            if not seeds:
                continue
            paired = []
            for seed in seeds:
                if a[seed]["rows"] != b[seed]["rows"]:
                    raise ValueError("Cannot compare different matched evaluation cohorts")
                paired.append({key: a[seed][key] - b[seed][key] if None not in (a[seed][key], b[seed][key]) else None
                               for key in METRICS})
            yield {"dataset": dataset, "model": model, "role": role, "cohort": cohort, "arm": high,
                   "reference_arm": low, "aggregate": "paired_delta", "n_seeds": len(seeds),
                   "seed": " ".join(map(str, seeds)), "rows": a[seeds[0]]["rows"], **summarize(paired)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("validation", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--allow-partial", action="store_true", help="Report completed Validation candidate subsets")
    args = parser.parse_args()
    if args.role == "test" and (args.allow_partial or not args.lock_sha256):
        parser.error("Test reporting requires the complete frozen experiment")
    columns = ("dataset", "model", "role", "cohort", "arm", "reference_arm", "aggregate", "seed", "n_seeds",
               "rows", "chosen_epoch", "checkpoint_sha256", "metrics_sha256", *METRICS,
               *(f"{key}_sd" for key in METRICS))
    with av.inherited_trainer():
        records = list(rows(collect(args, args.role), args.role))
    if not records:
        raise ValueError("No verified result records")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    print("wrote", len(records), args.output)


if __name__ == "__main__":
    main()
