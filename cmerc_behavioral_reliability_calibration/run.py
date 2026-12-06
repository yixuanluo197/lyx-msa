"""Run behavior-based CMERC Clean-confidence calibration on signed Validation pairs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import scipy

from cmerc_behavior_indicator_screening.cv import calibration_bins, digest_groups, split_groups, weighted_metrics
from cmerc_behavior_indicator_screening.protocol import DATASETS, SEEDS, JOINT

from .data import load
from .models import fit_behavior, fit_calidist_lodo

PRIMARY_MODEL = "CMERC"
HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
BASE = "0143a19ec5b02eef862db9eb927db2f7b10e84e8"
MODALITIES = ("text", "audio", "visual")
INDICATORS = ("mu", "delta", "js", "drop")
FAMILIES = {
    "text": ("mild", "strong"),
    "audio": ("pitch_p1", "pitch_m1", "pitch_p2", "pitch_m2", "timbre_mild", "timbre_strong"),
    "visual": ("occlusion_10", "occlusion_20", "occlusion_30", "blur_sigma1", "blur_sigma2", "blur_sigma3"),
    "joint": JOINT,
}
CONDITION_MODE = {cond: mode for mode, conditions in FAMILIES.items() for cond in conditions}
PENALTIES = {"IEMOCAP": (.03, .1, .3), "MELD": (.003, .01, .03)}
SHRINK = {"IEMOCAP": .2, "MELD": .01}
EPS = 1e-12
PAPER = "https://proceedings.mlr.press/v306/jawad26a.html"
PAPER_HTML = "https://arxiv.org/html/2606.05799v1"


@dataclass(frozen=True)
class Cohort:
    endpoints: tuple
    channels: tuple
    values: np.ndarray


@dataclass(frozen=True)
class Endpoint:
    c0: float
    r0: int
    e1: float


def identity(row):
    return row["dialogue_id"], row["utterance_id"], row["source_utterance_index"]


def aggregate_behavior(rows, dataset, seed, severity):
    endpoints, per_condition = {}, defaultdict(dict)
    pools = {mode: defaultdict(list) for mode in FAMILIES}
    for row in sorted(rows, key=lambda row: (identity(row), row["condition"])):
        key, cond = identity(row), row["condition"]
        endpoint = Endpoint(row["c0"], row["r0"], row["e1"])
        first = endpoints.setdefault(key, endpoint)
        if (endpoint.r0 != first.r0 or endpoint.e1 != first.e1 or abs(endpoint.c0 - first.c0) > 1e-4
                or key in per_condition[cond]):
            raise ValueError(f"{dataset}/{seed}: duplicate or incompatible Clean endpoints")
        per_condition[cond][key] = row
        pools[CONDITION_MODE[cond]][key].append(row)

    def mean_behavior(records):
        return np.mean([[r[f] for f in INDICATORS] for r in records], axis=0)

    def summarize(level, name, members):
        estimates = [mean_behavior(values) for values in members.values()]
        targets = np.asarray([endpoints[key].r0 for key in members])
        k_gt1 = np.array([any(r["k"] > 1 for r in values) for values in members.values()])
        multi = int(k_gt1.sum())
        result = {
            "PRIMARY_MODEL": PRIMARY_MODEL, "dataset": dataset, "seed": seed, "severity": severity,
            "level": level, "name": name, "n_utterances": len(members),
            "n_dialogues": len({key[0] for key in members}), "k1_count": len(members) - multi, "k_gt1_count": multi,
            "max_condition_k": max(r["k"] for values in members.values() for r in values),
            "condition_coverage_mean": float(np.mean([len(values) for values in members.values()])),
            "negative_delta_fraction": float(np.mean(np.asarray(estimates)[:, 1] < 0)),
        }
        for column, feature in enumerate(INDICATORS):
            observations = np.asarray(estimates)[:, column]
            result[f"{feature}_mean"] = float(observations.mean())
            result[f"{feature}_k1_mean"] = float(observations[~k_gt1].mean()) if (~k_gt1).any() else None
            result[f"{feature}_k_gt1_mean"] = float(observations[k_gt1].mean()) if multi else None
            for label, group in ((1, "clean_correct"), (0, "clean_incorrect")):
                mask = targets == label
                result[f"{feature}_{group}_mean"] = float(observations[mask].mean()) if mask.any() else None
        return result

    notes = [
        summarize("condition", cond, {key: [row] for key, row in members.items()})
        for cond, members in sorted(per_condition.items())
    ] + [
        summarize("modality", mode, members) for mode, members in pools.items() if members
    ]

    def cohort(keys, channels, sources):
        keys = sorted(keys)
        if not keys:
            return None
        values = np.asarray([[mean_behavior(source[key]) for source in sources] for key in keys])
        if not np.isfinite(values).all():
            raise ValueError("Invalid behavior indicator tensor")
        return Cohort(tuple((key, endpoints[key]) for key in keys), channels, values)

    single = {mode: cohort(pools[mode], (mode,), [pools[mode]]) for mode in MODALITIES}
    common_keys = set.intersection(*(set(pools[mode]) for mode in MODALITIES))
    single["common"] = cohort(common_keys, MODALITIES, [pools[m] for m in MODALITIES])
    if severity == "primary":
        joint_keys = set(pools["joint"])
        if not joint_keys <= common_keys or any(len(pools["joint"][key]) != len(JOINT) for key in joint_keys):
            raise ValueError("Incomplete joint T/A/V cohort or missing registered joint condition")
        single["joint"] = cohort(joint_keys, (*MODALITIES, "joint"), [pools[m] for m in (*MODALITIES, "joint")])
    condition_cohorts = {f"condition:{cond}": cohort(members, (CONDITION_MODE[cond],),
                            [{key: [row] for key, row in members.items()}]) for cond, members in per_condition.items()}
    return {**single, **condition_cohorts}, notes


def methods_for(cohort, channel_count):
    single = tuple(range(min(channel_count, 3)))
    all_columns = (0, 1, 2, 3)
    joint = (3,)
    yield "logit_bias", "bias", (), ()
    yield "bidirectional_shared", "shared", single, all_columns
    if len(single) > 1:
        yield "bidirectional_equal", "equal", single, all_columns
        yield "bidirectional_independent", "independent", single, all_columns
    if cohort == "joint":
        yield "bidirectional_joint", "shared", joint, all_columns
        yield "bidirectional_fusion", "shared", (*single, *joint), all_columns
    columns_for_ablations = (*single, *joint) if cohort == "joint" else single
    for suffix, cols in (("mu_only", (0,)), ("delta_only", (1,)), ("mu_delta", (0, 1)),
                         ("mu_delta_js", (0, 1, 2)), ("mu_delta_d", (0, 1, 3))):
        yield f"bidirectional_{suffix}", "shared", columns_for_ablations, cols


def endpoints_for(cohort):
    return (np.asarray([getattr(e, name) for _, e in cohort.endpoints], dtype=dtype)
            for name, dtype in (("c0", float), ("r0", int), ("e1", float)))


def error_metric(y, p):
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(np.where(y == 1, np.log(clipped), np.log1p(-clipped))))


def collect_metrics(y, c0, probabilities):
    weights = np.ones(len(y))
    metrics = weighted_metrics(y, probabilities, weights)
    result = {name: metrics[name] for name in ("brier", "nll", "ece", "auroc", "auprc")}
    diff = probabilities - c0
    result.update(up_rate=float(np.mean(diff > EPS)), down_rate=float(np.mean(diff < -EPS)),
                  unchanged_rate=float(np.mean(np.abs(diff) <= EPS)), mean_confidence=float(probabilities.mean()),
                  clean_accuracy=float(y.mean()))
    gaps = [(b["mean_probability"] - b["fraction_correct"], b["weight"] / len(y))
            for b in calibration_bins(y, probabilities, weights) if b["weight"]]
    result.update(over_gap=sum(max(g, 0) * w for g, w in gaps), under_gap=sum(max(-g, 0) * w for g, w in gaps))
    ix = np.searchsorted(np.linspace(0., 1., 16)[1:], c0, side="left")
    for name, direction in (("over", 1), ("under", -1)):
        pairs = []
        for bin_id in np.unique(ix):
            mask = ix == bin_id
            empirical = y[mask].mean()
            if direction * (c0[mask].mean() - empirical) > EPS:
                pairs.append((int(mask.sum()), abs(probabilities[mask].mean() - empirical)))
        result[f"e0_{name}_bin_abs_error"] = (sum(n * gap for n, gap in pairs) / sum(n for n, _ in pairs)
                                               if pairs else None)
    return result


def select_regularization(c0, y, x, inner, kind, dataset):
    if kind == "bias":
        return 0., {}
    scores = {}
    for penalty in PENALTIES[dataset]:
        pred = np.full(len(y), np.nan)
        for fold in range(3):
            held = inner == fold
            fit = fit_behavior(c0[~held], y[~held], x[~held], kind, penalty, SHRINK[dataset])
            pred[held] = fit.predict(c0[held], x[held])
        if not np.isfinite(pred).all():
            raise ValueError("Missing inner OOF predictions")
        scores[penalty] = error_metric(y, pred)
    return min(scores, key=lambda a: (scores[a], -a)), {str(k): v for k, v in scores.items()}


def evaluate_cohort(dataset, seed, severity, name, cohort, full_folds):
    c0, y, e1 = endpoints_for(cohort)
    groups = np.asarray([key[0] for key, _ in cohort.endpoints])
    unique = np.unique(groups)
    if len(unique) < 5:
        raise ValueError(f"{dataset}/{seed}/{severity}/{name}: too few independent Dialogue groups")
    metadata = {
        "PRIMARY_MODEL": PRIMARY_MODEL, "dataset": dataset, "seed": seed, "severity": severity, "cohort": name,
        "n_utterances": len(y), "n_dialogues": len(unique),
    }
    out = {"e0": c0, "e1_existing_oof": e1}
    fits, weights, calidist_metadata = [], [], {}
    # Original lambda is applied per fixed condition. In the broader cohorts,
    # lambda uses the mean of already-reduced behavior vectors across channels.
    x = cohort.values
    original = x[:, -1, :] if name == "joint" else x.mean(axis=1)
    for absolute in (False, True):
        method = "calidist_absolute" if absolute else "calidist_signed"
        models = fit_calidist_lodo(c0, y, original[:, 0], original[:, 1], groups, absolute)
        q = np.full(len(y), np.nan)
        diagnostic = Counter()
        for dialogue in unique:
            held = groups == dialogue
            model = models[dialogue]
            q[held] = model.predict(c0[held], original[held, 0], original[held, 1])
            diag = model.diagnostics(original[held, 0], original[held, 1])
            diagnostic.update(diag)
            fits.append({**metadata, "method": method, "fold": full_folds[dialogue],
                         "held_dialogue_sha256": digest_groups([dialogue]), **model.receipt()})
        out[method] = q
        calidist_metadata[method] = dict(diagnostic)

    if not name.startswith("condition:"):
        for dialogue in unique:
            held = groups == dialogue
            train = ~held
            train_masses = Counter(groups[train])
            inner_map = split_groups(train_masses, 3)
            inner = np.asarray([inner_map[g] for g in groups[train]])
            fold_meta = {**metadata, "fold": full_folds[dialogue], "held_dialogue_sha256": digest_groups([dialogue]),
                         "training_dialogues_sha256": digest_groups(train_masses),
                         "inner_held_dialogues_sha256": [digest_groups(g for g, f in inner_map.items() if f == j)
                                                         for j in range(3)]}
            for method, kind, channels, indicators in methods_for(name, len(cohort.channels)):
                values = x[:, channels, :][:, :, indicators] if kind != "bias" else np.empty((len(y), 0, 0))
                penalty, inner_scores = select_regularization(c0[train], y[train], values[train], inner, kind, dataset)
                fit = fit_behavior(c0[train], y[train], values[train], kind, penalty, SHRINK[dataset])
                out.setdefault(method, np.full(len(y), np.nan))[held] = fit.predict(c0[held], values[held])
                receipt = fit.receipt()
                modalities = [cohort.channels[j] for j in channels]
                fits.append({**fold_meta, "method": method, "inner_nll_by_penalty": inner_scores,
                             "modalities": modalities, "indicators": [INDICATORS[j] for j in indicators],
                             "l2_penalty": penalty, "equal_weight_shrink": SHRINK[dataset], **receipt})
                for mode, weight in zip(modalities, receipt["modality_weights"], strict=True):
                    weights.append({**metadata, "method": method, "fold": full_folds[dialogue],
                                    "modality": mode, "weight": weight})
    if not all(np.isfinite(p).all() for p in out.values()):
        raise ValueError("Missing outer Dialogue predictions")
    scores = [{**metadata, "method": method, **collect_metrics(y, c0, p), **calidist_metadata.get(method, {})}
              for method, p in out.items()]
    return scores, fits, weights, (y, out)


def run_seed(job):
    dataset, seed, rows, full_folds = job
    metrics, fits, weights, behavior, curves = [], [], [], [], {}
    for severity in ("primary", "auxiliary"):
        cohorts, notes = aggregate_behavior([r for r in rows if r["role"] == severity], dataset, seed, severity)
        behavior.extend(notes)
        for name, cohort in cohorts.items():
            if cohort is None:
                raise ValueError(f"{dataset}/{seed}/{severity}: empty selected {name} cohort")
            output, records, weight_rows, curve = evaluate_cohort(dataset, seed, severity, name, cohort, full_folds)
            metrics.extend(output)
            fits.extend(records)
            weights.extend(weight_rows)
            if severity == "primary" and name in {"common", "joint"}:
                curves[dataset, name] = curve
    return metrics, fits, weights, behavior, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="Private signed formal Validation archives")
    parser.add_argument("--e1-dir", required=True, type=Path, help="Private Clean-E1 run with existing OOF")
    parser.add_argument("--raw-roster", type=Path)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--output", default=Path("reports/cmerc_behavioral_reliability_calibration"), type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists() and any(args.output.iterdir()):
        parser.error("Use at least one worker and an empty output directory")
    repo = Path(__file__).resolve().parents[1]
    try:
        data, provenance = load(args.stage, repo, args.e1_dir, raw_roster=args.raw_roster)
        jobs = []
        for dataset in DATASETS:
            rows = data[dataset]
            ref_scope = {(r["role"], r["condition"], *identity(r), r["k"]) for r in rows if r["seed"] == SEEDS[0]}
            fold_ids = {group: i for i, group in enumerate(sorted({r["dialogue_id"] for r in rows}))}
            for seed in SEEDS:
                subset = [r for r in rows if r["seed"] == seed]
                if {(r["role"], r["condition"], *identity(r), r["k"]) for r in subset} != ref_scope:
                    raise ValueError(f"{dataset}/{seed}: Dialogue/condition/K roster changed")
                jobs.append((dataset, seed, subset, fold_ids))
        print("Approved signed Validation provenance and paired Clean-E1 OOF for 10 dataset/seed jobs", flush=True)
        metrics, params, weights, behavior, curves = [], [], [], [], defaultdict(list)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, result in zip(jobs, pool.map(run_seed, jobs), strict=True):
                scores, records, learned, responses, figures = result
                metrics.extend(scores)
                params.extend(records)
                weights.extend(learned)
                behavior.extend(responses)
                for key, data_curve in figures.items():
                    curves[key].append(data_curve)
                print(f"{job[0]} seed={job[1]}: finished {len(scores)} cohort/method evaluations", flush=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"BLOCKED: {exc}\n")

    from .report import publish

    provenance.update({
        "PRIMARY_MODEL": PRIMARY_MODEL, "human_review": HUMAN_REVIEW, "base_commit": BASE,
        "validation_only": True, "test_accessed": False, "cmerc_forwards": 0, "e1_refitted": False,
        "e1_as_feature": False, "target": "clean_top1_equals_original_dataset_label", "seeds": list(SEEDS),
        "outer_folds": "leave_one_dialogue_out", "inner_folds": 3,
        "inner_criterion": "binary_nll", "strong_regularization_uses": PENALTIES, "modality_shrink": SHRINK,
        "calidist": {"paper": PAPER, "methods": PAPER_HTML, "appendix": "I.1", "epsilon": 1e-10,
                     "alpha_candidates": [-5, 5, 100], "beta_candidates": [.1, 5, 100],
                     "training_objective": "Brier", "clip_held_lambda_to": [0, 10],
                     "published_delta": "absolute", "requested_main_delta": "signed"},
        "aggregation": "Within fixed condition actual K mean, then same-input available-condition mean per modality",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "code_sha256": {str(path.relative_to(repo)): sha256(path.read_bytes()).hexdigest()
                        for path in sorted(Path(__file__).parent.glob("*.py"))},
    })
    publish(args.output, metrics, params, weights, behavior, curves, provenance)


if __name__ == "__main__":
    main()
