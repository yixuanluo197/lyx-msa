"""Screen CMERC indicators with nested, Dialogue-grouped Validation folds."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
from pathlib import Path
import platform

import numpy as np
import scipy

from .assets import load_screening_data
from .cv import build_folds, nested_oof, weighted_metrics
from .protocol import (AUXILIARY, BASE, DATASETS, FAMILIES, HUMAN_REVIEW, JOINT, METHODS, MODEL,
                       PRIMARY, SEEDS, SUPERVISION)
from .publish import publish


def vectors(rows, indices):
    """Build numeric evaluation arrays in exactly the scored row order."""
    return tuple(np.array([rows[i][field] for i in indices], dtype=float)
                 for field in ("correct", "weight"))


def diagnostic(rows, indices, weights):
    """Summarize responses over the same weighted speech-condition observations."""
    selected = [rows[i] for i in indices]
    groups = defaultdict(list)
    for row in selected:
        groups[row["condition"], row["dialogue_id"], row["utterance_id"], row["source_utterance_index"]].append(row)
    repeated = [versions for versions in groups.values() if len(versions) > 1]
    if any(len(versions) != versions[0]["k"] for versions in groups.values()):
        raise ValueError("Scoring slice has incomplete physical versions")
    return dict(
        n_dialogues=len({row["dialogue_id"] for row in selected}),
        n_utterances=len({(row["dialogue_id"], row["utterance_id"], row["source_utterance_index"]) for row in selected}),
        n_utterance_conditions=len(groups),
        n_pairs=len(selected),
        weight_sum=float(weights.sum()),
        k_multi_utterance_conditions=len(repeated),
        k_max=max(len(values) for values in groups.values()),
        flip_rate=float(np.average([row["flip"] for row in selected], weights=weights)),
        mean_js=float(np.average([row["js"] for row in selected], weights=weights)),
        mean_d=float(np.average([row["drop"] for row in selected], weights=weights)),
        mean_entropy_change=float(np.average([row["entropy_change"] for row in selected], weights=weights)),
        mean_margin_change=float(np.average([row["margin_change"] for row in selected], weights=weights)),
        calidist_mu=float(np.mean([
            np.mean([v["flip"] * v["confidence"] for v in values]) for values in repeated
        ])) if repeated else None,
        calidist_delta=float(np.mean([
            abs(values[0]["clean_confidence"] - np.mean([v["confidence"] for v in values]))
            for values in repeated
        ])) if repeated else None,
    )


def append_scores(target, predictions, rows, indices, dataset, seed, scope, severity, condition, fit):
    y, w = vectors(rows, indices)
    responses = diagnostic(rows, indices, w)
    base = weighted_metrics(y, predictions["confidence"][indices], w)
    for method in METHODS:
        metrics = weighted_metrics(y, predictions[method][indices], w)
        target.append({
            "PRIMARY_MODEL": MODEL, "supervision": SUPERVISION, "human_review": HUMAN_REVIEW,
            "dataset": dataset, "seed": seed, "scope": scope, "severity": severity, "condition": condition,
            "fit": fit, "method": method, **responses,
            "inherited_correctness_rate": float(np.average(y, weights=w)), **metrics,
            **{f"delta_{name}": value - base[name] if value is not None and base[name] is not None else None
               for name, value in metrics.items()},
        })


def scope_slices(rows, scope):
    if scope == "single":
        yield "primary", "ALL", np.flatnonzero([r["condition"] in PRIMARY for r in rows])
        yield "auxiliary", "ALL", np.flatnonzero([r["condition"] in AUXILIARY for r in rows])
        for severity, conditions in (("primary", PRIMARY), ("auxiliary", AUXILIARY)):
            for name, members in FAMILIES.items():
                indices = np.flatnonzero([r["condition"] in members and r["condition"] in conditions for r in rows])
                if len(indices):
                    yield severity, name, indices
            for condition in conditions:
                yield severity, condition, np.flatnonzero([r["condition"] == condition for r in rows])
    else:
        yield "primary", "ALL", np.arange(len(rows))
        for condition in JOINT:
            yield "primary", condition, np.flatnonzero([r["condition"] == condition for r in rows])


def run(rows_by_dataset):
    scores, parameters, curve_data = [], {}, defaultdict(list)
    for dataset in DATASETS:
        data = rows_by_dataset[dataset]
        plan = build_folds(data)
        parameters[dataset] = {"folds": plan.receipt(), "seeds": {}}
        for seed in SEEDS:
            rows = [row for row in data if row["seed"] == seed]
            primary = [row for row in rows if row["condition"] in (*PRIMARY, *JOINT)]
            all_single = [r for r in rows if r["condition"] in (*PRIMARY, *AUXILIARY)]
            joint = [r for r in rows if r["condition"] in JOINT]
            if {r["condition"] for r in rows} != set((*PRIMARY, *AUXILIARY, *JOINT)):
                raise ValueError(f"{dataset}/{seed}: missing frozen conditions")
            pooled, pooled_parameters = nested_oof(primary, [*all_single, *joint], plan)
            parameters[dataset]["seeds"][str(seed)] = {"pooled_primary": pooled_parameters}
            for scope, evaluation, train, offset in (
                ("single", all_single, [r for r in rows if r["condition"] in PRIMARY], 0),
                ("joint", joint, joint, len(all_single)),
            ):
                separate, fitted = nested_oof(train, evaluation, plan)
                parameters[dataset]["seeds"][str(seed)][scope] = fitted
                for severity, condition, indices in scope_slices(evaluation, scope):
                    append_scores(scores, separate, evaluation, indices, dataset, seed, scope,
                                  severity, condition, "separate")
                    if severity == "primary" and condition == "ALL":
                        pooled_slice = {name: q[offset:offset + len(evaluation)] for name, q in pooled.items()}
                        append_scores(scores, pooled_slice, evaluation, indices, dataset, seed, scope,
                                      severity, condition, "pooled_primary")
                        y, weights = vectors(evaluation, indices)
                        curve_data[dataset, scope].append((y, weights, {name: q[indices] for name, q in separate.items()}))
            print(f"{dataset} seed {seed}: grouped Validation fits and out-of-fold predictions complete", flush=True)
    return scores, parameters, curve_data


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="Private signed formal Validation artifacts")
    parser.add_argument("--raw-roster", type=Path, help="Signed original Train/Validation label roster")
    parser.add_argument("--output", type=Path, default=Path("reports/cmerc_behavior_indicator_screening"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory to preserve existing results")
    repo = Path(__file__).resolve().parents[1]
    try:
        rows, source = load_screening_data(args.stage, repo, raw_roster=args.raw_roster)
        expected_roles = {**dict.fromkeys((*PRIMARY, *JOINT), "primary"),
                          **dict.fromkeys(AUXILIARY, "auxiliary")}
        if source["condition_roles"] != expected_roles:
            raise ValueError("Analysis scopes differ from the signed condition roles")
        scores, parameters, curves = run(rows)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"BLOCKED: {exc}\n")
    source.update({
        "base_commit": BASE, "base_branch": "codex/formal-modality-interference-validation",
        "PRIMARY_MODEL": MODEL, "supervision": SUPERVISION, "human_review": HUMAN_REVIEW,
        "split": "validation", "test_opened": False, "e1_corrupted_computed": False,
        "cmerc_forwards": 0, "seeds": SEEDS,
        "analysis_code_sha256": {str(p.relative_to(repo)): sha_file(p)
                                 for p in sorted(Path(__file__).parent.glob("*.py"))},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    })
    publish(args.output, scores, parameters, curves, source)


if __name__ == "__main__":
    main()
