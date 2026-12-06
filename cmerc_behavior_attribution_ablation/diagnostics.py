"""Aggregate, descriptive diagnostics for frozen Clean-correctness ablations.

All correlations are descriptions of the current Validation cohort. In particular,
residual correlation controls a linear function of logit(C0); it is neither an
independence test nor a replacement for the paired nested-OOF comparison.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from cmerc_behavior_indicator_screening.cv import digest_groups
from cmerc_behavioral_reliability_calibration.models import (
    CALIDIST_EPS, _logit, _normalized, _raw_lambda,
)
from cmerc_behavioral_reliability_calibration.six_weight import FEATURES


def _corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 1e-25 else None


def _distribution(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Diagnostics require nonempty finite observations")
    q = np.quantile(values, [0., .01, .25, .5, .75, .99, 1.])
    iqr = q[4] - q[2]
    return {
        "n_observations": len(values), "minimum": float(q[0]), "p01": float(q[1]),
        "p25": float(q[2]), "median": float(q[3]), "p75": float(q[4]),
        "p99": float(q[5]), "maximum": float(q[6]), "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.,
        "negative_fraction": float(np.mean(values < 0.)),
        "zero_fraction": float(np.mean(values == 0.)),
        "near_zero_fraction_eps_1e_minus_10": float(np.mean(np.abs(values) <= CALIDIST_EPS)),
        "tukey_3iqr_outlier_fraction": float(np.mean((values < q[2] - 3 * iqr)
                                                     | (values > q[4] + 3 * iqr))),
        "max_abs": float(np.max(np.abs(values))),
    }


def _features(cohort):
    values = {name: cohort.features[:, i] for i, name in enumerate(FEATURES)}
    values.update(mu=cohort.instability[:, 0], delta_signed=cohort.instability[:, 1],
                  delta_absolute=np.abs(cohort.instability[:, 1]))
    return values


def _associations(tags, cohort, values):
    design = np.column_stack((np.ones(len(cohort.correct)), _logit(cohort.confidence)))

    def residual(a):
        return a - design @ np.linalg.lstsq(design, a, rcond=None)[0]

    y = np.asarray(cohort.correct, dtype=float)
    residual_y = residual(y)
    out = []
    for feature, x in values.items():
        out.append({
            **tags, "feature": feature, "n_correct": int(y.sum()),
            "n_incorrect": int((1 - y).sum()), "pearson_clean_correct": _corr(x, y),
            "spearman_clean_correct": _corr(rankdata(x), rankdata(y)),
            "partial_pearson_controlling_logit_c0": _corr(residual(x), residual_y)
                if np.ptp(x) > 0 and np.unique(y).size == 2 else None,
            "mean_correct": float(x[y == 1].mean()) if np.any(y == 1) else None,
            "mean_incorrect": float(x[y == 0].mean()) if np.any(y == 0) else None,
            "association_status": "constant_feature" if np.ptp(x) == 0 else
                                  "missing_correctness_class" if np.unique(y).size < 2 else "estimable",
            "interpretation": "descriptive_linear_association_no_significance_claim",
            **_distribution(x),
        })
    return out


def _condition_diagnostics(tags, cohort, rows, values):
    out = []
    for left, right in combinations(values, 2):
        out.append({**tags, "record_type": "feature_correlation", "feature": left,
                    "other_feature": right, "pearson": _corr(values[left], values[right]),
                    "spearman": _corr(rankdata(values[left]), rankdata(values[right]))})
    keys = set(cohort.keys)
    by_condition = defaultdict(list)
    seen = set()
    for row in rows:
        if row["seed"] != tags["seed"]:
            continue
        key = (row["dialogue_id"], row["utterance_id"], row["source_utterance_index"])
        if key not in keys:
            continue
        identity = key, row["condition"]
        if identity in seen:
            raise ValueError("Diagnostics cannot silently average duplicate behavior conditions")
        seen.add(identity)
        by_condition[row["condition"]].append(row)
    for condition, block in sorted(by_condition.items()):
        for name in ("mu", "delta", "js", "drop"):
            x = np.array([row[name] for row in block], dtype=float)
            k = np.array([row["k"] for row in block], dtype=float)
            out.append({**tags, "record_type": "observed_condition_distribution", "condition": condition,
                        "condition_role": block[0]["role"], "feature": name,
                        "coverage_fraction_of_common": len(block) / len(keys),
                        "k_min": int(k.min()), "k_max": int(k.max()), "k_mean": float(k.mean()),
                        **_distribution(x)})
    return out


def _folds_for(folds, dataset, seed):
    return [fold for fold in folds
            if fold.get("dataset", dataset) == dataset and fold.get("seed", seed) == seed
            and fold.get("cohort", "common") == "common"]


def _stability(tags, folds):
    coefficients = defaultdict(list)
    for fold in folds:
        if "slope" in fold:
            coefficients[fold["method"], "lambda"].append(float(fold["slope"]))
            continue
        names = fold.get("feature_names", [])
        weights = fold.get("coefficients", [])
        if len(names) != len(weights):
            raise ValueError("Coefficient feature names and fitted coefficients differ")
        for name, weight in zip(names, weights, strict=True):
            coefficients[fold["method"], name].append(float(weight))
    rows = []
    for (method, feature), weights in sorted(coefficients.items()):
        w = np.array(weights)
        rows.append({**tags, "method": method, "feature": feature, "n_folds": len(w),
                     "coefficient_mean": float(w.mean()),
                     "coefficient_sd": float(w.std(ddof=1)) if len(w) > 1 else 0.,
                     "coefficient_min": float(w.min()), "coefficient_max": float(w.max()),
                     "positive_fraction": float(np.mean(w > 1e-12)),
                     "negative_fraction": float(np.mean(w < -1e-12)),
                     "near_zero_fraction": float(np.mean(np.abs(w) <= 1e-12)),
                     "dominant_sign_fraction": float(max(np.mean(w > 1e-12), np.mean(w < -1e-12))),
                     "replication_unit": "outer_dialogue_fold_within_seed_descriptive"})
    return rows


def _contributions(tags, cohort, folds, values):
    groups = np.asarray([key[0] for key in cohort.keys])
    held_masks = {digest_groups([group]): groups == group for group in np.unique(groups)}
    aliases = {"delta": "delta_signed", "abs_delta": "delta_absolute"}
    out = []
    for fold in folds:
        names = [aliases.get(name, name) for name in fold.get("feature_names", [])]
        if not names or not all(name in values for name in names):
            continue
        mask = held_masks[fold["held_dialogue_sha256"]]
        x = np.column_stack([values[name][mask] for name in names])
        scales = np.asarray(fold["feature_scale"])
        if np.any(scales <= 0):
            raise ValueError("Invalid archived feature standardization")
        terms = ((x - fold["feature_mean"]) / scales) * fold["coefficients"]
        sum_abs = np.abs(terms).sum(axis=1)
        active = sum_abs > 1e-12
        ratio = np.divide(np.abs(terms.sum(axis=1)), sum_abs,
                          out=np.ones(len(terms)), where=active)
        out.append({**tags, "record_type": "held_feature_contribution_cancellation",
                    "method": fold["method"], "fold": fold["fold"],
                    "n_holdout": int(mask.sum()), "n_active": int(active.sum()),
                    "mean_absolute_total_logit_contribution": float(np.abs(terms.sum(axis=1)).mean()),
                    "mean_sum_absolute_feature_contributions": float(sum_abs.mean()),
                    "mean_cancellation_fraction": float((1 - ratio[active]).mean()) if active.any() else 0.,
                    "opposite_signed_feature_fraction": float(np.mean((terms.min(axis=1) < -1e-12)
                                                                         & (terms.max(axis=1) > 1e-12)))})
        if set(FEATURES).issubset(names):
            modality = np.column_stack([terms[:, [names.index(f"js_{m}"), names.index(f"d_{m}")]].sum(axis=1)
                                        for m in ("text", "audio", "visual")])
            total = np.abs(modality).sum(axis=1)
            active = total > 1e-12
            ratio = np.divide(np.abs(modality.sum(axis=1)), total,
                              out=np.ones(len(total)), where=active)
            out.append({**tags, "record_type": "held_modality_contribution_cancellation",
                        "method": fold["method"], "fold": fold["fold"],
                        "n_holdout": int(mask.sum()), "n_active": int(active.sum()),
                        "mean_cancellation_fraction": float((1 - ratio[active]).mean()) if active.any() else 0.,
                        "opposite_signed_modality_fraction": float(np.mean((modality.min(axis=1) < -1e-12)
                                                                              & (modality.max(axis=1) > 1e-12)))})
    return out


def _components(tags, cohort, folds):
    mu, delta = cohort.instability.T
    groups = np.asarray([key[0] for key in cohort.keys])
    unique = np.unique(groups)
    out = [{**tags, "record_type": "raw_component_distribution", "feature": name, **_distribution(x)}
           for name, x in (("mu", mu), ("delta_signed", delta), ("delta_absolute", np.abs(delta)))]
    for absolute in (False, True):
        name = "lambda_absolute" if absolute else "lambda_signed"
        raw = _raw_lambda(mu, delta, absolute)
        denominator = (np.abs(delta) if absolute else delta) + CALIDIST_EPS
        out.append({**tags, "record_type": "raw_lambda_distribution", "feature": name,
                    "formula": "(1-mu)/(abs(delta)+1e-10)" if absolute else "(1-mu)/(delta+1e-10)",
                    "denominator_abs_le_epsilon_fraction": float(np.mean(np.abs(denominator) <= CALIDIST_EPS)),
                    "delta_abs_le_1e_minus_8_fraction": float(np.mean(np.abs(delta) <= 1e-8)),
                    "delta_abs_le_1e_minus_6_fraction": float(np.mean(np.abs(delta) <= 1e-6)),
                    "local_derivative_abs_max": float(np.max((1 - mu) / denominator ** 2)),
                    **_distribution(raw)})
        for index, group in enumerate(unique):
            held = groups == group
            train = ~held
            lo, hi = float(raw[train].min()), float(raw[train].max())
            matching = [f for f in folds if "lambda_min" in f and
                        f["held_dialogue_sha256"] == digest_groups([group]) and
                        bool(f.get("absolute_delta", "absolute" in f["method"])) == absolute]
            for fold in matching:
                if fold["lambda_min"] != lo or fold["lambda_max"] != hi:
                    raise ValueError("Archived CaliDist training MinMax differs from the frozen cohort")
            scaled_train, scaled_held = _normalized(raw[train], lo, hi), _normalized(raw[held], lo, hi)
            clipped = np.clip(scaled_held, 0., 10.)
            tags_fold = {**tags, "feature": name, "fold": index, "n_train": int(train.sum()),
                         "n_holdout": int(held.sum()), "lambda_min": lo, "lambda_max": hi,
                         "constant_training_range": hi == lo,
                         "below_training_range_count": int(np.sum(raw[held] < lo)),
                         "above_training_range_count": int(np.sum(raw[held] > hi)),
                         "outside_training_range_fraction": float(np.mean((raw[held] < lo) | (raw[held] > hi))),
                         "clipped_fraction": float(np.mean(scaled_held != clipped)),
                         "matched_archived_parameter_records": len(matching)}
            for stage, x in (("training_raw", raw[train]), ("held_raw", raw[held]),
                             ("training_minmax", scaled_train), ("held_minmax_before_clip", scaled_held),
                             ("held_minmax_after_clip", clipped)):
                out.append({**tags_fold, "record_type": "fold_lambda_distribution",
                            "normalization_stage": stage, **_distribution(x)})
    return out


def diagnostics(dataset, seed, cohort, behavior_rows, folds):
    """Return public aggregate diagnostics without sample identities or labels."""
    n = len(cohort.keys)
    if (cohort.features.shape != (n, 6) or cohort.instability.shape != (n, 2)
            or not np.isfinite(cohort.features).all() or not np.isfinite(cohort.instability).all()):
        raise ValueError("Expected frozen complete six-feature common cohort")
    tags = {"dataset": dataset, "seed": seed, "cohort": "common", "n_utterances": n,
            "n_dialogues": len({key[0] for key in cohort.keys}),
            "human_review_status": "PENDING_HUMAN_REVIEW"}
    selected = _folds_for(folds, dataset, seed)
    values = _features(cohort)
    conditions = _condition_diagnostics(tags, cohort, behavior_rows, values)
    conditions.extend(_contributions(tags, cohort, selected, values))
    return {"FEATURE_ASSOCIATION": _associations(tags, cohort, values),
            "CONDITION_DIAGNOSTICS": conditions,
            "COEFFICIENT_STABILITY": _stability(tags, selected),
            "CALIDIST_COMPONENTS": _components(tags, cohort, selected)}
