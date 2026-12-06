"""Leakage-checked nested Dialogue folds and weighted correctness metrics."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


OUTER_FOLDS = 5
INNER_FOLDS = 3
CANDIDATE_C = (0.1, 1.0, 10.0)
N_BINS = 15
NLL_EPS = 1e-15
FEATURES = ("confidence", "js", "drop")
METHODS = {
    "confidence": (0,),
    "confidence_js": (0, 1),
    "confidence_d": (0, 2),
    "confidence_js_d": (0, 1, 2),
}


def digest_groups(groups):
    return sha256(json.dumps(sorted(groups), separators=(",", ":")).encode()).hexdigest()


def split_groups(masses, count):
    if len(masses) < count:
        raise ValueError(f"Need at least {count} Dialogue groups for grouped cross-validation")
    loads = [0.0] * count
    assignment = {}
    for group in sorted(masses, key=lambda g: (-masses[g], g)):
        fold = min(range(count), key=loads.__getitem__)
        assignment[group] = fold
        loads[fold] += masses[group]
    return assignment


@dataclass(frozen=True)
class FoldPlan:
    outer: dict
    inner: tuple

    def receipt(self):
        return {
            "strategy": "Greedy largest weighted Dialogue mass first, tie lexicographic group ID and lowest fold ID",
            "outer_k": OUTER_FOLDS,
            "inner_k": INNER_FOLDS,
            "outer": [
                group_summary({g for g, f in self.outer.items() if f == fold}) for fold in range(OUTER_FOLDS)
            ],
            "inner_by_outer": [
                [group_summary({g for g, f in membership.items() if f == fold}) for fold in range(INNER_FOLDS)]
                for membership in self.inner
            ],
        }


def group_summary(groups):
    return {"n_dialogues": len(groups), "groups_sha256": digest_groups(groups)}


def build_folds(rows):
    """Fix common folds from response-independent group masses before any fit."""
    if not rows:
        raise ValueError("A nonempty Dialogue roster is required to build grouped folds")
    seeds = {row["seed"] for row in rows}
    weight_by_group_seed = {}
    for row in rows:
        weight = float(row["weight"])
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Rows need finite positive version weights")
        weight_by_group_seed.setdefault(row["dialogue_id"], {}).setdefault(row["seed"], []).append(weight)
    masses = {}
    for group, by_seed in weight_by_group_seed.items():
        if set(by_seed) != seeds:
            raise ValueError("Dialogue coverage differs across model seeds")
        per_seed = [fsum(weights) for weights in by_seed.values()]
        if max(per_seed) - min(per_seed) > 1e-10:
            raise ValueError("Dialogue evaluation mass differs across model seeds")
        masses[group] = min(per_seed)
    outer = split_groups(masses, OUTER_FOLDS)
    inner = tuple(split_groups({g: mass for g, mass in masses.items() if outer[g] != fold}, INNER_FOLDS)
                  for fold in range(OUTER_FOLDS))
    return FoldPlan(outer, inner)


def check_outcomes(y, w):
    if (y.ndim != 1 or not y.size or y.shape != w.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(w).all() or np.any(w <= 0) or not np.isfinite(w.sum())):
        raise ValueError("Expected nonempty binary outcomes and strictly positive finite weights")


def check_metrics(y, p, w):
    y, p, w = [np.asarray(value, dtype=np.float64) for value in (y, p, w)]
    check_outcomes(y, w)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected one finite probability in [0, 1] per outcome")
    return y, p, w


def weighted_nll(y, p, w):
    probability = np.clip(p, NLL_EPS, 1 - NLL_EPS)
    return float(np.average(-np.where(y == 1, np.log(probability), np.log1p(-probability)), weights=w))


def calibration_bins(y, p, w):
    # Match the original Clean reliability definition at bin boundaries.
    edges = np.linspace(0, 1, N_BINS + 1)
    keys = np.searchsorted(edges[1:], p, side="left")
    bins = []
    for index in range(N_BINS):
        select = keys == index
        mass = float(w[select].sum())
        bins.append({
            "bin": index, "left": float(edges[index]), "right": float(edges[index + 1]),
            "weight": mass,
            "mean_probability": float(np.average(p[select], weights=w[select])) if mass else None,
            "fraction_correct": float(np.average(y[select], weights=w[select])) if mass else None,
        })
    return bins


def reliability_bins(y, p, w):
    """Return fixed-width reliability bin aggregates with absolute sample weight."""
    return calibration_bins(*check_metrics(y, p, w))


def ranked_masses(y, p, w):
    # Aggregate tied scores as a single decision threshold.
    order = np.argsort(-p, kind="stable")
    begin = np.r_[0, np.flatnonzero(p[order][1:] != p[order][:-1]) + 1]
    yes = np.add.reduceat(w[order] * y[order], begin)
    no = np.add.reduceat(w[order] * (1 - y[order]), begin)
    return yes, no


def coverage_from_masses(yes, no):
    mass = np.cumsum(yes + no)
    coverage = np.r_[0.0, mass / mass[-1]]
    risk = np.r_[0.0, np.cumsum(no) / mass]
    return coverage, risk


def risk_coverage(y, p, w):
    """Threshold-level coverage and risk with every tied score admitted together."""
    return coverage_from_masses(*ranked_masses(*check_metrics(y, p, w)))


def weighted_metrics(y, p, w):
    """Compute per-seed metrics on aligned rows using their 1/K weights."""
    y, p, w = check_metrics(y, p, w)
    bins = calibration_bins(y, p, w)
    ece = sum(b["weight"] * abs(b["mean_probability"] - b["fraction_correct"]) for b in bins if b["weight"])
    yes, no = ranked_masses(y, p, w)
    tp, fp = np.cumsum(yes), np.cumsum(no)
    roc = ap = None
    if tp[-1] > 0 and fp[-1] > 0:
        tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
        roc = float(np.dot(np.diff(fpr), (tpr[:-1] + tpr[1:]) / 2))
        ap = float(np.dot(yes / tp[-1], tp / (tp + fp)))
    coverage, risk = coverage_from_masses(yes, no)
    return {
        "brier": float(np.average((p - y)**2, weights=w)),
        "nll": weighted_nll(y, p, w),
        "ece": float(ece / w.sum()),
        "auroc": roc,
        "auprc": ap,
        "aurc": float(np.dot(np.diff(coverage), risk[1:])),
    }


@dataclass(frozen=True)
class LogisticFit:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, values):
        return expit(((values - self.mean) / self.scale) @ self.coef + self.intercept)


def fit_logistic(x, y, w, regularization):
    check_outcomes(y, w)
    if np.unique(y).size != 2:
        raise ValueError("A fitting fold needs both correct and incorrect CMERC outcomes")
    mean = np.average(x, axis=0, weights=w)
    variance = np.average((x - mean)**2, axis=0, weights=w)
    scale = np.sqrt(variance)
    scale[np.ptp(x, axis=0) == 0] = 1.0
    z = (x - mean) / scale
    weight_mass = w.sum()
    normalized_weights = w / weight_mass
    inverse_penalty_scale = 1 / (regularization * weight_mass)
    outcome_sign = 1 - 2 * y

    def objective(params):
        intercept, coef = params[0], params[1:]
        signed = outcome_sign * (intercept + z @ coef)
        jac = normalized_weights * outcome_sign * expit(signed)
        loss = np.dot(normalized_weights, np.logaddexp(0, signed)) + 0.5 * inverse_penalty_scale * (coef @ coef)
        grad = np.r_[jac.sum(), jac @ z + inverse_penalty_scale * coef]
        return loss, grad

    result = minimize(objective, np.zeros(1 + z.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 2000, "gtol": 1e-8, "ftol": 1e-12, "maxls": 50})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"L2 Logistic optimization failed: {result.message}")
    return LogisticFit(mean, scale, result.x[1:], float(result.x[0]))


def rows_as_arrays(rows):
    if not rows:
        raise ValueError("Nested CV requires nonempty fit and evaluation cohorts")
    x = np.asarray([[row[name] for name in FEATURES] for row in rows], dtype=np.float64)
    y = np.asarray([row["correct"] for row in rows], dtype=np.float64)
    w = np.asarray([row["weight"] for row in rows], dtype=np.float64)
    groups = np.asarray([row["dialogue_id"] for row in rows])
    check_metrics(y, x[:, 0], w)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite behavior indicator")
    return x, y, w, groups


def select_c(folds, x, y, w):
    scores = {}
    for candidate in CANDIDATE_C:
        predictions = np.empty(len(x), dtype=np.float64)
        for fold in range(INNER_FOLDS):
            held = folds == fold
            if not held.any():
                raise ValueError(f"Empty inner holdout fold {fold} in the requested scope")
            fit = fit_logistic(x[~held], y[~held], w[~held], candidate)
            predictions[held] = fit.predict(x[held])
        scores[candidate] = weighted_nll(y, predictions, w)
    best = min(CANDIDATE_C, key=lambda candidate: (scores[candidate], candidate))
    return best, {str(candidate): scores[candidate] for candidate in CANDIDATE_C}


def nested_oof(rows, evaluation_rows, plan):
    """Fit a single seed and scope, predicting only the matching held Dialogues."""
    x, y, w, groups = rows_as_arrays(rows)
    ev_x, _, _, ev_groups = rows_as_arrays(evaluation_rows)
    seeds = {row["seed"] for row in rows}
    if len(seeds) != 1 or seeds != {row["seed"] for row in evaluation_rows}:
        raise ValueError("Nested CV requires the same single CMERC seed for training and evaluation")
    if not set(groups).union(ev_groups) <= plan.outer.keys():
        raise ValueError("Dialogue group missing from the precomputed folds")
    fit_folds = np.asarray([plan.outer[g] for g in groups])
    ev_folds = np.asarray([plan.outer[g] for g in ev_groups])
    predictions = {"raw": ev_x[:, 0].copy(), **{name: np.full(len(ev_x), np.nan) for name in METHODS}}
    parameters = []
    for fold in range(OUTER_FOLDS):
        train = fit_folds != fold
        held = ev_folds == fold
        train_groups, held_groups = set(groups[train]), set(ev_groups[held])
        membership = plan.inner[fold]
        if not held.any() or not train.any() or train_groups & held_groups:
            raise ValueError(f"Empty or overlapping cohort in outer fold {fold}")
        if not train_groups <= membership.keys() or held_groups & membership.keys():
            raise ValueError(f"Inner folds cross the outer holdout in fold {fold}")
        inner_folds = np.asarray([membership[g] for g in groups[train]])
        if set(inner_folds) != set(range(INNER_FOLDS)):
            raise ValueError(f"Not all inner folds are represented in outer fit fold {fold}")
        for method, columns in METHODS.items():
            fit_values = x[train][:, columns]
            best, scores = select_c(inner_folds, fit_values, y[train], w[train])
            fit = fit_logistic(fit_values, y[train], w[train], best)
            predictions[method][held] = fit.predict(ev_x[held][:, columns])
            parameters.append({
                "method": method, "outer_fold": fold, "features": [FEATURES[i] for i in columns],
                "mean": fit.mean.tolist(), "scale": fit.scale.tolist(), "coef": fit.coef.tolist(),
                "intercept": fit.intercept, "C": best, "inner_nll_by_c": scores,
                "training_groups": group_summary(train_groups), "holdout_groups": group_summary(held_groups),
                "training_rows": int(np.count_nonzero(train)), "holdout_rows": int(np.count_nonzero(held)),
            })
    if not all(np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("Grouped OOF predictions do not cover every evaluation row")
    return predictions, parameters
