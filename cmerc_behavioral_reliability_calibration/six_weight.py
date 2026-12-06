"""Fit a Clean confidence logit residual with six direct JS/D coefficients."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

from cmerc_behavior_indicator_screening.cv import digest_groups, split_groups

from .models import _labels, _logit


FEATURES = ("js_text", "d_text", "js_audio", "d_audio", "js_visual", "d_visual")
INNER_FOLDS = 3


def _matrix(x, size, columns=None):
    x = np.asarray(x, dtype=float)
    allowed = (0, len(FEATURES)) if columns is None else (columns,)
    if x.ndim != 2 or x.shape[0] != size or x.shape[1] not in allowed or not np.isfinite(x).all():
        raise ValueError("Expected complete aligned six-feature JS/D rows or an empty bias-only matrix")
    return x


def _bias_solution(offset, y):
    """Use a fixed search for stationary points of the unpenalized scalar bias."""
    # Beyond these endpoints the calibrated probabilities are almost all 0 or 1.
    low, high = -24. - offset.max(), 24. - offset.min()
    grid = np.linspace(low, high, 257)

    def derivative(b):
        p = expit(offset + b)
        return 2. * np.mean((p - y) * p * (1. - p))

    derivatives = [derivative(b) for b in grid]
    starts = [low, high, 0.]
    for a, b, ga, gb in zip(grid[:-1], grid[1:], derivatives[:-1], derivatives[1:], strict=True):
        if ga < 0 < gb:
            starts.append(brentq(derivative, a, b, xtol=1e-13))
        elif ga == 0:
            starts.append(float(a))
    return float(min(starts, key=lambda b: np.mean((expit(offset + b) - y) ** 2)))


@dataclass(frozen=True)
class SixWeightFit:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    l2_penalty: float
    training_brier: float

    def predict(self, c0, x):
        offset = _logit(c0)
        matrix = _matrix(x, len(offset), columns=len(self.coefficients))
        return expit(offset + self.intercept + ((matrix - self.feature_mean) / self.feature_scale) @ self.coefficients)

    def receipt(self):
        return {
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept,
            "l2_penalty": self.l2_penalty,
            "training_brier": self.training_brier,
        }


def fit(c0, y, x, penalty):
    """Minimize mean Brier plus penalty/2 times the squared feature coefficients."""
    offset = _logit(c0)
    y = _labels(y, len(offset))
    x = _matrix(x, len(offset))
    if np.unique(y).size != 2:
        raise ValueError("Fit requires both Clean correctness classes")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("L2 penalty must be finite and nonnegative")
    if x.shape[1] == 0 and penalty != 0:
        raise ValueError("Bias-only has no regularized feature coefficients")

    feature_mean = x.mean(axis=0)
    feature_scale = x.std(axis=0)
    feature_scale[np.ptp(x, axis=0) == 0] = 1.
    z = (x - feature_mean) / feature_scale
    bias = _bias_solution(offset, y)
    if not x.shape[1]:
        return SixWeightFit(feature_mean, feature_scale, np.empty(0), bias, 0.,
                            float(np.mean((expit(offset + bias) - y) ** 2)))

    def objective(params):
        b, w = params[0], params[1:]
        p = expit(offset + b + z @ w)
        residual = p - y
        gradient = 2. * residual * p * (1. - p) / len(y)
        return np.mean(residual ** 2) + .5 * penalty * np.dot(w, w), np.r_[
            gradient.sum(), z.T @ gradient + penalty * w
        ]

    # The Brier objective on logistic logits need not be convex. Try the raw
    # logit intercept and the matched bias-only solution without using held data.
    starts = sorted({0., bias})
    candidates = []
    for b in starts:
        result = minimize(objective, np.r_[b, np.zeros(x.shape[1])], jac=True, method="L-BFGS-B",
                          options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 400})
        if result.success and np.isfinite(result.x).all() and np.isfinite(result.fun):
            candidates.append(result)
    if not candidates:
        raise ValueError("Six-weight Brier optimization failed to converge from either deterministic start")
    best = min(candidates, key=lambda result: result.fun)
    b, w = best.x[0], best.x[1:]
    brier = np.mean((expit(offset + b + z @ w) - y) ** 2)
    return SixWeightFit(feature_mean, feature_scale, w, float(b), float(penalty), float(brier))


def _select_penalty(c0, y, x, groups, penalties):
    group_map = split_groups(Counter(groups.tolist()), INNER_FOLDS)
    memberships = np.array([group_map[dialogue] for dialogue in groups])
    scores = {}
    for penalty in penalties:
        guesses = np.full(y.size, np.nan)
        for j in range(INNER_FOLDS):
            held = memberships == j
            current = fit(c0[~held], y[~held], x[~held], penalty)
            guesses[held] = current.predict(c0[held], x[held])
        if not np.isfinite(guesses).all():
            raise ValueError("Missing inner Dialogue predictions")
        scores[penalty] = float(np.mean((guesses - y) ** 2))
    hashes = [digest_groups(group for group, fold in group_map.items() if fold == j) for j in range(INNER_FOLDS)]
    return min(scores, key=lambda p: (scores[p], -p)), {str(k): v for k, v in scores.items()}, hashes


def nested_lodo(c0, y, x, groups, penalties):
    """Return one OOF probability per row and receipts for outer Dialogue fits."""
    c0 = np.asarray(c0, dtype=float)
    offset = _logit(c0)
    y = _labels(y, len(offset))
    x = _matrix(x, len(offset))
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.shape != c0.shape:
        raise ValueError("Dialogue groups must be aligned to Clean confidence")
    group_ids = np.unique(groups).tolist()
    if len(group_ids) < 2:
        raise ValueError("Leave-one-Dialogue-out evaluation requires at least two Dialogue groups")
    if x.shape[1]:
        penalties = tuple(sorted(set(map(float, penalties))))
        if not penalties or any(not np.isfinite(p) or p <= 0 for p in penalties):
            raise ValueError("Six-weight selection requires strictly positive finite L2 penalties")

    oof = np.full(y.size, np.nan)
    receipts = []
    for dialogue in group_ids:
        held = groups == dialogue
        training_groups = groups[~held]
        if x.shape[1]:
            penalty, scores, hashes = _select_penalty(c0[~held], y[~held], x[~held], training_groups, penalties)
        else:
            penalty, scores, hashes = 0., {}, []
        current = fit(c0[~held], y[~held], x[~held], penalty)
        oof[held] = current.predict(c0[held], x[held])
        receipts.append({
            "held_dialogue": dialogue,
            "held_dialogue_sha256": digest_groups([dialogue]),
            "training_dialogues_sha256": digest_groups(set(training_groups.tolist())),
            "inner_held_dialogues_sha256": hashes,
            **current.receipt(),
            "inner_brier": scores,
        })
    if not np.isfinite(oof).all():
        raise ValueError("Missing outer Dialogue predictions")
    return oof, receipts
