"""Reuse the existing cached Dialogue-fold Brier fitter for feature subsets.

Adapted from the pre-existing modality_ablation_fit.py in the reliability
worktree. The objective, starts, optimizer and grouped selection are unchanged.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cmerc_behavior_indicator_screening.cv import digest_groups, split_groups

from cmerc_behavioral_reliability_calibration.models import _labels, _logit
from cmerc_behavioral_reliability_calibration.six_weight import INNER_FOLDS, SixWeightFit, _bias_solution


class NotEstimable(ValueError):
    """The frozen split lacks both required training correctness classes."""


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    held: np.ndarray
    bias: float


@dataclass(frozen=True)
class DialogueFold:
    dialogue: str
    outer: Split
    inner: tuple[Split, ...]
    held_digest: str
    train_digest: str
    inner_digests: tuple[str, ...]


@dataclass(frozen=True)
class BrierFoldPlan:
    offset: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    folds: tuple[DialogueFold, ...]


def prepare_folds(c0, y, groups):
    """Cache feature-independent Dialogue splits and their training-only bias fits."""
    offset = _logit(c0)
    y = _labels(y, len(offset))
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.shape != offset.shape:
        raise ValueError("Dialogue groups must be aligned to Clean confidence")
    unique = np.unique(groups).tolist()
    if len(unique) <= INNER_FOLDS:
        raise ValueError("Nested Dialogue validation requires at least four groups")

    def split(train, held):
        train, held = np.flatnonzero(train), np.flatnonzero(held)
        if not len(held) or np.unique(y[train]).size != 2:
            raise NotEstimable("A Brier fold needs held rows and both Clean correctness classes in training")
        return Split(train, held, _bias_solution(offset[train], y[train]))

    folds = []
    for dialogue in unique:
        held = groups == dialogue
        outer = split(~held, held)
        mapping = split_groups(Counter(groups[outer.train].tolist()), INNER_FOLDS)
        membership = np.array([mapping.get(group, -1) for group in groups])
        inner = tuple(split((membership >= 0) & (membership != j), membership == j) for j in range(INNER_FOLDS))
        folds.append(DialogueFold(dialogue, outer, inner, digest_groups([dialogue]),
                                  digest_groups(set(groups[outer.train].tolist())),
                                  tuple(digest_groups(set(groups[item.held].tolist())) for item in inner)))
    return BrierFoldPlan(offset.copy(), y.copy(), groups.copy(), tuple(folds))


def _fit_penalties(offset, y, x, bias, penalties):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    constant = np.ptp(x, axis=0) == 0.
    scale[constant] = 1.
    # Set constant standardized columns to exactly zero even when their means round.
    z = (x - mean) / scale
    z[:, constant] = 0.
    starts = [np.r_[start, np.zeros(x.shape[1])] for start in sorted({0., bias})]

    def objective(params, penalty):
        p = expit(offset + params[0] + z @ params[1:])
        residual = p - y
        gradient = 2. * residual * p * (1. - p) / len(y)
        loss = np.mean(residual ** 2) + .5 * penalty * np.dot(params[1:], params[1:])
        return loss, np.r_[gradient.sum(), z.T @ gradient + penalty * params[1:]]

    for penalty in penalties:
        if np.all(constant):
            params = np.r_[bias, np.zeros(x.shape[1])]
        else:
            candidates = [
                minimize(objective, start, args=(penalty,), jac=True, method="L-BFGS-B",
                         options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 400})
                for start in starts
            ]
            valid = [fit for fit in candidates if fit.success and np.isfinite(fit.fun) and np.isfinite(fit.x).all()]
            if not valid:
                raise ValueError("Modality ablation Brier optimization failed to converge")
            params = min(valid, key=lambda fit: fit.fun).x
        p = expit(offset + params[0] + z @ params[1:])
        yield SixWeightFit(mean, scale, params[1:], float(params[0]), penalty, float(np.mean((p - y) ** 2)))


def nested_lodo(c0, y, x, groups, penalties, *, plan=None):
    """Generate held-out scores with direct behavior columns and shared splits."""
    c0, x = np.asarray(c0, dtype=float), np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(c0) or not 1 <= x.shape[1] <= 6 or not np.isfinite(x).all():
        raise ValueError("Expected one to six aligned finite behavior columns")
    penalties = tuple(sorted(set(map(float, penalties))))
    if not penalties or any(not np.isfinite(p) or p <= 0. for p in penalties):
        raise ValueError("Nested selection requires positive finite L2 penalties")
    if plan is None:
        plan = prepare_folds(c0, y, groups)
    elif not (np.array_equal(plan.offset, _logit(c0)) and np.array_equal(plan.labels, y)
              and np.array_equal(plan.groups, groups)):
        raise ValueError("Fold plan does not match Clean confidence, labels and Dialogue groups")

    offset, y = plan.offset, plan.labels
    oof = np.full(len(y), np.nan)
    receipts = []
    for fold in plan.folds:
        outer = fold.outer
        guesses = np.full((len(penalties), len(y)), np.nan)
        for inner in fold.inner:
            fits = _fit_penalties(offset[inner.train], y[inner.train], x[inner.train], inner.bias, penalties)
            for index, fit in enumerate(fits):
                guesses[index, inner.held] = fit.predict(c0[inner.held], x[inner.held])
        scored = guesses[:, outer.train]
        if not np.isfinite(scored).all():
            raise ValueError("Missing inner Dialogue predictions")
        scores = {penalty: float(np.mean((pred - y[outer.train]) ** 2))
                  for penalty, pred in zip(penalties, scored, strict=True)}
        best = min(scores, key=lambda p: (scores[p], -p))
        fit = next(_fit_penalties(offset[outer.train], y[outer.train], x[outer.train], outer.bias, (best,)))
        oof[outer.held] = fit.predict(c0[outer.held], x[outer.held])
        receipts.append({
            "held_dialogue": fold.dialogue,
            "held_dialogue_sha256": fold.held_digest,
            "training_dialogues_sha256": fold.train_digest,
            "inner_held_dialogues_sha256": list(fold.inner_digests),
            **fit.receipt(),
            "inner_brier": {str(p): v for p, v in scores.items()},
        })
    if not np.isfinite(oof).all():
        raise ValueError("Missing outer Dialogue predictions")
    return oof, receipts
