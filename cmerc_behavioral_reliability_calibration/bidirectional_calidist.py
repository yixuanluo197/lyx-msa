"""Map CaliDist reliability to a signed residual on Clean confidence logits."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cmerc_behavior_indicator_screening.cv import digest_groups, split_groups

from .models import CALIDIST_EPS, _labels, _logit, _normalized, _raw_lambda
from .six_weight import INNER_FOLDS, _bias_solution


@dataclass(frozen=True)
class BidirectionalFit:
    bias: float
    slope: float
    lambda_min: float
    lambda_max: float
    lambda_mean: float
    lambda_scale: float
    l2_penalty: float
    training_brier: float

    def predict(self, c0, raw):
        lambda_scaled = np.clip(_normalized(raw, self.lambda_min, self.lambda_max), 0., 10.)
        z_lambda = (lambda_scaled - self.lambda_mean) / self.lambda_scale
        return expit(_logit(c0) + self.bias + self.slope * z_lambda)

    def receipt(self, held_raw):
        # For constant training lambda, the transform always outputs zero. The
        # original bounds still describe how many held scores were out of range.
        return {
            "bias": self.bias,
            "slope": self.slope,
            "lambda_min": self.lambda_min,
            "lambda_max": self.lambda_max,
            "lambda_mean": self.lambda_mean,
            "lambda_scale": self.lambda_scale,
            "constant_training_range": self.lambda_min == self.lambda_max,
            "l2_penalty": self.l2_penalty,
            "training_brier": self.training_brier,
            "lambda_below_zero_before_clip": int(np.count_nonzero(held_raw < self.lambda_min)),
            "lambda_above_ten_before_clip": int(np.count_nonzero(held_raw > self.lambda_max)),
        }


def _fit(offset, y, raw, penalty, baseline):
    if np.unique(y).size != 2:
        raise ValueError("Fit requires both Clean correctness classes")
    lower, upper = float(raw.min()), float(raw.max())
    scaled = _normalized(raw, lower, upper)
    center = float(scaled.mean())
    scale = float(scaled.std()) if upper > lower else 1.
    z_lambda = (scaled - center) / scale

    def objective(params):
        bias, slope = params
        p = expit(offset + bias + slope * z_lambda)
        residual = p - y
        gradient = 2. * residual * p * (1. - p) / len(y)
        loss = np.mean(residual ** 2) + .5 * penalty * slope ** 2
        return loss, np.array([gradient.sum(), z_lambda @ gradient + penalty * slope])

    bias, slope = baseline, 0.
    if lower != upper:
        # The Brier objective in logit space is non-convex. Reuse both starts
        # from six_weight.fit and retain the best converged solution.
        candidates = [
            minimize(objective, [start, 0.], jac=True, method="L-BFGS-B",
                     options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 400})
            for start in sorted({0., baseline})
        ]
        valid = [result for result in candidates if result.success and np.isfinite(result.fun)
                 and np.isfinite(result.x).all()]
        if not valid:
            raise ValueError("Bidirectional CaliDist Brier optimization failed to converge")
        bias, slope = min(valid, key=lambda result: result.fun).x
    fitted = expit(offset + bias + slope * z_lambda)
    return BidirectionalFit(float(bias), float(slope), lower, upper, center, scale, penalty,
                            float(np.mean((fitted - y) ** 2)))


def _select_penalty(c0, y, raw, groups, penalties):
    group_map = split_groups(Counter(groups.tolist()), INNER_FOLDS)
    membership = np.array([group_map[dialogue] for dialogue in groups])
    held_masks = [membership == fold for fold in range(INNER_FOLDS)]
    offset = _logit(c0)
    predictions = {penalty: np.empty(y.size) for penalty in penalties}
    for held in held_masks:
        train = ~held
        baseline = _bias_solution(offset[train], y[train])
        for penalty, pred in predictions.items():
            model = _fit(offset[train], y[train], raw[train], penalty, baseline)
            pred[held] = model.predict(c0[held], raw[held])
    scores = {penalty: float(np.mean((pred - y) ** 2)) for penalty, pred in predictions.items()}
    hashes = [digest_groups(set(groups[held].tolist())) for held in held_masks]
    best = min(scores, key=lambda value: (scores[value], -value))
    return best, {str(key): value for key, value in scores.items()}, hashes


def nested_lodo(c0, y, mu, delta, groups, penalties, *, absolute):
    """Fit and score each outer held Dialogue using nested train-only preprocessing."""
    c0 = np.asarray(c0, dtype=float)
    offset = _logit(c0)
    y = _labels(y, len(offset))
    raw = _raw_lambda(mu, delta, absolute)
    groups = np.asarray(groups)
    if groups.shape != c0.shape or raw.shape != c0.shape:
        raise ValueError("CaliDist confidences, instability and Dialogue groups must be aligned")
    unique_groups = np.unique(groups).tolist()
    if len(unique_groups) <= INNER_FOLDS:
        raise ValueError("Nested Dialogue validation requires at least four groups")
    penalties = tuple(sorted(set(map(float, penalties))))
    if not penalties or any(not np.isfinite(value) or value <= 0 for value in penalties):
        raise ValueError("Bidirectional selection requires strictly positive finite L2 penalties")

    oof = np.full(len(y), np.nan)
    receipts = []
    for dialogue in unique_groups:
        held = groups == dialogue
        train = ~held
        penalty, scores, hashes = _select_penalty(c0[train], y[train], raw[train], groups[train], penalties)
        baseline = _bias_solution(offset[train], y[train])
        model = _fit(offset[train], y[train], raw[train], penalty, baseline)
        oof[held] = model.predict(c0[held], raw[held])
        receipts.append({
            "held_dialogue": dialogue,
            "held_dialogue_sha256": digest_groups([dialogue]),
            "training_dialogues_sha256": digest_groups(set(groups[train].tolist())),
            "inner_held_dialogues_sha256": hashes,
            **model.receipt(raw[held]),
            "absolute_delta": bool(absolute),
            "epsilon": CALIDIST_EPS,
            "clip_inference": True,
            "inner_brier": scores,
        })
    if not np.isfinite(oof).all():
        raise ValueError("Missing outer Dialogue predictions")
    return oof, receipts
