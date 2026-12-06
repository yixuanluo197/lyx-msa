"""Train-only estimators for Clean prediction reliability."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax


CALIDIST_EPS = 1e-10
LOGIT_EPS = 1e-15
ALPHAS = np.repeat(np.linspace(-5.0, 5.0, 100), 100)
BETAS = np.tile(np.linspace(0.1, 5.0, 100), 100)
GRID_OFFSETS = ALPHAS * BETAS


def _confidence(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Clean confidence must be a nonempty vector of probabilities")
    return values


def _labels(values, size):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isin(values, (0, 1)).all():
        raise ValueError("Expected aligned binary Clean correctness labels")
    return values


def _raw_lambda(mu, delta, absolute):
    mu, delta = (np.asarray(values, dtype=float) for values in (mu, delta))
    if (mu.ndim != 1 or mu.shape != delta.shape or not np.all((0 <= mu) & (mu <= 1))
            or not np.all((-1 <= delta) & (delta <= 1))):
        raise ValueError("Invalid aligned CaliDist instability vectors")
    denominator = (np.abs(delta) if absolute else delta) + CALIDIST_EPS
    if np.any(denominator == 0):
        raise ValueError("CaliDist is undefined when signed delta + epsilon is exactly zero")
    result = (1 - mu) / denominator
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite CaliDist reliability score")
    return result


def _normalized(raw, lo, hi):
    if hi == lo:
        # A constant training signal has no empirically defined normalization range.
        return np.zeros_like(raw)
    return ((raw - lo) / (hi - lo)) * 10.0


@dataclass(frozen=True)
class CaliDistFit:
    alpha: float
    beta: float
    lambda_min: float
    lambda_max: float
    train_brier: float
    absolute: bool
    clip: bool

    def _lambda(self, mu, delta):
        return _normalized(_raw_lambda(mu, delta, self.absolute), self.lambda_min, self.lambda_max)

    def predict(self, c0, mu, delta):
        c0 = _confidence(c0)
        reliability = self._lambda(mu, delta)
        if reliability.shape != c0.shape:
            raise ValueError("Confidence and CaliDist instability rows differ")
        if self.clip:
            reliability = np.clip(reliability, 0.0, 10.0)
        return c0 * expit(self.beta * (reliability - self.alpha))

    def diagnostics(self, mu, delta):
        reliability = self._lambda(mu, delta)
        delta = np.asarray(delta, dtype=float)
        return {
            "negative_delta_count": int(np.count_nonzero(delta < 0)),
            "zero_or_near_zero_delta_count": int(np.count_nonzero(np.abs(delta) <= CALIDIST_EPS)),
            "lambda_below_zero_before_clip": int(np.count_nonzero(reliability < 0)),
            "lambda_above_ten_before_clip": int(np.count_nonzero(reliability > 10)),
        }

    def receipt(self):
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "lambda_min": self.lambda_min,
            "lambda_max": self.lambda_max,
            "constant_training_range": self.lambda_min == self.lambda_max,
            "train_brier": self.train_brier,
            "epsilon": CALIDIST_EPS,
            "absolute_delta": self.absolute,
            "clip_inference": self.clip,
            "grid_size": len(ALPHAS),
        }


def _grid_group_losses(c0, y, reliability, starts):
    losses = np.empty((len(starts), len(ALPHAS)))
    for first in range(0, len(ALPHAS), 256):
        window = slice(first, first + 256)
        residual = reliability[:, None] * BETAS[window] - GRID_OFFSETS[window]
        expit(residual, out=residual)
        residual *= c0[:, None]
        residual -= y[:, None]
        np.square(residual, out=residual)
        losses[:, window] = np.add.reduceat(residual, starts, axis=0)
    return losses


def _fit_grid(loss, n_train, lo, hi, absolute, clip):
    brier = loss / n_train
    # Floating-point summation order changes between grouped and standalone fits.
    best = np.flatnonzero(brier <= brier.min() + 8 * np.finfo(float).eps)[0]
    return CaliDistFit(float(ALPHAS[best]), float(BETAS[best]), float(lo), float(hi),
                       float(brier[best]), absolute, clip)


def fit_calidist(c0, y, mu, delta, absolute, *, clip=True):
    """Fit paper Appendix I.1's grid on training rows only."""
    c0 = _confidence(c0)
    y = _labels(y, len(c0))
    raw = _raw_lambda(mu, delta, absolute)
    if raw.shape != c0.shape:
        raise ValueError("Confidence and CaliDist instability rows differ")
    lo, hi = raw.min(), raw.max()
    loss = _grid_group_losses(c0, y, _normalized(raw, lo, hi), [0])[0]
    return _fit_grid(loss, len(c0), lo, hi, absolute, clip)


def fit_calidist_lodo(c0, y, mu, delta, groups, absolute, *, clip=True):
    """Reuse exact grid evaluations across holdouts that share training bounds."""
    c0 = _confidence(c0)
    y = _labels(y, len(c0))
    raw = _raw_lambda(mu, delta, absolute)
    groups = np.asarray(groups)
    if groups.shape != c0.shape or raw.shape != c0.shape:
        raise ValueError("CaliDist confidences, instability and Dialogue groups must be aligned")

    order = np.argsort(groups, kind="stable")
    names, starts, counts = np.unique(groups[order], return_index=True, return_counts=True)
    names = names.tolist()
    if len(names) < 2:
        raise ValueError("Leave-one-Dialogue-out fitting requires at least two groups")
    raw = raw[order]
    minimum = np.minimum.reduceat(raw, starts)
    maximum = np.maximum.reduceat(raw, starts)
    by_bounds = {}
    group_index = np.arange(len(names))
    for held in group_index:
        train = group_index != held
        bounds = (minimum[train].min(), maximum[train].max())
        by_bounds.setdefault(bounds, []).append(held)

    fits = {}
    for (lo, hi), held_groups in by_bounds.items():
        values = _normalized(raw, lo, hi)
        if clip:
            values = np.clip(values, 0.0, 10.0)
        group_losses = _grid_group_losses(c0[order], y[order], values, starts)
        zero = np.zeros((1, group_losses.shape[1]))
        before = np.vstack((zero, np.cumsum(group_losses, axis=0)))
        after = np.vstack((np.cumsum(group_losses[::-1], axis=0)[::-1], zero))
        for held in held_groups:
            # The two sums exclude the held Dialogue without subtracting its loss.
            train_loss = before[held] + after[held + 1]
            fits[names[held]] = _fit_grid(train_loss, len(c0) - counts[held], lo, hi, absolute, clip)
    return fits


def _logit(c0):
    return logit(np.clip(_confidence(c0), LOGIT_EPS, 1 - LOGIT_EPS))


def _features(values, n):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 3 or values.shape[0] != n or 0 in values.shape
            or not np.isfinite(values).all()):
        raise ValueError("Behavior calibration requires complete aligned modality features")
    return values


@dataclass(frozen=True)
class BehaviorFit:
    kind: str
    intercept: float
    indicator_coefficients: np.ndarray
    modality_weights: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    penalty: float
    shrink: float
    train_nll: float
    optimizer_iterations: int

    def predict(self, c0, features=None):
        scores = _logit(c0) + self.intercept
        if self.kind != "bias":
            x = _features(features, len(scores))
            if x.shape[1:] != self.feature_mean.shape:
                raise ValueError("Evaluation features do not match the training modality schema")
            x = (x - self.feature_mean) / self.feature_scale
            contribution = np.sum(x * self.indicator_coefficients, axis=2) @ self.modality_weights
            scores += contribution
        return expit(scores)

    def receipt(self):
        return {
            "kind": self.kind,
            "intercept": self.intercept,
            "indicator_coefficients": self.indicator_coefficients.tolist(),
            "modality_weights": self.modality_weights.tolist(),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "penalty": self.penalty,
            "shrink": self.shrink,
            "train_nll": self.train_nll,
            "optimizer_iterations": self.optimizer_iterations,
        }


def fit_behavior(c0, y, features, kind, penalty, shrink):
    """Fit a signed logit residual with modality weights on the unit simplex."""
    if kind not in ("bias", "equal", "shared", "independent"):
        raise ValueError(f"Unknown behavior estimator {kind}")
    if not np.isfinite(penalty) or not np.isfinite(shrink) or penalty < 0 or shrink < 0:
        raise ValueError("Regularization strengths must be finite and nonnegative")
    offset = _logit(c0)
    y = _labels(y, len(offset))
    if np.unique(y).size != 2:
        raise ValueError("Behavior calibration training requires both Clean correctness classes")

    x = np.empty((len(y), 0, 0)) if kind == "bias" else _features(features, len(y))
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales[np.ptp(x, axis=0) == 0] = 1.0
    z = (x - means) / scales
    modes, features_count = z.shape[1:]
    coeff_shape = (modes, features_count) if kind == "independent" else (features_count,)
    n_coeff = int(np.prod(coeff_shape))
    learns_weights = kind in ("shared", "independent") and modes > 1
    n_weights = modes - 1 if learns_weights else 0
    uniform = np.full(modes, 1 / modes) if modes else np.empty(0)

    def unpack(params):
        coeff = params[1:1 + n_coeff].reshape(coeff_shape)
        weights = softmax(np.r_[params[1 + n_coeff:], 0.0]) if learns_weights else uniform
        return coeff, weights

    def objective(params, regularized=True):
        coeff, weights = unpack(params)
        modality_scores = np.sum(z * coeff, axis=2)
        logits = offset + params[0] + modality_scores @ weights
        nll = np.mean(np.logaddexp(0, (1 - 2 * y) * logits))
        if not regularized:
            return float(nll)
        residual = (expit(logits) - y) / len(y)
        dz = np.einsum("n,nmp->mp", residual, z) * weights[:, None]
        coeff_gradient = dz if kind == "independent" else dz.sum(axis=0)
        coeff_gradient += penalty * coeff
        weight_difference = weights - uniform
        weight_gradient = np.empty(0)
        if learns_weights:
            dw = residual @ modality_scores + shrink * weight_difference
            weight_gradient = (weights * (dw - dw @ weights))[:-1]
        loss = nll + 0.5 * penalty * np.sum(coeff ** 2) + 0.5 * shrink * np.sum(weight_difference ** 2)
        return loss, np.r_[residual.sum(), coeff_gradient.ravel(), weight_gradient]

    result = minimize(objective, np.zeros(1 + n_coeff + n_weights), method="L-BFGS-B", jac=True,
                      options={"maxiter": 500, "gtol": 1e-8, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Behavior optimization failed: {result.message}")
    coeff, weights = unpack(result.x)
    return BehaviorFit(kind, float(result.x[0]), coeff, weights, means, scales, float(penalty),
                       float(shrink), objective(result.x, regularized=False), int(result.nit))
