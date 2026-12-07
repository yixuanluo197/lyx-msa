"""Shared masked Brier calibration for explicitly unreviewed exploration.

Raw missing observations stay NaN. Zeros in the internal design matrix are only
the additive identity of masked terms, never observations used for moments.
"""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cmerc_availability_aware_indicator_screening.core import masked_standardize, routed_predict
from cmerc_behavior_indicator_screening.cv import digest_groups, split_groups
from cmerc_behavioral_reliability_calibration.models import LOGIT_EPS, _logit
from cmerc_behavioral_reliability_calibration.six_weight import _bias_solution


STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
INNER_FOLDS = 3


class NotEstimable(ValueError):
    """A declared fold or optimization cannot estimate this method."""


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    held: np.ndarray


@dataclass(frozen=True)
class DialogueFold:
    outer: Split
    inner: tuple
    held_digest: str
    train_digest: str
    inner_digests: tuple
    inner_train_digests: tuple


@dataclass(frozen=True)
class FoldPlan:
    confidence: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    offset: np.ndarray
    folds: tuple
    bias_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def receipt(self):
        return {"outer": "leave_one_dialogue_out", "inner_k": INNER_FOLDS,
                "n_rows": len(self.labels), "n_dialogues": len(self.folds),
                "folds": [{"fold": index, "held_rows": len(fold.outer.held),
                           "training_rows": len(fold.outer.train),
                           "held_dialogue_sha256": fold.held_digest,
                           "training_dialogues_sha256": fold.train_digest,
                           "inner_held_dialogues_sha256": list(fold.inner_digests),
                           "inner_training_dialogues_sha256": list(fold.inner_train_digests)}
                          for index, fold in enumerate(self.folds)]}


def _endpoints(c0, labels, groups=None):
    c0, labels = np.asarray(c0, dtype=float), np.asarray(labels, dtype=float)
    if (c0.ndim != 1 or not c0.size or labels.shape != c0.shape
            or not np.isfinite(c0).all() or np.any((c0 < 0) | (c0 > 1))
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Aligned original Clean confidence and binary correctness are required")
    if groups is None:
        return c0, labels
    groups = np.asarray(groups, dtype=str)
    if groups.shape != c0.shape or np.any(groups == ""):
        raise ValueError("Aligned nonempty Dialogue groups are required")
    return c0, labels, groups


def prepare_folds(c0, r0, groups):
    """Build feature- and availability-independent splits on full scoring rows."""
    c0, labels, groups = _endpoints(c0, r0, groups)
    unique = np.unique(groups)
    if len(unique) < INNER_FOLDS + 1:
        raise NotEstimable("Nested Dialogue validation requires at least four groups")
    folds = []
    for group in unique:
        outer_held = groups == group
        outer = Split(np.flatnonzero(~outer_held), np.flatnonzero(outer_held))
        mapping = split_groups(Counter(groups[outer.train].tolist()), INNER_FOLDS)
        memberships = np.array([mapping.get(g, -1) for g in groups])
        inner = tuple(Split(np.flatnonzero((memberships >= 0) & (memberships != i)),
                            np.flatnonzero(memberships == i)) for i in range(INNER_FOLDS))
        folds.append(DialogueFold(
            outer, inner, digest_groups([str(group)]),
            digest_groups(set(groups[outer.train].tolist())),
            tuple(digest_groups(set(groups[s.held].tolist())) for s in inner),
            tuple(digest_groups(set(groups[s.train].tolist())) for s in inner)))
    return FoldPlan(c0.copy(), labels.copy(), groups.copy(), _logit(c0), tuple(folds))


def _matrix(x, observed, size, route):
    x, observed = np.asarray(x, dtype=float), np.asarray(observed)
    if (x.ndim != 2 or x.shape[0] != size or observed.shape != x.shape
            or observed.dtype != np.bool_ or not np.isfinite(x[observed]).all()
            or not np.isnan(x[~observed]).all()):
        raise ValueError("Expected aligned finite observations and NaN missing values with a boolean mask")
    if route is None:
        if not x.shape[1]:
            raise ValueError("Bias-only requires the explicit same-cohort availability route")
        route = observed.any(axis=1)
    route = np.asarray(route)
    if (route.shape != (size,) or route.dtype != np.bool_
            or np.any(observed.any(axis=1) & ~route)):
        raise ValueError("Availability route must contain every observed selected-feature row")
    return x, observed, route


def _standardize(train_x, train_mask, eval_x, eval_mask):
    z, active, parameters = masked_standardize(train_x, train_mask, eval_x, eval_mask)
    constant = []
    for column in range(train_x.shape[1]):
        values = train_x[train_mask[:, column], column]
        is_constant = bool(values.size and np.ptp(values) == 0.)
        constant.append(is_constant)
        if is_constant:
            parameters["mean"][column], parameters["scale"][column] = float(values[0]), 1.
            z[active[:, column], column] = 0.
    parameters["constant_features"] = constant
    return z, active, parameters


def _objective(params, offset, labels, design, penalty):
    probability = expit(offset + params[0] + design @ params[1:])
    residual = probability - labels
    derivative = 2. * residual * probability * (1. - probability) / len(labels)
    loss = np.mean(residual ** 2) + .5 * penalty * np.dot(params[1:], params[1:])
    return float(loss), np.r_[derivative.sum(), design.T @ derivative + penalty * params[1:]]


@dataclass(frozen=True)
class MaskedFit:
    coefficients: np.ndarray
    intercept: float
    l2_penalty: float
    standardization: dict
    training_rows: int
    training_routed_rows: int
    training_brier: float
    training_objective: float
    gradient_max_abs: float
    optimization_starts: int

    def predict(self, c0, x, observed, *, route=None):
        c0 = np.asarray(c0, dtype=float)
        if (c0.ndim != 1 or not np.isfinite(c0).all()
                or np.any((c0 < 0) | (c0 > 1))):
            raise ValueError("Expected original Clean confidence probabilities")
        x, observed, route = _matrix(x, observed, len(c0), route)
        if x.shape[1] != len(self.coefficients):
            raise ValueError("Prediction features differ from fitted columns")
        active_columns = np.asarray(self.standardization["active_features"], dtype=bool)
        active = observed & active_columns[None, :]
        z = np.full(x.shape, np.nan)
        for column in np.flatnonzero(active_columns):
            take = active[:, column]
            if self.standardization["constant_features"][column]:
                z[take, column] = 0.
            else:
                z[take, column] = ((x[take, column] - self.standardization["mean"][column])
                                   / self.standardization["scale"][column])
        # Historical logit clipping is applied only to routed rows; all fallback
        # values, including exact endpoints, are copied from the original C0.
        clipped = np.clip(c0, LOGIT_EPS, 1 - LOGIT_EPS)
        result = routed_predict(clipped, z, active, self.intercept, self.coefficients, route)
        result[~route] = c0[~route]
        return result

    def receipt(self):
        return {"status": STATUS, "coefficients": self.coefficients.tolist(),
                "intercept": self.intercept, "l2_penalty": self.l2_penalty,
                "feature_mean": self.standardization["mean"],
                "feature_scale": self.standardization["scale"],
                "observed_count": self.standardization["observed_count"],
                "active_features": self.standardization["active_features"],
                "constant_features": self.standardization["constant_features"],
                "training_rows": self.training_rows,
                "training_routed_rows": self.training_routed_rows,
                "training_brier": self.training_brier,
                "training_objective": self.training_objective,
                "gradient_max_abs": self.gradient_max_abs,
                "optimization_starts": self.optimization_starts,
                "logit_epsilon": LOGIT_EPS}


def _fit_penalties(c0, labels, x, observed, route, penalties, *, bias=None):
    take = np.flatnonzero(route)
    if not len(take) or np.unique(labels[take]).size != 2:
        raise NotEstimable("Routed training fold requires both Clean correctness classes")
    z, active, standardization = _standardize(x, observed, x, observed)
    # This is the explicit masked sum's neutral contribution, not raw imputation.
    design = np.zeros(z.shape)
    design[active] = z[active]
    design, offset, target = design[take], _logit(c0[take]), labels[take]
    bias = _bias_solution(offset, target) if bias is None else bias
    starts = sorted({0., float(bias)})
    for penalty in penalties:
        if not np.any(design):
            parameters = np.r_[bias, np.zeros(x.shape[1])]
            start_count = 0
        else:
            candidates = [minimize(_objective, np.r_[start, np.zeros(x.shape[1])],
                                   args=(offset, target, design, penalty), jac=True, method="L-BFGS-B",
                                   options={"gtol": 1e-9, "ftol": 1e-13,
                                            "maxiter": 400, "maxls": 50}) for start in starts]
            valid = [result for result in candidates if result.success
                     and np.isfinite(result.fun) and np.isfinite(result.x).all()]
            if not valid:
                raise NotEstimable("Masked Brier optimizer failed from both deterministic starts")
            parameters = min(valid, key=lambda result: result.fun).x
            start_count = len(starts)
        objective, gradient = _objective(parameters, offset, target, design, penalty)
        brier = float(np.mean((expit(offset + parameters[0] + design @ parameters[1:]) - target) ** 2))
        yield MaskedFit(parameters[1:].copy(), float(parameters[0]), float(penalty),
                        standardization, len(labels), len(take), brier, objective,
                        float(np.max(np.abs(gradient))), start_count)


def fit(c0, r0, x, observed, penalty, *, route=None):
    """Fit one shared parameter vector over routed Clean-correctness observations."""
    c0, labels = _endpoints(c0, r0)
    x, observed, route = _matrix(x, observed, len(c0), route)
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty < 0 or (not x.shape[1] and penalty != 0):
        raise ValueError("L2 must be finite/nonnegative; Bias-only requires zero L2")
    return next(_fit_penalties(c0, labels, x, observed, route, (penalty,)))


def nested_oof(c0, r0, x, observed, groups, penalties, *, plan=None, route=None):
    """Nested LODO scores with common folds and same-route Brier selection."""
    c0, labels, groups = _endpoints(c0, r0, groups)
    x, observed, route = _matrix(x, observed, len(c0), route)
    penalties = tuple(dict.fromkeys(map(float, penalties)))
    if (not penalties or any(not np.isfinite(p) or p < 0 for p in penalties)
            or (not x.shape[1] and penalties != (0.,))
            or (x.shape[1] and any(p <= 0 for p in penalties))):
        raise ValueError("Expected positive finite feature L2 candidates or Bias-only (0,)")
    if plan is None:
        plan = prepare_folds(c0, labels, groups)
    elif not (np.array_equal(plan.confidence, c0) and np.array_equal(plan.labels, labels)
              and np.array_equal(plan.groups, groups)):
        raise ValueError("Shared fold plan differs from original Clean endpoints or Dialogue roster")
    # Audit all prescribed splits before doing any fitting; do not drop a fold.
    for fold in plan.folds:
        for split in (fold.outer, *fold.inner):
            train = split.train[route[split.train]]
            if not len(train) or np.unique(labels[train]).size != 2:
                raise NotEstimable("A routed training fold lacks both Clean correctness classes")
        if any(not route[split.held].any() for split in fold.inner):
            raise NotEstimable("An inner held Dialogue fold has no routed validation observation")
    route_digest = sha256(np.packbits(route).tobytes() + str(len(route)).encode()).hexdigest()

    def fitted(split, candidates):
        cache_key = (route_digest, split.train.tobytes())
        if cache_key not in plan.bias_cache:
            chosen = split.train[route[split.train]]
            plan.bias_cache[cache_key] = _bias_solution(plan.offset[chosen], labels[chosen])
        return _fit_penalties(c0[split.train], labels[split.train], x[split.train],
                              observed[split.train], route[split.train], candidates,
                              bias=plan.bias_cache[cache_key])

    oof, receipts = np.full(len(c0), np.nan), []
    for index, fold in enumerate(plan.folds):
        guesses = np.full((len(penalties), len(c0)), np.nan)
        inner_routed_counts = []
        for split in fold.inner:
            inner_routed_counts.append(int(route[split.held].sum()))
            for candidate_index, model in enumerate(fitted(split, penalties)):
                guesses[candidate_index, split.held] = model.predict(
                    c0[split.held], x[split.held], observed[split.held], route=route[split.held])
        selection = fold.outer.train[route[fold.outer.train]]
        if not np.isfinite(guesses[:, fold.outer.train]).all():
            raise NotEstimable("Missing prescribed inner Dialogue predictions")
        scores = {penalty: float(np.mean((guesses[j, selection] - labels[selection]) ** 2))
                  for j, penalty in enumerate(penalties)}
        best = min(scores, key=lambda penalty: (scores[penalty], -penalty))
        model = next(fitted(fold.outer, (best,)))
        held = fold.outer.held
        oof[held] = model.predict(c0[held], x[held], observed[held], route=route[held])
        receipts.append({"fold": index, "held_dialogue_sha256": fold.held_digest,
                         "training_dialogues_sha256": fold.train_digest,
                         "inner_held_dialogues_sha256": list(fold.inner_digests),
                         "inner_training_dialogues_sha256": list(fold.inner_train_digests),
                         "held_rows": len(held), "held_routed_rows": int(route[held].sum()),
                         "inner_held_routed_rows": inner_routed_counts,
                         "inner_brier": {str(k): v for k, v in scores.items()},
                         "route_sha256": route_digest, **model.receipt()})
    if not np.isfinite(oof).all() or not np.array_equal(oof[~route], c0[~route]):
        raise NotEstimable("Incomplete outer scores or altered fallback C0")
    return oof, receipts
