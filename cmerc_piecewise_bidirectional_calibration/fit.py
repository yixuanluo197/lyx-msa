"""Masked piecewise Clean-confidence calibration; no logit transform of C0.

At t=0 the prediction is continuous but its left/right derivatives generally
differ. Optimizer trials use both declared one-sided conventions and preserve
explicit identity/bias candidates; a nonsmooth Powell refinement is triggered
near a kink or when smooth-region optimization is unreliable.
"""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from cmerc_availability_aware_exploratory.fit import (
    NotEstimable, Split, DialogueFold, _endpoints, _matrix, _standardize,
)
from cmerc_behavior_indicator_screening.cv import digest_groups, split_groups


STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
INNER_FOLDS = 3
KINK_TOLERANCE = 1e-7


def transform(c0, t):
    """Apply the specified beta=1 formula, including exact identity at t=0."""
    c0, t = np.broadcast_arrays(np.asarray(c0, dtype=float), np.asarray(t, dtype=float))
    if (not np.isfinite(c0).all() or np.any((c0 < 0) | (c0 > 1))
            or np.isnan(t).any()):
        raise ValueError("C0 must be probabilities and piecewise scores cannot be NaN")
    s = expit(t)
    return np.where(t <= 0, 2. * s * c0,
                    c0 + (1. - c0) * (2. * s - 1.))


def _slope(c0, t, boundary):
    if boundary not in {"left", "right"}:
        raise ValueError("Declare the left or right derivative at the kink")
    s = expit(t)
    lower = t <= 0 if boundary == "left" else t < 0
    return 2. * np.where(lower, c0, 1. - c0) * s * (1. - s)


def _objective(params, c0, labels, design, penalty, boundary="left"):
    alpha, weights = params[0], params[1:]
    t = design @ weights - alpha
    probability = transform(c0, t)
    residual = probability - labels
    derivative = 2. * residual * _slope(c0, t, boundary) / len(labels)
    value = np.mean(residual ** 2) + .5 * penalty * np.dot(weights, weights)
    return float(value), np.r_[-derivative.sum(), design.T @ derivative + penalty * weights]


def _bias_alpha(c0, labels):
    """Exact branchwise least-squares bias optimum, including the identity kink.

    On the lower branch q=a*C0, a in [0,1]. On the upper branch
    q=C0+b*(1-C0), b in [0,1]. Sigmoid endpoint clipping only represents an
    infinite optimum with finite alpha; it never clips or transforms C0.
    """
    lower_denominator = float(np.dot(c0, c0))
    a = float(np.clip(np.dot(c0, labels) / lower_denominator, 0., 1.)) if lower_denominator else 1.
    complement = 1. - c0
    upper_denominator = float(np.dot(complement, complement))
    b = float(np.clip(np.dot(complement, labels - c0) / upper_denominator, 0., 1.)) if upper_denominator else 0.
    low = np.nextafter(0., 1.)
    high = np.nextafter(1., 0.)
    candidates = [0., -float(logit(np.clip(a / 2., low, high))),
                  -float(logit(np.clip((b + 1.) / 2., low, high)))]
    return min(candidates, key=lambda alpha: (float(np.mean((transform(c0, -alpha) - labels) ** 2)), abs(alpha)))


@dataclass(frozen=True)
class PiecewiseFoldPlan:
    confidence: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    folds: tuple
    bias_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def receipt(self):
        return {"outer": "leave_one_dialogue_out", "inner_k": INNER_FOLDS,
                "n_rows": len(self.labels), "n_dialogues": len(self.folds),
                "folds": [{"fold": i, "held_rows": len(f.outer.held),
                           "training_rows": len(f.outer.train),
                           "held_dialogue_sha256": f.held_digest,
                           "training_dialogues_sha256": f.train_digest,
                           "inner_held_dialogues_sha256": list(f.inner_digests),
                           "inner_training_dialogues_sha256": list(f.inner_train_digests)}
                          for i, f in enumerate(self.folds)]}


def prepare_folds(c0, r0, groups):
    c0, labels, groups = _endpoints(c0, r0, groups)
    unique = np.unique(groups)
    if len(unique) < INNER_FOLDS + 1:
        raise NotEstimable("Nested Dialogue validation requires at least four groups")
    folds = []
    for group in unique:
        held = groups == group
        outer = Split(np.flatnonzero(~held), np.flatnonzero(held))
        mapping = split_groups(Counter(groups[outer.train].tolist()), INNER_FOLDS)
        member = np.array([mapping.get(g, -1) for g in groups])
        inner = tuple(Split(np.flatnonzero((member >= 0) & (member != j)),
                            np.flatnonzero(member == j)) for j in range(INNER_FOLDS))
        folds.append(DialogueFold(outer, inner, digest_groups([str(group)]),
            digest_groups(set(groups[outer.train].tolist())),
            tuple(digest_groups(set(groups[s.held].tolist())) for s in inner),
            tuple(digest_groups(set(groups[s.train].tolist())) for s in inner)))
    return PiecewiseFoldPlan(c0.copy(), labels.copy(), groups.copy(), tuple(folds))


@dataclass(frozen=True)
class PiecewiseFit:
    coefficients: np.ndarray
    alpha: float
    l2_penalty: float
    standardization: dict
    training_rows: int
    training_routed_rows: int
    training_brier: float
    training_objective: float
    optimization: dict

    def predict(self, c0, x, observed, *, route=None):
        c0 = np.asarray(c0, dtype=float)
        if (c0.ndim != 1 or not np.isfinite(c0).all()
                or np.any((c0 < 0) | (c0 > 1))):
            raise ValueError("Expected original Clean probabilities")
        x, observed, route = _matrix(x, observed, len(c0), route)
        if x.shape[1] != len(self.coefficients):
            raise ValueError("Prediction columns differ from frozen features")
        learned = np.asarray(self.standardization["active_features"], dtype=bool)
        t = np.full(len(c0), -self.alpha)
        for j in np.flatnonzero(learned):
            use = observed[:, j]
            if not self.standardization["constant_features"][j]:
                t[use] += self.coefficients[j] * ((x[use, j] - self.standardization["mean"][j])
                                                   / self.standardization["scale"][j])
        result = c0.copy()
        result[route] = transform(c0[route], t[route])
        return result

    def receipt(self):
        return {"status": STATUS, "formula": "piecewise_bidirectional", "beta": 1,
                "alpha": self.alpha, "coefficients": self.coefficients.tolist(),
                "l2_penalty": self.l2_penalty,
                "feature_mean": self.standardization["mean"],
                "feature_scale": self.standardization["scale"],
                "observed_count": self.standardization["observed_count"],
                "active_features": self.standardization["active_features"],
                "constant_features": self.standardization["constant_features"],
                "training_rows": self.training_rows, "training_routed_rows": self.training_routed_rows,
                "training_brier": self.training_brier, "training_objective": self.training_objective,
                "optimization": self.optimization}

    @classmethod
    def from_receipt(cls, record):
        if record.get("beta") != 1 or record.get("formula") != "piecewise_bidirectional":
            raise ValueError("Frozen parameters do not describe the fixed beta=1 piecewise formula")
        standardization = {name: record[source] for name, source in (
            ("mean", "feature_mean"), ("scale", "feature_scale"),
            ("observed_count", "observed_count"), ("active_features", "active_features"),
            ("constant_features", "constant_features"))}
        return cls(np.asarray(record["coefficients"], dtype=float), float(record["alpha"]),
                   float(record["l2_penalty"]), standardization, int(record["training_rows"]),
                   int(record["training_routed_rows"]), float(record["training_brier"]),
                   float(record["training_objective"]), record["optimization"])


def _optimize(c0, labels, design, penalty, bias):
    dimensions = design.shape[1]
    null = np.zeros(dimensions + 1)
    bias_parameters = np.r_[bias, np.zeros(dimensions)]
    candidates = [("identity_kink", null), ("exact_bias", bias_parameters)]
    if not np.any(design):
        parameters = min(candidates, key=lambda pair: _objective(pair[1], c0, labels, design, penalty)[0])[1]
        return parameters, {"selected_candidate": "exact_bias_or_identity", "converged_numeric_trials": 0,
                            "powell_refinement": False, "known_candidate_objectives": [
                            _objective(v, c0, labels, design, penalty)[0] for _, v in candidates]}
    trials = [("bias_left", bias_parameters, "left"), ("identity_left", null, "left"),
              ("identity_right", null, "right")]
    converged = 0
    for name, initial, boundary in trials:
        result = minimize(_objective, initial, args=(c0, labels, design, penalty, boundary),
                          jac=True, method="L-BFGS-B",
                          options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 400, "maxls": 50})
        if result.success and np.isfinite(result.fun) and np.isfinite(result.x).all():
            converged += 1
            candidates.append((name, result.x))
    best_name, best = min(candidates, key=lambda pair: _objective(pair[1], c0, labels, design, penalty)[0])
    t = design @ best[1:] - best[0]
    _, gradient = _objective(best, c0, labels, design, penalty)
    refine = bool(not converged or np.min(np.abs(t)) <= KINK_TOLERANCE or np.max(np.abs(gradient)) > 1e-5)
    if refine:
        result = minimize(lambda p: _objective(p, c0, labels, design, penalty)[0], best,
                          method="Powell", options={"xtol": 1e-8, "ftol": 1e-12,
                                                     "maxiter": 250, "maxfev": 5000})
        if result.success and np.isfinite(result.fun) and np.isfinite(result.x).all():
            converged += 1
            candidates.append(("powell_nonsmooth", result.x))
    if not converged:
        raise NotEstimable("Piecewise optimization failed to converge; no fold was discarded")
    best_name, best = min(candidates, key=lambda pair: _objective(pair[1], c0, labels, design, penalty)[0])
    t = design @ best[1:] - best[0]
    return best, {"selected_candidate": best_name, "converged_numeric_trials": converged,
                  "powell_refinement": refine, "training_min_abs_t": float(np.min(np.abs(t))),
                  "training_near_kink_rows": int((np.abs(t) <= KINK_TOLERANCE).sum()),
                  "left_gradient_max_abs": float(np.max(np.abs(_objective(best, c0, labels, design, penalty, 'left')[1]))),
                  "right_gradient_max_abs": float(np.max(np.abs(_objective(best, c0, labels, design, penalty, 'right')[1]))),
                  "known_candidate_objectives": [_objective(v, c0, labels, design, penalty)[0] for _,v in candidates[:2]],
                  "boundary_handling": "declared one-sided derivatives; exact kink candidates; no smoothing"}


def _fit_penalties(c0, labels, x, observed, route, penalties, *, bias=None):
    chosen = np.flatnonzero(route)
    if not len(chosen) or np.unique(labels[chosen]).size != 2:
        raise NotEstimable("Routed training fold needs both Clean correctness classes")
    z, active, parameters = _standardize(x, observed, x, observed)
    design = np.zeros(z.shape)
    design[active] = z[active]  # Additive masked identity, not observed imputation.
    design = design[chosen]
    clean, target = c0[chosen], labels[chosen]
    bias = _bias_alpha(clean, target) if bias is None else bias
    for penalty in penalties:
        weights, optimization = _optimize(clean, target, design, penalty, bias)
        # A column absent or constant in training is analytically irrelevant;
        # force its regularized optimum to exact zero after numerical refinement.
        irrelevant = ~np.asarray(parameters["active_features"], dtype=bool) | np.asarray(parameters["constant_features"], dtype=bool)
        weights[1:][irrelevant] = 0.
        objective = _objective(weights, clean, target, design, penalty)[0]
        brier = float(np.mean((transform(clean, design @ weights[1:] - weights[0]) - target) ** 2))
        yield PiecewiseFit(weights[1:].copy(), float(weights[0]), float(penalty), parameters,
                           len(labels), len(chosen), brier, objective, optimization)


def fit(c0, r0, x, observed, penalty, *, route=None):
    c0, labels = _endpoints(c0, r0)
    x, observed, route = _matrix(x, observed, len(c0), route)
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty < 0 or (not x.shape[1] and penalty != 0):
        raise ValueError("Finite nonnegative L2 required; Bias-only uses zero")
    return next(_fit_penalties(c0, labels, x, observed, route, (penalty,)))


def _penalties(x, penalties):
    penalties = tuple(dict.fromkeys(map(float, penalties)))
    if (not penalties or any(not np.isfinite(p) or p < 0 for p in penalties)
            or (not x.shape[1] and penalties != (0.,))
            or (x.shape[1] and any(p <= 0 for p in penalties))):
        raise ValueError("Feature L2 candidates must be positive; Bias-only uses (0,)")
    return penalties


def nested_oof(c0, r0, x, observed, groups, penalties, *, plan=None, route=None):
    c0, labels, groups = _endpoints(c0, r0, groups)
    x, observed, route = _matrix(x, observed, len(c0), route)
    penalties = _penalties(x, penalties)
    plan = prepare_folds(c0, labels, groups) if plan is None else plan
    if not isinstance(plan, PiecewiseFoldPlan) or not (np.array_equal(plan.confidence, c0)
            and np.array_equal(plan.labels, labels) and np.array_equal(plan.groups, groups)):
        raise ValueError("Piecewise fold plan differs from original Clean endpoints")
    for fold in plan.folds:
        for split in (fold.outer, *fold.inner):
            use = split.train[route[split.train]]
            if not len(use) or np.unique(labels[use]).size != 2:
                raise NotEstimable("A routed training fold lacks both Clean correctness classes")
        if any(not route[split.held].any() for split in fold.inner):
            raise NotEstimable("An inner held fold has no routed validation observation")
    route_digest = sha256(np.packbits(route).tobytes() + str(len(route)).encode()).hexdigest()
    def fitted(split, candidates):
        key = route_digest, split.train.tobytes()
        if key not in plan.bias_cache:
            selected = split.train[route[split.train]]
            plan.bias_cache[key] = _bias_alpha(c0[selected], labels[selected])
        return _fit_penalties(c0[split.train], labels[split.train], x[split.train],
                              observed[split.train], route[split.train], candidates,
                              bias=plan.bias_cache[key])
    oof, records = np.full(len(c0), np.nan), []
    for index, fold in enumerate(plan.folds):
        guesses = np.full((len(penalties), len(c0)), np.nan)
        for split in fold.inner:
            for j, model in enumerate(fitted(split, penalties)):
                guesses[j, split.held] = model.predict(c0[split.held], x[split.held], observed[split.held], route=route[split.held])
        selected = fold.outer.train[route[fold.outer.train]]
        if not np.isfinite(guesses[:, fold.outer.train]).all():
            raise NotEstimable("Missing inner predictions under fixed piecewise protocol")
        scores = {p:float(np.mean((guesses[j, selected]-labels[selected])**2)) for j,p in enumerate(penalties)}
        best = min(scores, key=lambda p:(scores[p], -p))
        model = next(fitted(fold.outer, (best,)))
        held = fold.outer.held
        oof[held] = model.predict(c0[held], x[held], observed[held], route=route[held])
        records.append({"fold":index, "held_dialogue_sha256":fold.held_digest,
            "training_dialogues_sha256":fold.train_digest,
            "inner_held_dialogues_sha256":list(fold.inner_digests),
            "inner_training_dialogues_sha256":list(fold.inner_train_digests),
            "held_rows":len(held), "held_routed_rows":int(route[held].sum()),
            "inner_held_routed_rows":[int(route[s.held].sum()) for s in fold.inner],
            "inner_brier":{str(k):v for k,v in scores.items()}, "route_sha256":route_digest,
            **model.receipt()})
    if not np.isfinite(oof).all() or not np.array_equal(oof[~route], c0[~route]):
        raise NotEstimable("Incomplete piecewise OOF or altered C0 fallback")
    return oof, records


def select_full_penalty(c0, r0, x, observed, groups, penalties, *, route=None):
    """Choose final-fit L2 on three full-Validation Dialogue folds only."""
    c0, labels, groups = _endpoints(c0, r0, groups)
    x, observed, route = _matrix(x, observed, len(c0), route)
    penalties = _penalties(x, penalties)
    mapping = split_groups(Counter(groups.tolist()), INNER_FOLDS)
    membership = np.array([mapping[g] for g in groups])
    predictions = np.full((len(penalties), len(c0)), np.nan)
    receipts = []
    for j in range(INNER_FOLDS):
        held = membership == j
        train = ~held
        if not route[held].any() or np.unique(labels[train & route]).size != 2:
            raise NotEstimable("Full-Validation L2 selection has an unestimable declared fold")
        bias = _bias_alpha(c0[train & route], labels[train & route])
        for k, model in enumerate(_fit_penalties(c0[train], labels[train], x[train], observed[train], route[train], penalties, bias=bias)):
            predictions[k, held] = model.predict(c0[held], x[held], observed[held], route=route[held])
        receipts.append({"fold":j, "held_dialogues_sha256":digest_groups(set(groups[held].tolist())),
                         "training_dialogues_sha256":digest_groups(set(groups[train].tolist())),
                         "held_rows":int(held.sum()), "held_routed_rows":int(route[held].sum())})
    scores = {p:float(np.mean((predictions[k, route]-labels[route])**2)) for k,p in enumerate(penalties)}
    best = min(scores, key=lambda p:(scores[p], -p))
    return best, {"status":STATUS, "selection":"3_fold_dialogue_on_full_validation",
                  "inner_brier":{str(k):v for k,v in scores.items()}, "selected_l2":best,
                  "folds":receipts}
