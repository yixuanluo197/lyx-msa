"""Observed-only summaries and routing; no supervised fitting is performed here."""

from collections import defaultdict

import numpy as np
from scipy.special import expit, logit

from cmerc_behavior_indicator_screening.protocol import PRIMARY
from cmerc_behavioral_reliability_calibration.run import CONDITION_MODE


MODALITIES = ("text", "audio", "visual")
METRICS = ("js", "drop", "mu", "delta", "delta_absolute")


def build_availability(condition_rows, canonical_keys, seed):
    """Aggregate fixed primary condition summaries, preserving every canonical row.

    Rows have already been reduced over physical versions inside each condition.
    Conditions receive equal weight, irrespective of their physical version K.
    Absolute delta is taken after the signed modality-level reduction.
    """
    keys = [tuple(key) for key in canonical_keys]
    if len(keys) != len(set(keys)):
        raise ValueError("Canonical keys must be unique")
    positions = {key: i for i, key in enumerate(keys)}
    groups, endpoints = defaultdict(dict), {}
    for row in condition_rows:
        if any(str(name).lower().startswith("e1") for name in row):
            raise ValueError("E1 outputs are forbidden in behavior inputs")
        if row["seed"] != seed:
            continue
        key = (str(row["dialogue_id"]), str(row["utterance_id"]), int(row["source_utterance_index"]))
        if key not in positions:
            raise ValueError("Behavior row has no canonical key")
        endpoint = (row["c0"], row["r0"])
        if (not np.isfinite(endpoint[0]) or not 0 <= endpoint[0] <= 1
                or endpoint[1] not in (0, 1) or endpoints.setdefault(key, endpoint) != endpoint):
            raise ValueError("Inconsistent original Clean endpoint")
        condition = row["condition"]
        if condition in groups[key]:
            raise ValueError("Duplicate condition for a canonical key and seed")
        values = np.asarray([row[name] for name in METRICS[:-1]], dtype=float)
        if not np.isfinite(values).all() or row["k"] < 1:
            raise ValueError("A behavior summary needs finite observations and positive K")
        groups[key][condition] = values
        if condition in PRIMARY and row["role"] != "primary":
            raise ValueError("Primary condition has a conflicting frozen role")

    matrix = np.full((len(keys), len(MODALITIES) * len(METRICS)), np.nan)
    mask = np.zeros(matrix.shape, dtype=bool)
    metadata = []
    for key in keys:
        by_mode = {mode: [] for mode in MODALITIES}
        for condition in sorted(groups[key]):
            if condition in PRIMARY:
                by_mode[CONDITION_MODE[condition]].append(condition)
        for mode_index, mode in enumerate(MODALITIES):
            conditions = by_mode[mode]
            if conditions:
                signed = np.mean([groups[key][condition] for condition in conditions], axis=0)
                columns = slice(mode_index * len(METRICS), (mode_index + 1) * len(METRICS))
                matrix[positions[key], columns] = [*signed, abs(signed[3])]
                mask[positions[key], columns] = True
        metadata.append({"key": key, "seed": seed, "conditions": by_mode,
                         "available_modalities": [mode for mode in MODALITIES if by_mode[mode]]})
    return matrix, mask, metadata


def summarize(values):
    """Describe finite observed values without inventing missing observations."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Summary needs a nonempty finite vector")
    quantiles = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return {"n": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), map(float, quantiles))),
            "negative_count": int(np.count_nonzero(values < 0)),
            "near_zero_count": int(np.count_nonzero(np.abs(values) <= 1e-10))}


def _observations(values, mask):
    values, mask = np.asarray(values, dtype=float), np.asarray(mask)
    if values.ndim != 2 or mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError("Expected matching 2D values and boolean observation mask")
    if not np.isfinite(values[mask]).all():
        raise ValueError("Observed features must be finite")
    return values, mask


def masked_standardize(train_x, train_mask, eval_x, eval_mask):
    """Fit per-feature moments on observed training values only.

    A feature without training observations remains inactive even when it is
    observed in a held fold. Inactive outputs stay NaN and are never multiplied.
    """
    train_x, train_mask = _observations(train_x, train_mask)
    eval_x, eval_mask = _observations(eval_x, eval_mask)
    if train_x.shape[1] != eval_x.shape[1]:
        raise ValueError("Training and evaluation feature dimensions differ")
    count = train_mask.sum(axis=0)
    learned = count > 0
    means, scales = np.full(count.shape, np.nan), np.full(count.shape, np.nan)
    z, active = np.full(eval_x.shape, np.nan), eval_mask & learned[None, :]
    for column in np.flatnonzero(learned):
        observed = train_x[train_mask[:, column], column]
        means[column] = observed.mean()
        scales[column] = observed.std() or 1.0
        take = active[:, column]
        z[take, column] = (eval_x[take, column] - means[column]) / scales[column]
    params = {"mean": [float(v) if keep else None for v, keep in zip(means, learned)],
              "scale": [float(v) if keep else None for v, keep in zip(scales, learned)],
              "observed_count": count.astype(int).tolist(), "active_features": learned.tolist()}
    return z, active, params


def routed_predict(c0, z, mask, b, weights, route_available):
    """Apply supplied parameters to available observations; never fit parameters.

    route_available is selected-feature availability before training-fold feature
    removal. Bias-only callers supply the actual modality-union route explicitly.
    Rows outside the route preserve the original C0 values, including exact 0/1.
    """
    z, mask = _observations(z, mask)
    c0, weights = np.asarray(c0, dtype=float), np.asarray(weights, dtype=float)
    route = np.asarray(route_available)
    if (c0.shape != (len(z),) or weights.shape != (z.shape[1],)
            or route.shape != c0.shape or route.dtype != np.bool_
            or not np.isfinite(c0).all() or np.any((c0 < 0) | (c0 > 1))
            or not np.isfinite(weights).all() or not np.isfinite(b)
            or np.any(mask.any(axis=1) & ~route)):
        raise ValueError("Invalid aligned confidence, coefficients or availability route")
    correction = np.zeros(len(z))
    for column in range(z.shape[1]):
        take = mask[:, column]
        correction[take] += weights[column] * z[take, column]
    output = c0.copy()
    output[route] = expit(logit(c0[route]) + float(b) + correction[route])
    return output


def require_formal_ready(approved_versions, source_complete, definitions_verified):
    """Refuse formal fitting without reviewed inputs and complete source binding."""
    if (isinstance(approved_versions, bool) or not isinstance(approved_versions, (int, np.integer))
            or approved_versions <= 0 or source_complete is not True or definitions_verified is not True):
        raise ValueError("Formal supervision blocked: reviewed versions, source completeness and definitions required")
