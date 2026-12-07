"""Aggregate keyed DenseFace comparisons with explicit undefined statistics.

No labels, model inference or files are used here. Matrices must already follow
the loader's common Canonical order. Official coordinates are reference evidence,
never a numerical acceptance gate for independently reconstructed features.
"""

import numpy as np
from scipy.stats import wasserstein_distance


SPLITS = ("train", "validation")
SOURCES = ("v0", "v3", "official")
COHORTS = ("common", "old_only", "new_only", "both_invalid")
QUANTILES = (0., .01, .05, .25, .5, .75, .95, .99, 1.)
QUANTILE_NAMES = ("minimum", "p01", "p05", "p25", "median", "p75", "p95", "p99", "maximum")


def _summary(x):
    x = np.asarray(x, dtype=float)
    if not x.size:
        return {"n": 0, "mean": None, "std": None, **{name: None for name in QUANTILE_NAMES}}
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite values cannot be silently omitted from feature statistics")
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std(ddof=0)),
            **dict(zip(QUANTILE_NAMES, map(float, np.quantile(x, QUANTILES)), strict=True))}


def _prefix(values, prefix):
    return {prefix + key: value for key, value in values.items()}


def _cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    left, right = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    defined = (left > 0) & (right > 0)
    values = np.full(len(a), np.nan)
    values[defined] = np.einsum("ij,ij->i", a[defined] / left[defined, None], b[defined] / right[defined, None])
    return np.clip(values, -1., 1.), defined


def _pearson(a, b, axis):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not a.shape[axis]:
        shape = a.shape[1 - axis]
        return np.full(shape, np.nan), np.zeros(shape, dtype=bool)
    centered_a = a - a.mean(axis=axis, keepdims=True)
    centered_b = b - b.mean(axis=axis, keepdims=True)
    na, nb = np.linalg.norm(centered_a, axis=axis), np.linalg.norm(centered_b, axis=axis)
    defined = (np.ptp(a, axis=axis) > 0) & (np.ptp(b, axis=axis) > 0) & (na > 0) & (nb > 0)
    values = np.full_like(na, np.nan, dtype=float)
    numerator = (centered_a * centered_b).sum(axis=axis)
    values[defined] = numerator[defined] / na[defined] / nb[defined]
    return np.clip(values, -1., 1.), defined


def cohort_masks(v0, v3):
    """Partition the Canonical roster without treating missing features as zero."""
    v0, v3 = np.asarray(v0), np.asarray(v3)
    if v0.dtype != np.bool_ or v3.dtype != np.bool_ or v0.ndim != 1 or v0.shape != v3.shape:
        raise ValueError("Cohorts require aligned Boolean V0/V3 masks")
    return {"common": v0 & v3, "old_only": v0 & ~v3, "new_only": ~v0 & v3, "both_invalid": ~v0 & ~v3}


def _matrix(x, width):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != width or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected finite floating feature matrix of the declared width")
    return x


def _covariance_comparison(a, b, tags):
    n, width = a.shape
    if n < 2:
        return {**tags, "record_type": "covariance_summary", "n_rows": n, "n_dimensions": width,
                "status": "not_estimable_fewer_than_two_rows", "linear_cka": None,
                "covariance_difference_frobenius": None, "relative_covariance_difference": None}
    a, b = (x.astype(np.float64) - x.mean(axis=0, dtype=np.float64) for x in (a, b))
    aa, bb, ab = a.T @ a, b.T @ b, a.T @ b
    norm_a, norm_b = float(np.linalg.norm(aa, "fro")), float(np.linalg.norm(bb, "fro"))
    denominator = norm_a * norm_b
    difference = float(np.linalg.norm(aa - bb, "fro") / (n - 1))
    return {**tags, "record_type": "covariance_summary", "n_rows": n, "n_dimensions": width,
            "status": "estimable", "covariance_ddof": 1,
            "covariance_left_frobenius": norm_a / (n - 1), "covariance_right_frobenius": norm_b / (n - 1),
            "covariance_difference_frobenius": difference,
            "relative_covariance_difference": difference / (norm_a / (n - 1)) if norm_a > 0 else None,
            "relative_covariance_status": "estimable" if norm_a > 0 else "undefined_zero_left_covariance",
            "covariance_trace_left": float(np.trace(aa) / (n - 1)),
            "covariance_trace_right": float(np.trace(bb) / (n - 1)),
            "linear_cka": float(np.clip(np.sum(ab ** 2) / denominator, 0., 1.)) if denominator > 0 else None,
            "linear_cka_status": "estimable" if denominator > 0 else "undefined_zero_centered_covariance",
            "interpretation": tags.get("interpretation", "descriptive_no_hypothesis_test")}


def _geometry(a, b, tags, maximum=256):
    norms_a, norms_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    eligible = np.flatnonzero((norms_a > 0) & (norms_b > 0))
    selected = eligible[np.linspace(0, len(eligible) - 1, min(maximum, len(eligible)), dtype=int)] if len(eligible) else eligible
    out = {**tags, "record_type": "utterance_geometry_summary", "n_rows": len(a),
           "geometry_sample_rows": len(selected), "geometry_zero_norm_rows_excluded": int(len(a) - len(eligible)),
           "geometry_sampling": "At most 256 evenly spaced eligible Canonical rows; fixed deterministic order, no outcomes",
           "geometry_pairs": int(len(selected) * (len(selected) - 1) // 2)}
    if len(selected) < 3:
        return {**out, "pairwise_cosine_geometry_pearson": None,
                "geometry_status": "not_estimable_fewer_than_three_nonzero_rows"}
    triangle = np.triu_indices(len(selected), 1)
    x, y = a[selected] / norms_a[selected, None], b[selected] / norms_b[selected, None]
    ga, gb = (x @ x.T)[triangle], (y @ y.T)[triangle]
    corr, defined = _pearson(ga[None], gb[None], axis=1)
    return {**out, "pairwise_cosine_geometry_pearson": float(corr[0]) if defined[0] else None,
            "geometry_status": "estimable" if defined[0] else "undefined_constant_pairwise_geometry"}


def paired_statistics(left, right, *, tags=None, atol=1e-5):
    """Return aggregate, dimension and covariance rows for aligned valid pairs."""
    left, right = np.asarray(left), np.asarray(right)
    if (left.ndim != 2 or left.shape[1] < 1 or right.shape != left.shape or left.dtype.kind != "f" or right.dtype.kind != "f"
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("Paired comparisons require aligned finite floating matrices")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Descriptive tolerance must be finite and nonnegative")
    tags = tags or {}
    n, width = left.shape
    a, b = left.astype(np.float64), right.astype(np.float64)
    delta = b - a
    cos, defined_cos = _cosine(a, b)
    pearson, defined_pearson = _pearson(a, b, axis=1)
    left_norm = np.linalg.norm(a, axis=1)
    relative_defined = left_norm > 0
    row_l2 = np.linalg.norm(delta, axis=1)
    exact = 0
    if n and left.dtype == right.dtype:
        byte_a = np.ascontiguousarray(left).view(np.uint8).reshape(n, -1)
        byte_b = np.ascontiguousarray(right).view(np.uint8).reshape(n, -1)
        exact = int(np.all(byte_a == byte_b, axis=1).sum())
    summary = {**tags, "record_type": "paired_summary", "n_rows": n, "n_dimensions": width,
               "status": "estimable" if n else "not_estimable_no_joint_valid_rows",
               "cosine_defined_rows": int(defined_cos.sum()), "cosine_undefined_rows": int((~defined_cos).sum()),
               "pearson_rows_defined": int(defined_pearson.sum()), "pearson_rows_undefined": int((~defined_pearson).sum()),
               **_prefix(_summary(cos[defined_cos]), "cosine_"),
               **_prefix(_summary(pearson[defined_pearson]), "pearson_row_"),
               "mae": float(np.abs(delta).mean()) if n else None,
               "rmse": float(np.sqrt(np.mean(delta ** 2))) if n else None,
               "max_abs": float(np.abs(delta).max()) if n else None,
               **_prefix(_summary(np.abs(delta).sum(axis=1)), "row_l1_"),
               **_prefix(_summary(row_l2), "row_l2_"),
               **_prefix(_summary(np.max(np.abs(delta), axis=1) if width else np.zeros(n)), "row_max_abs_"),
               **_prefix(_summary(row_l2[relative_defined] / left_norm[relative_defined]), "row_relative_l2_"),
               "row_relative_l2_undefined_rows": int((~relative_defined).sum()),
               "bitwise_equal_rows": exact, "bitwise_comparison_dtype_equal": left.dtype == right.dtype,
               "within_tolerance_rows": int(np.all(np.abs(delta) <= atol, axis=1).sum()),
               "comparison_tolerance": atol, "comparison_relative_tolerance": 0.,
               "tolerance_interpretation": "Descriptive count only, not a pass/fail gate"}
    dimensions = []
    if n:
        column_corr, defined_columns = _pearson(a, b, axis=0)
        summary.update(pearson_dimensions_defined=int(defined_columns.sum()),
                       pearson_dimensions_undefined=int((~defined_columns).sum()))
        for j in range(width):
            dimensions.append({**tags, "record_type": "dimension_pair", "dimension": j, "n_rows": n,
                               "mean_left": float(a[:, j].mean()), "mean_right": float(b[:, j].mean()),
                               "std_left": float(a[:, j].std(ddof=0)), "std_right": float(b[:, j].std(ddof=0)),
                               "std_ddof": 0, "pearson": float(column_corr[j]) if defined_columns[j] else None,
                               "pearson_defined": bool(defined_columns[j]),
                               "pearson_status": "estimable" if defined_columns[j] else "undefined_zero_variance_or_single_row",
                               "delta_mean": float(delta[:, j].mean()), "mae": float(np.abs(delta[:, j]).mean()),
                               "rmse": float(np.sqrt(np.mean(delta[:, j] ** 2))),
                               "max_abs": float(np.max(np.abs(delta[:, j])))})
    else:
        summary.update(pearson_dimensions_defined=0, pearson_dimensions_undefined=width)
    covariance = _covariance_comparison(a, b, tags)
    summary["linear_cka"] = covariance["linear_cka"]
    return [summary, covariance, _geometry(a, b, tags), *dimensions]


def _source_distribution(x, tags):
    n, width = x.shape
    aggregate = {**tags, "record_type": "source_summary", "n_rows": n, "n_dimensions": width,
                 "std_ddof": 0, "status": "estimable" if n else "not_estimable_no_valid_rows",
                 **_prefix(_summary(x.ravel()), "coordinate_"),
                 **_prefix(_summary(np.linalg.norm(x, axis=1)), "row_l2_"),
                 **_prefix(_summary(np.abs(x).sum(axis=1)), "row_l1_"),
                 **_prefix(_summary(x.mean(axis=1)), "row_mean_"),
                 **_prefix(_summary(x.std(axis=1, ddof=0)), "row_std_")}
    # Empty cohorts have a summary, without inventing 342 dimension estimates.
    if not n:
        return [aggregate]
    aggregate.update(zero_norm_rows=int(np.count_nonzero(np.linalg.norm(x, axis=1) == 0)),
                     constant_dimensions=int(np.count_nonzero(np.ptp(x, axis=0) == 0)))
    dimensions = [{**tags, "record_type": "dimension_distribution", "dimension": j, "n_rows": n,
                   "std_ddof": 0, **_summary(x[:, j]),
                   "zero_fraction": float(np.mean(x[:, j] == 0)), "negative_fraction": float(np.mean(x[:, j] < 0)),
                   "constant_dimension": bool(np.ptp(x[:, j]) == 0)} for j in range(width)]
    return [aggregate, *dimensions]


def _edges(train, bins):
    if not train.size:
        return None
    lower, upper = float(train.min()), float(train.max())
    if lower == upper:
        # Fixed numerical envelope around a constant Train value; Validation is
        # never consulted, and tail buckets preserve all future observations.
        margin = max(abs(lower), 1.) * 1e-6
        lower, upper = lower - margin, upper + margin
    return np.linspace(lower, upper, bins + 1)


def _hist(values, edges):
    # Explicit unbounded tails prevent Validation mass outside Train range from
    # disappearing from normalized histograms.
    below, above = int(np.count_nonzero(values < edges[0])), int(np.count_nonzero(values > edges[-1]))
    inside = values[(values >= edges[0]) & (values <= edges[-1])]
    central, _ = np.histogram(inside, bins=edges)
    counts = np.r_[below, central, above]
    return counts / counts.sum(), below, above


def _js(p, q):
    midpoint = (p + q) / 2
    def kl(x):
        nonzero = x > 0
        return float(np.sum(x[nonzero] * np.log(x[nonzero] / midpoint[nonzero])))
    return .5 * (kl(p) + kl(q))


def _distribution_shift(train, validation, tags, bins):
    n, width = train.shape
    m = len(validation)
    summary = {**tags, "record_type": "train_validation_shift_summary", "n_train": n, "n_validation": m,
               "histogram_bins": bins, "histogram_tail_bins": 2, "histogram_fit_split": "train",
               "status": "estimable" if n and m else "not_estimable_empty_train_or_validation"}
    if not n or not m:
        return [summary]
    rows = []
    for j in range(width):
        t, v = train[:, j], validation[:, j]
        edges = _edges(t, bins)
        p, _, _ = _hist(t, edges)
        q, below, above = _hist(v, edges)
        divergence = _js(p, q)
        std = float(t.std(ddof=0))
        delta = float(v.mean() - t.mean())
        rows.append({**tags, "record_type": "train_validation_shift_dimension", "dimension": j,
                     "n_train": n, "n_validation": m, "histogram_bins": bins, "histogram_tail_bins": 2,
                     "histogram_fit_split": "train", "histogram_lower": float(edges[0]), "histogram_upper": float(edges[-1]),
                     "js_divergence_natural_log": divergence, "js_distance": float(np.sqrt(divergence)),
                     "wasserstein": float(wasserstein_distance(t, v)), "delta_mean": delta,
                     "train_std": std, "validation_std": float(v.std(ddof=0)),
                     "standardized_mean_shift": delta / std if std > 0 else None,
                     "standardized_mean_shift_status": "estimable" if std > 0 else "undefined_zero_train_variance",
                     "validation_below_train_envelope_count": below, "validation_above_train_envelope_count": above,
                     "validation_outside_train_envelope_fraction": (below + above) / m})
    summary.update(js_divergence_mean=float(np.mean([r["js_divergence_natural_log"] for r in rows])),
                   js_distance_mean=float(np.mean([r["js_distance"] for r in rows])),
                   wasserstein_mean=float(np.mean([r["wasserstein"] for r in rows])),
                   standardized_mean_shift_undefined_dimensions=sum(r["standardized_mean_shift"] is None for r in rows),
                   validation_outside_train_envelope_fraction_mean=float(np.mean([r["validation_outside_train_envelope_fraction"] for r in rows])))
    if n >= 2 and m >= 2:
        centered_t, centered_v = train - train.mean(axis=0), validation - validation.mean(axis=0)
        cov_t, cov_v = centered_t.T @ centered_t / (n - 1), centered_v.T @ centered_v / (m - 1)
        norm = float(np.linalg.norm(cov_t, "fro"))
        difference = float(np.linalg.norm(cov_t - cov_v, "fro"))
        summary.update(covariance_shift_status="estimable", covariance_ddof=1,
                       covariance_train_frobenius=norm, covariance_validation_frobenius=float(np.linalg.norm(cov_v, "fro")),
                       covariance_difference_frobenius=difference,
                       relative_covariance_difference=difference / norm if norm > 0 else None,
                       relative_covariance_status="estimable" if norm > 0 else "undefined_zero_train_covariance")
    else:
        summary.update(covariance_shift_status="not_estimable_fewer_than_two_rows_in_a_split",
                       covariance_difference_frobenius=None, relative_covariance_difference=None)
    return [summary, *rows]


def statistics_tables(features, valid, *, keys=None, bins=32, width=342):
    """Return only public aggregate tables for fixed, aligned Train/Validation."""
    if set(features) != set(SPLITS) or set(valid) != set(SPLITS):
        raise ValueError("Require explicit Train/Validation feature and validity dictionaries")
    if keys is not None and (set(keys) != set(SPLITS) or any(set(keys[s]) != set(SOURCES) for s in SPLITS)):
        raise ValueError("Key dictionaries must contain exactly the declared splits and sources")
    if not isinstance(bins, int) or bins < 2 or not isinstance(width, int) or width < 1:
        raise ValueError("Require positive width and at least two fixed histogram bins")
    tables = {name: [] for name in ("V0_V3_FEATURE_COMPARISON", "OFFICIAL_V3_FEATURE_COMPARISON",
                                    "FEATURE_DISTRIBUTION", "UTTERANCE_ALIGNMENT_AUDIT")}
    matrices, masks, cohorts = {}, {}, {}
    for split in SPLITS:
        if set(features[split]) != set(SOURCES) or set(valid[split]) != set(SOURCES):
            raise ValueError("Require exactly v0, v3 and official feature sources")
        matrices[split] = {name: _matrix(features[split][name], width) for name in SOURCES}
        n = len(matrices[split]["v0"])
        if any(len(x) != n for x in matrices[split].values()):
            raise ValueError("All feature sources must share the Canonical row roster")
        masks[split] = {}
        for name in SOURCES:
            mask = np.asarray(valid[split][name])
            if mask.dtype != np.bool_ or mask.shape != (n,):
                raise ValueError("All validity masks must be aligned Boolean vectors")
            masks[split][name] = mask
        if keys is not None:
            reference = [tuple(k) for k in keys[split]["v0"]]
            if len(reference) != n or len(set(reference)) != n or any(
                    [tuple(k) for k in keys[split][name]] != reference for name in SOURCES):
                raise ValueError("Source identities differ from the shared Canonical key order")
        cohorts[split] = cohort_masks(masks[split]["v0"], masks[split]["v3"])
        for cohort, selected in cohorts[split].items():
            tables["UTTERANCE_ALIGNMENT_AUDIT"].append({"split": split, "cohort": cohort,
                "record_type": "cohort_counts", "n_canonical_rows": n, "n_rows": int(selected.sum()),
                "v0_valid_rows": int((selected & masks[split]["v0"]).sum()),
                "v3_valid_rows": int((selected & masks[split]["v3"]).sum()),
                "official_valid_rows": int((selected & masks[split]["official"]).sum()),
                "key_alignment": "verified_same_keys_and_order" if keys is not None else "Canonical_order_guaranteed_by_caller_loader",
                "interpretation": "Disjoint V0/V3 availability strata; invalid placeholders never enter paired comparisons"})
    for left, right in (("v0", "v3"), ("official", "v3"), ("official", "v0")):
        table = "V0_V3_FEATURE_COMPARISON" if left == "v0" else "OFFICIAL_V3_FEATURE_COMPARISON"
        pair_cohorts = (*COHORTS, "all_joint_valid") if left == "official" else COHORTS
        for cohort in pair_cohorts:
            scope = {split: np.ones(len(matrices[split][left]), dtype=bool) if cohort == "all_joint_valid"
                     else cohorts[split][cohort] for split in SPLITS}
            training_mask = scope["train"] & masks["train"][left] & masks["train"][right]
            training_left, training_right = (matrices["train"][name][training_mask] for name in (left, right))
            for split in SPLITS:
                keep = scope[split] & masks[split][left] & masks[split][right]
                a, b = (matrices[split][name][keep] for name in (left, right))
                tags = {"split": split, "cohort": cohort, "left": left, "right": right,
                        "n_cohort_rows": int(scope[split].sum()), "n_joint_valid_rows": int(keep.sum()),
                        "n_cohort_left_invalid": int((scope[split] & ~masks[split][left]).sum()),
                        "n_cohort_right_invalid": int((scope[split] & ~masks[split][right]).sum()),
                        "interpretation": "reference_only_no_acceptance_gate" if left == "official" else "same_key_same_valid_cohort_descriptive"}
                rows = paired_statistics(a, b, tags=tags)
                dimensions = [r for r in rows if r["record_type"] == "dimension_pair"]
                for row in dimensions:
                    j = row["dimension"]
                    edges = _edges(np.r_[training_left[:, j], training_right[:, j]], bins)
                    if edges is None:
                        row.update(histogram_js_divergence=None, histogram_status="not_estimable_empty_training_cohort")
                    else:
                        p, _, _ = _hist(a[:, j], edges)
                        q, _, _ = _hist(b[:, j], edges)
                        row.update(histogram_js_divergence=_js(p, q), histogram_status="estimable",
                                   histogram_fit_split="train", histogram_shared_edges=True,
                                   histogram_lower=float(edges[0]), histogram_upper=float(edges[-1]), histogram_bins=bins,
                                   histogram_tail_bins=2)
                tables[table].extend(rows)
    for source in SOURCES:
        source_cohorts = (*COHORTS, "own_valid", "official_v3_common") if source in ("official", "v3") else (*COHORTS, "own_valid")
        for cohort in source_cohorts:
            arrays = {}
            for split in SPLITS:
                if cohort == "official_v3_common":
                    selected = masks[split]["official"] & masks[split]["v3"]
                else:
                    selected = np.ones(len(matrices[split][source]), dtype=bool) if cohort == "own_valid" else cohorts[split][cohort].copy()
                selected &= masks[split][source]
                arrays[split] = matrices[split][source][selected].astype(np.float64)
                tags = {"split": split, "cohort": cohort, "source": source,
                        "n_cohort_rows": int(selected.sum()) if cohort in ("own_valid", "official_v3_common") else int(cohorts[split][cohort].sum()),
                        "interpretation": "reference_only_no_acceptance_gate" if source == "official" else "availability_stratum_valid_rows_only"}
                tables["FEATURE_DISTRIBUTION"].extend(_source_distribution(arrays[split], tags))
            tags = {"split": "train_to_validation", "cohort": cohort, "source": source,
                    "interpretation": "descriptive_population_shift_no_significance_claim"}
            tables["FEATURE_DISTRIBUTION"].extend(_distribution_shift(arrays["train"], arrays["validation"], tags, bins))
    return tables
