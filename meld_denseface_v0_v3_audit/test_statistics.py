"""Synthetic tests of keyed cohorts, undefined statistics and Train-only bins."""

from copy import deepcopy
import json

import numpy as np
import pytest

from meld_denseface_v0_v3_audit.statistics import (
    _hist, cohort_masks, paired_statistics, statistics_tables,
)


def example():
    features, valid, keys = {}, {}, {}
    for split in ("train", "validation"):
        x = np.array([[1., 2., 3.], [3., 2., 1.], [1., 4., 2.], [2., 0., 4.]], dtype=np.float32)
        v0, v3 = np.array([True, True, False, False]), np.array([True, False, True, False])
        features[split] = {"v0": x.copy(), "v3": x.copy() * 2,
                           "official": x.copy() * -3 + 1}
        valid[split] = {"v0": v0, "v3": v3, "official": np.array([True, True, True, False])}
        # Invalid numeric values are deliberate: only validity determines which
        # rows enter statistics, so placeholders cannot alter a comparison.
        features[split]["v0"][~v0] = 10000.
        features[split]["v3"][~v3] = -10000.
        keys[split] = {source: [(f"private_{split}_{i}", i, i) for i in range(4)] for source in features[split]}
    return features, valid, keys


def row(table, kind, **fields):
    return next(r for r in table if r["record_type"] == kind and all(r.get(k) == v for k, v in fields.items()))


def test_pairwise_metrics_and_undefined_rows_are_never_silently_zero():
    a = np.array([[1., 2., 3.], [0., 0., 0.], [2., 2., 2.]], np.float32)
    b = a.copy()
    b[0] = [1., 3., 5.]
    rows = paired_statistics(a, b)
    summary = row(rows, "paired_summary")
    assert summary["cosine_defined_rows"] == 2 and summary["cosine_undefined_rows"] == 1
    assert summary["pearson_rows_defined"] == 1 and summary["pearson_rows_undefined"] == 2
    assert summary["pearson_row_mean"] == pytest.approx(1.)
    assert summary["mae"] == pytest.approx(1 / 3)
    assert summary["rmse"] == pytest.approx(np.sqrt(5 / 9))
    assert summary["row_l1_mean"] == 1.
    assert summary["row_l2_mean"] == pytest.approx(np.sqrt(5) / 3)
    assert summary["bitwise_equal_rows"] == summary["within_tolerance_rows"] == 2
    assert summary["row_relative_l2_undefined_rows"] == 1
    json.dumps(rows, allow_nan=False)


def test_identical_features_have_exact_bytes_cka_and_covariance_with_no_claim_gate():
    x = np.random.default_rng(29).normal(size=(12, 5)).astype(np.float32)
    rows = paired_statistics(x, x.copy(), tags={"split": "train", "cohort": "common"})
    summary, covariance = row(rows, "paired_summary"), row(rows, "covariance_summary")
    assert summary["bitwise_equal_rows"] == 12
    assert summary["cosine_mean"] == pytest.approx(1.)
    assert summary["pearson_row_mean"] == pytest.approx(1.)
    assert summary["max_abs"] == 0. and summary["linear_cka"] == pytest.approx(1.)
    assert covariance["covariance_difference_frobenius"] == 0.
    assert "not a pass/fail gate" in summary["tolerance_interpretation"]
    geometry = row(rows, "utterance_geometry_summary")
    assert geometry["pairwise_cosine_geometry_pearson"] == pytest.approx(1.)


def test_bitwise_distinguishes_signed_zero_and_dtype_from_equal_numbers():
    x = np.array([[0., 1., 2.]], np.float32)
    y = x.copy()
    y[0, 0] = -0.
    assert row(paired_statistics(x, y), "paired_summary")["bitwise_equal_rows"] == 0
    assert row(paired_statistics(x, x.astype(np.float64)), "paired_summary")["bitwise_equal_rows"] == 0
    assert row(paired_statistics(x, y), "paired_summary")["within_tolerance_rows"] == 1


def test_constant_coordinates_have_explicit_undefined_correlations_and_covariance():
    x = np.ones((3, 4), dtype=np.float32)
    rows = paired_statistics(x, x * 2)
    summary = row(rows, "paired_summary")
    covariance = row(rows, "covariance_summary")
    assert summary["pearson_row_mean"] is None and summary["pearson_rows_undefined"] == 3
    assert summary["pearson_dimensions_defined"] == 0 and summary["pearson_dimensions_undefined"] == 4
    assert covariance["linear_cka"] is None
    assert covariance["relative_covariance_difference"] is None
    assert all(r["pearson"] is None for r in rows if r["record_type"] == "dimension_pair")


def test_empty_and_single_row_cohorts_do_not_invent_covariance_or_distances():
    empty = paired_statistics(np.empty((0, 3), np.float32), np.empty((0, 3), np.float32))
    summary = row(empty, "paired_summary")
    assert summary["n_rows"] == 0 and summary["mae"] is None
    assert row(empty, "covariance_summary")["linear_cka"] is None
    assert not any(r["record_type"] == "dimension_pair" for r in empty)
    one = paired_statistics(np.ones((1, 3), np.float32), np.ones((1, 3), np.float32))
    assert row(one, "covariance_summary")["status"].startswith("not_estimable")
    assert row(one, "paired_summary")["pearson_dimensions_undefined"] == 3
    json.dumps(empty + one, allow_nan=False)


def test_orthogonal_basis_changes_can_preserve_cka_despite_low_coordinate_cosine():
    x = np.random.default_rng(5).normal(size=(30, 4)).astype(np.float64)
    rows = paired_statistics(x, -x, tags={"interpretation": "reference_only_no_acceptance_gate"})
    summary = row(rows, "paired_summary")
    assert summary["cosine_mean"] == pytest.approx(-1.)
    assert summary["linear_cka"] == pytest.approx(1.)
    assert summary["interpretation"] == "reference_only_no_acceptance_gate"


def test_fixed_cohorts_ignore_invalid_placeholders_and_do_not_mutate_masks():
    features, valid, keys = example()
    before = deepcopy(valid)
    tables = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    for split in valid:
        for source in valid[split]:
            np.testing.assert_array_equal(valid[split][source], before[split][source])
    counts = [r for r in tables["UTTERANCE_ALIGNMENT_AUDIT"] if r["split"] == "train"]
    assert {r["cohort"]: r["n_rows"] for r in counts} == dict.fromkeys(("common", "old_only", "new_only", "both_invalid"), 1)
    paired = tables["V0_V3_FEATURE_COMPARISON"]
    assert row(paired, "paired_summary", split="train", cohort="common")["n_rows"] == 1
    assert row(paired, "paired_summary", split="train", cohort="old_only")["n_rows"] == 0
    assert row(paired, "paired_summary", split="train", cohort="new_only")["mae"] is None
    distribution = tables["FEATURE_DISTRIBUTION"]
    new = row(distribution, "source_summary", split="train", cohort="new_only", source="v3")
    assert new["coordinate_mean"] == pytest.approx(14 / 3)
    assert row(distribution, "source_summary", split="train", cohort="old_only", source="v0")["n_rows"] == 1
    assert all(r["interpretation"] == "reference_only_no_acceptance_gate"
               for r in tables["OFFICIAL_V3_FEATURE_COMPARISON"])
    output = json.dumps(tables, allow_nan=False)
    assert "private_train" not in output and "private_validation" not in output


def test_train_only_histogram_envelope_and_unbounded_tail_mass():
    features, valid, keys = example()
    original = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    features["validation"]["v3"][valid["validation"]["v3"]] += 1e6
    shifted = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    for j in range(3):
        a = row(original["FEATURE_DISTRIBUTION"], "train_validation_shift_dimension", source="v3", cohort="own_valid", dimension=j)
        b = row(shifted["FEATURE_DISTRIBUTION"], "train_validation_shift_dimension", source="v3", cohort="own_valid", dimension=j)
        assert a["histogram_lower"] == b["histogram_lower"] and a["histogram_upper"] == b["histogram_upper"]
        assert b["validation_outside_train_envelope_fraction"] == 1.
        assert b["js_divergence_natural_log"] == pytest.approx(np.log(2))
        assert b["wasserstein"] == pytest.approx(1e6)
    p, below, above = _hist(np.array([0., 1., 2.]), np.array([0., 1., 2.]))
    assert below == above == 0 and p.sum() == 1.


def test_pair_histogram_edges_are_shared_and_training_fitted():
    features, valid, keys = example()
    tables = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    paired = tables["V0_V3_FEATURE_COMPARISON"]
    train = row(paired, "dimension_pair", split="train", cohort="common", dimension=0)
    val = row(paired, "dimension_pair", split="validation", cohort="common", dimension=0)
    assert train["histogram_lower"] == val["histogram_lower"] == 1.
    assert train["histogram_upper"] == val["histogram_upper"] == 2.
    assert train["histogram_shared_edges"] and train["histogram_fit_split"] == "train"


def test_official_v3_full_joint_cohort_includes_old_common_and_new_only_rows():
    features, valid, keys = example()
    tables = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    pairs = tables["OFFICIAL_V3_FEATURE_COMPARISON"]
    for split in ("train", "validation"):
        tags = dict(split=split, left="official", right="v3")
        common = row(pairs, "paired_summary", cohort="common", **tags)
        new_only = row(pairs, "paired_summary", cohort="new_only", **tags)
        full = row(pairs, "paired_summary", cohort="all_joint_valid", **tags)
        expected = valid[split]["official"] & valid[split]["v3"]
        assert full["n_rows"] == common["n_rows"] + new_only["n_rows"] == expected.sum() == 2
        assert full["n_cohort_rows"] == len(expected) == 4
        assert full["n_joint_valid_rows"] == expected.sum()
        assert row(pairs, "covariance_summary", cohort="all_joint_valid", **tags)["n_rows"] == 2
        assert row(pairs, "utterance_geometry_summary", cohort="all_joint_valid", **tags)["n_rows"] == 2
        assert len([r for r in pairs if r["record_type"] == "dimension_pair" and r.get("split") == split
                    and r.get("left") == "official" and r.get("right") == "v3" and r.get("cohort") == "all_joint_valid"]) == 3
        distributions = tables["FEATURE_DISTRIBUTION"]
        for source in ("official", "v3"):
            summary = row(distributions, "source_summary", split=split, source=source, cohort="official_v3_common")
            assert summary["n_rows"] == full["n_rows"]
            assert summary["coordinate_mean"] == pytest.approx(features[split][source][expected].mean())
            assert len([r for r in distributions if r["record_type"] == "dimension_distribution" and r.get("split") == split
                        and r.get("source") == source and r.get("cohort") == "official_v3_common"]) == 3
        own_official = row(distributions, "source_summary", split=split, source="official", cohort="own_valid")
        assert own_official["n_rows"] == 3  # Own-valid is a different cohort and cannot replace B.
        old = row(pairs, "paired_summary", split=split, left="official", right="v0", cohort="all_joint_valid")
        assert old["n_rows"] == int((valid[split]["official"] & valid[split]["v0"]).sum()) == 2


def test_full_official_joint_pair_bins_remain_fitted_on_training_intersection():
    features, valid, keys = example()
    before = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    features["validation"]["official"] += 10000.
    after = statistics_tables(features, valid, keys=keys, width=3, bins=4)
    tags = dict(split="validation", cohort="all_joint_valid", left="official", right="v3", dimension=0)
    a = row(before["OFFICIAL_V3_FEATURE_COMPARISON"], "dimension_pair", **tags)
    b = row(after["OFFICIAL_V3_FEATURE_COMPARISON"], "dimension_pair", **tags)
    assert a["histogram_lower"] == b["histogram_lower"] == -2.
    assert a["histogram_upper"] == b["histogram_upper"] == 2.
    assert b["histogram_shared_edges"] and b["histogram_fit_split"] == "train"


def test_342_dimension_rows_and_covariance_ddof_are_explicit():
    x = np.random.default_rng(13).normal(size=(4, 342)).astype(np.float32)
    rows = paired_statistics(x, x)
    assert len([r for r in rows if r["record_type"] == "dimension_pair"]) == 342
    covariance = row(rows, "covariance_summary")
    assert covariance["covariance_ddof"] == 1
    assert covariance["covariance_trace_left"] == pytest.approx(np.var(x.astype(np.float64), axis=0, ddof=1).sum())


@pytest.mark.parametrize("change,match", [("order", "Canonical key order"),
                                         ("duplicate", "Canonical key order"),
                                         ("mask", "Boolean"),
                                         ("nonfinite", "finite floating"),
                                         ("width", "declared width"),
                                         ("split", "Train/Validation")])
def test_invalid_alignment_scope_or_values_are_rejected(change, match):
    features, valid, keys = example()
    if change == "order":
        keys["validation"]["v3"] = keys["validation"]["v3"][::-1]
    elif change == "duplicate":
        keys["train"]["v0"][0] = keys["train"]["v0"][1]
    elif change == "mask":
        valid["train"]["v0"] = valid["train"]["v0"].astype(int)
    elif change == "nonfinite":
        features["train"]["v0"][0, 0] = np.nan
    elif change == "width":
        features["train"]["v0"] = features["train"]["v0"][:, :2]
    else:
        features["forbidden"] = features["train"]
    with pytest.raises(ValueError, match=match):
        statistics_tables(features, valid, keys=keys, width=3)
