import numpy as np
import pytest
from scipy.special import expit, logit

from .fit import NotEstimable, nested_lodo, prepare_folds
from cmerc_behavioral_reliability_calibration.six_weight import nested_lodo as six_weight_lodo


def example():
    rng = np.random.default_rng(789)
    n = 210
    groups = np.repeat([f"d{i}" for i in range(5)], n // 5)
    c0 = rng.uniform(.4, .7, n)
    x = rng.uniform(0., 1., size=(n, 2))
    true = expit(logit(c0) + 4 * (x[:, 0] - x[:, 1]))
    return c0, rng.binomial(1, true), x, groups


def test_two_modal_behavior_columns_fit_opposite_adjustments():
    c0, y, x, groups = example()
    plan = prepare_folds(c0, y, groups)
    q, folds = nested_lodo(c0, y, x, groups, (.03, .1), plan=plan)
    assert np.any(q > c0) and np.any(q < c0)
    assert all(f["coefficients"][0] > 0. > f["coefficients"][1] for f in folds)
    assert all(len(f["inner_held_dialogues_sha256"]) == 3 for f in folds)
    q_single, _ = nested_lodo(c0, y, x[:, :1], groups, (.03, .1), plan=plan)
    assert q_single.shape == q.shape


def test_held_features_and_labels_cannot_change_fit_and_plan_rejects_stale_labels():
    c0, y, x, groups = example()
    plan = prepare_folds(c0, y, groups)
    _, base = nested_lodo(c0, y, x, groups, (.03, .1), plan=plan)
    held = groups == "d0"
    changed_x, changed_y = x.copy(), y.copy()
    changed_x[held] = [2., 3.]
    changed_y[held] = 1 - y[held]
    with pytest.raises(ValueError, match="Fold plan does not match"):
        nested_lodo(c0, changed_y, changed_x, groups, (.03, .1), plan=plan)
    _, changed = nested_lodo(c0, changed_y, changed_x, groups, (.03, .1))
    assert base[0] == changed[0]
    np.testing.assert_allclose(base[0]["feature_mean"], x[~held].mean(axis=0))
    np.testing.assert_allclose(base[0]["feature_scale"], x[~held].std(axis=0))


def test_a_constant_behavior_is_original_bias_only():
    c0, y, _, groups = example()
    x = np.full((len(y), 1), .1)
    q, folds = nested_lodo(c0, y, x, groups, (.03, .1))
    bias, baseline = six_weight_lodo(c0, y, np.empty((len(y), 0)), groups, ())
    np.testing.assert_array_equal(q, bias)
    assert all(f["coefficients"] == [0.] and f["l2_penalty"] == .1 for f in folds)
    assert all(f["intercept"] == b["intercept"] for f, b in zip(folds, baseline, strict=True))


def test_generalized_fitter_reproduces_frozen_six_weight_algorithm():
    c0, y, x, groups = example()
    x = np.c_[x, x ** 2, x ** 3]
    q, folds = nested_lodo(c0, y, x, groups, (.03, .1))
    reference, originals = six_weight_lodo(c0, y, x, groups, (.03, .1))
    np.testing.assert_allclose(q, reference, rtol=0., atol=2e-12)
    for actual, expected in zip(folds, originals, strict=True):
        assert actual["inner_held_dialogues_sha256"] == expected["inner_held_dialogues_sha256"]
        assert actual["l2_penalty"] == expected["l2_penalty"]
        np.testing.assert_allclose(actual["coefficients"], expected["coefficients"], rtol=0., atol=2e-12)


def test_missing_correctness_class_is_explicitly_not_estimable():
    c0, y, x, groups = example()
    with pytest.raises(NotEstimable, match="both Clean correctness"):
        nested_lodo(c0, np.ones_like(y), x, groups, (.03, .1))
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        nested_lodo(c0, y, x, groups, (.03, .1))
