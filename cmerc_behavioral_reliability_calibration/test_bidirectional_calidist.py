import numpy as np
import pytest
from scipy.special import expit, logit

from cmerc_behavior_indicator_screening.cv import digest_groups

from .bidirectional_calidist import nested_lodo
from .models import _normalized, _raw_lambda
from .six_weight import nested_lodo as original_nested_lodo


def example():
    rng = np.random.default_rng(132)
    c0 = rng.uniform(.40, .75, 240)
    mu = np.zeros_like(c0)
    reliability = rng.uniform(2., 9., len(c0))
    delta = 1. / reliability - 1e-10
    y = rng.binomial(1, expit(logit(c0) - .7 * (reliability - 5.5)))
    return c0, y, mu, delta, np.repeat([f"d{i}" for i in range(5)], 48)


def test_signed_slope_can_adjust_predictions_in_both_directions():
    c0, y, mu, delta, groups = example()
    calibrated, folds = nested_lodo(c0, y, mu, delta, groups, (.03, .1), absolute=False)
    assert np.all((calibrated > 0.) & (calibrated < 1.))
    assert np.any(calibrated < c0) and np.any(calibrated > c0)
    assert all(fold["slope"] < 0. for fold in folds)
    assert all(len(fold["inner_held_dialogues_sha256"]) == 3 for fold in folds)


@pytest.mark.parametrize("absolute", [False, True])
def test_held_dialogue_cannot_change_parameters_and_uses_training_clip(absolute):
    c0, y, mu, delta, groups = example()
    held = groups == "d0"
    changed_delta, changed_y = delta.copy(), y.copy()
    changed_delta[held] = .01
    changed_y[held] = 1 - y[held]
    _, fits = nested_lodo(c0, y, mu, delta, groups, (.03, .1), absolute=absolute)
    predictions, changed = nested_lodo(c0, changed_y, mu, changed_delta, groups, (.03, .1), absolute=absolute)
    fit, new_fit = fits[0].copy(), changed[0].copy()
    assert fit["held_dialogue"] == new_fit["held_dialogue"] == "d0"
    for key in ("lambda_below_zero_before_clip", "lambda_above_ten_before_clip"):
        fit.pop(key)
        new_fit.pop(key)
    assert fit == new_fit
    assert changed[0]["lambda_above_ten_before_clip"] == held.sum()
    assert fit["training_dialogues_sha256"] == digest_groups(set(groups[~held]))
    train_raw = _raw_lambda(mu[~held], delta[~held], absolute)
    assert fit["lambda_min"] == train_raw.min()
    assert fit["lambda_max"] == train_raw.max()
    assert fit["lambda_mean"] == pytest.approx(_normalized(train_raw, train_raw.min(), train_raw.max()).mean())
    z_at_clip = (10. - fit["lambda_mean"]) / fit["lambda_scale"]
    np.testing.assert_allclose(predictions[held], expit(logit(c0[held]) + fit["bias"] + fit["slope"] * z_at_clip))


def test_constant_lambda_reduces_to_original_bias_only():
    c0, y, mu, delta, groups = example()
    delta.fill(.2)
    baseline, bias_folds = original_nested_lodo(c0, y, np.empty((len(y), 0)), groups, ())
    calibrated, folds = nested_lodo(c0, y, mu, delta, groups, (.03, .1), absolute=False)
    np.testing.assert_array_equal(calibrated, baseline)
    for fold, bias_fold in zip(folds, bias_folds, strict=True):
        assert fold["bias"] == bias_fold["intercept"]
        assert fold["slope"] == 0.
        assert fold["constant_training_range"]
        assert fold["l2_penalty"] == .1
