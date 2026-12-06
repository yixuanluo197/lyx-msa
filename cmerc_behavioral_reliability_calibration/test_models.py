import numpy as np
import pytest
from scipy.special import expit, logit

from cmerc_behavioral_reliability_calibration.models import (
    CALIDIST_EPS,
    fit_behavior,
    fit_calidist,
    fit_calidist_lodo,
)


@pytest.mark.parametrize("absolute", [False, True])
def test_grid_reproduces_standalone_lodo_without_held_rows(absolute):
    rng = np.random.default_rng(113)
    groups = np.repeat(np.array(["alfa", "bravo", "charlie"], dtype=object), 12)
    c0 = rng.uniform(0.35, 0.99, len(groups))
    y = rng.integers(0, 2, len(groups))
    mu = rng.uniform(0, 0.4, len(groups))
    delta = rng.uniform(-0.1, 0.15, len(groups))
    fits = fit_calidist_lodo(c0, y, mu, delta, groups, absolute)
    for name, fit in fits.items():
        held = groups == name
        expected = fit_calidist(c0[~held], y[~held], mu[~held], delta[~held], absolute)
        assert fit.alpha == expected.alpha
        assert fit.beta == expected.beta
        assert fit.train_brier == pytest.approx(expected.train_brier)
        actual = fit.predict(c0[held], mu[held], delta[held])
        assert np.all(actual <= c0[held])
        assert np.allclose(actual, expected.predict(c0[held], mu[held], delta[held]))


def test_held_label_changes_leave_held_calidist_parameters_unchanged():
    c0 = np.array([0.83, 0.65, 0.72, 0.85, 0.6, 0.68])
    y = np.array([0, 1, 0, 1, 0, 1])
    mu = np.array([0.0, 0.4, 0.2, 0.1, 0.02, 0.31])
    delta = np.array([0.5, -0.2, 0.1, 0.15, -0.05, 0.3])
    g = np.array(["a", "a", "b", "b", "c", "c"])
    signed = fit_calidist_lodo(c0, y, mu, delta, g, absolute=False)
    y[g == "b"] ^= 1
    modified = fit_calidist_lodo(c0, y, mu, delta, g, absolute=False)
    assert signed["b"] == modified["b"]
    assert signed["b"].lambda_min < 0


def test_calidist_grid_bounds_clipping_and_signed_singularity():
    c0, y, mu = np.array([0.8, 0.7]), np.array([1, 0]), np.array([0.2, 0.4])
    delta = np.array([-0.1, 0.2])
    fit = fit_calidist(c0, y, mu, delta, absolute=False)
    assert fit.lambda_min == pytest.approx(0.8 / (-0.1 + CALIDIST_EPS))
    assert fit.lambda_max == pytest.approx(0.6 / (0.2 + CALIDIST_EPS))
    assert fit.predict([.9], [0.], [.0001])[0] == pytest.approx(.9 * expit(fit.beta * (10 - fit.alpha)))
    assert fit.diagnostics([0.], [.0001])["lambda_above_ten_before_clip"] == 1
    with pytest.raises(ValueError, match="exactly zero"):
        fit_calidist(c0, y, mu, [-CALIDIST_EPS, 0.2], absolute=False)


def test_behavior_learns_a_simplex_and_bidirectional_updates():
    rng = np.random.default_rng(425)
    c0 = np.full(700, .65)
    features = rng.normal(size=(len(c0), 3, 2))
    probability = expit(logit(c0) + 2.2 * features[:, 1, 0] - 0.4 * features[:, 1, 1])
    y = rng.binomial(1, probability)
    learned = fit_behavior(c0, y, features, "shared", penalty=.01, shrink=.03)
    equal = fit_behavior(c0, y, features, "equal", penalty=.01, shrink=.03)
    shrunk = fit_behavior(c0, y, features, "shared", penalty=.01, shrink=5.)
    independent = fit_behavior(c0, y, features, "independent", penalty=.01, shrink=.03)
    bias = fit_behavior(c0, y, None, "bias", penalty=0., shrink=0.)
    assert learned.modality_weights.sum() == pytest.approx(1.0)
    assert learned.modality_weights.argmax() == 1
    assert np.allclose(equal.modality_weights, np.full(3, 1 / 3))
    assert (np.linalg.norm(shrunk.modality_weights - equal.modality_weights)
            < np.linalg.norm(learned.modality_weights - equal.modality_weights))
    assert learned.train_nll < equal.train_nll < bias.train_nll
    assert independent.indicator_coefficients.shape == (3, 2)
    prediction = learned.predict(c0, features)
    assert np.any(prediction > c0) and np.any(prediction < c0)
    assert np.allclose(bias.predict(c0), y.mean(), atol=1e-8)


def test_behavior_single_channel_constant_scale_and_missing_validation():
    c0 = [.6, .7, .8, .5, .65, .7, .76, .82]
    y = [0, 1, 1, 0, 0, 1, 0, 1]
    features = np.column_stack((np.arange(8), np.ones(8)))[:, None, :]
    fit = fit_behavior(c0, y, features, "shared", penalty=.1, shrink=.1)
    assert fit.receipt()["feature_mean"] == [[3.5, 1.0]]
    assert fit.feature_scale[0, 1] == 1
    assert fit.modality_weights.tolist() == [1.0]
    broken = features.astype(float).copy()
    broken[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        fit.predict(c0, broken)
