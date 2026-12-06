import numpy as np
import pytest
from scipy.special import expit, logit

from .six_weight import FEATURES, fit, nested_lodo


def example():
    rng = np.random.default_rng(132)
    x = rng.normal(size=(384, 6))
    c0 = rng.uniform(.35, .85, len(x))
    y = rng.binomial(1, expit(logit(c0) + 1.4 * x[:, 0] - 1.4 * x[:, 1]))
    return c0, y, x, np.repeat([f"d{i}" for i in range(8)], 48)


def test_six_coefficients_learn_signed_adjustments_and_brier_value():
    c0, y, x, _ = example()
    model = fit(c0, y, x, .01)
    prediction = model.predict(c0, x)
    assert len(model.coefficients) == len(FEATURES) == 6
    assert model.coefficients[0] > 0 and model.coefficients[1] < 0
    assert np.any(prediction > c0) and np.any(prediction < c0)
    assert model.training_brier == pytest.approx(np.mean((prediction - y) ** 2))
    assert model.training_brier < np.mean((c0 - y) ** 2)
    assert "modality_weights" not in model.receipt()


def test_constant_confidence_bias_matches_brier_optimum():
    c0 = np.full(10, .69)
    y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    x = np.empty((len(y), 0))
    model = fit(c0, y, x, 0.)
    assert model.intercept == pytest.approx(logit(.6) - logit(.69))
    np.testing.assert_allclose(model.predict(c0, x), .6)


def test_held_dialogue_cannot_change_its_scaler_or_penalty():
    c0, y, x, groups = example()
    held = groups == "d0"
    oof, fits = nested_lodo(c0, y, x, groups, (.03, .1))
    artifact = next(row for row in fits if row["held_dialogue"] == "d0")
    y2, x2 = y.copy(), x.copy()
    y2[held] = 1 - y2[held]
    x2[held] += 5.
    changed, new_fits = nested_lodo(c0, y2, x2, groups, (.03, .1))
    new_artifact = next(row for row in new_fits if row["held_dialogue"] == "d0")
    assert artifact == new_artifact
    assert artifact["feature_mean"] == pytest.approx(x[~held].mean(axis=0))
    assert len(artifact["inner_held_dialogues_sha256"]) == 3
    assert set(artifact["inner_brier"]) == {"0.03", "0.1"}
    assert np.isfinite(oof).all() and np.isfinite(changed).all()


def test_bias_lodo_does_not_fit_a_scaler_or_l2():
    c0, y, x, groups = example()
    prediction, receipts = nested_lodo(c0, y, x[:, :0], groups, ())
    assert np.isfinite(prediction).all()
    assert len(receipts) == 8
    assert all(row["coefficients"] == row["feature_mean"] == []
               and row["l2_penalty"] == 0 and row["inner_brier"] == {} for row in receipts)


def test_missing_values_are_rejected():
    c0, y, x, _ = example()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        fit(c0, y, x, .01)
