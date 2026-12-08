"""Synthetic boundaries, optimization and leakage tests; no dataset/Test reads."""

import json

import numpy as np
import pytest

from cmerc_piecewise_bidirectional_calibration import fit as module
from cmerc_availability_aware_exploratory.fit import prepare_folds as logit_folds


def sample():
    groups = np.repeat(np.array(["a", "b", "c", "d", "e"]), 4)
    c0 = np.tile([.25, .55, .75, .9], 5)
    y = np.tile([0, 0, 1, 1], 5)
    x = np.column_stack([np.tile([-2., -1., 1., 2.], 5), np.linspace(-.5, .5, 20)])
    mask = np.ones(x.shape, dtype=bool)
    mask[::4, 1] = False
    x[~mask] = np.nan
    return c0, y, x, mask, groups


def test_formula_boundaries_and_no_logit_of_c0():
    c = np.array([0., .2, .8, 1.])
    assert np.array_equal(module.transform(c, 0.), c)
    assert np.array_equal(module.transform(c, -np.inf), np.zeros(4))
    assert np.array_equal(module.transform(c, np.inf), np.ones(4))
    assert np.all(module.transform(c, -1.) <= c)
    assert np.all(module.transform(c, 1.) >= c)
    assert module.transform(0., 1.) > 0  # A logit(C0) model would pin this at zero.
    assert module.transform(1., -1.) < 1


def test_piecewise_continuous_with_different_one_sided_derivatives():
    c = .8
    step = 1e-7
    left = (module.transform(c, 0.) - module.transform(c, -step)) / step
    right = (module.transform(c, step) - module.transform(c, 0.)) / step
    assert left == pytest.approx(c / 2, abs=1e-8)
    assert right == pytest.approx((1-c) / 2, abs=1e-8)
    assert left != pytest.approx(right)
    assert module._slope(np.array([c]), np.array([0.]), "left")[0] == c/2
    assert module._slope(np.array([c]), np.array([0.]), "right")[0] == (1-c)/2


@pytest.mark.parametrize("c,t", [(-.1, 0.), (1.1, 0.), (np.nan, 0.), (.5, np.nan)])
def test_formula_rejects_invalid_probabilities_or_nan(c, t):
    with pytest.raises(ValueError):
        module.transform(c, t)


def test_analytic_gradient_matches_finite_difference_away_from_kinks():
    c = np.array([.2, .5, .8, .9])
    y = np.array([0., 1., 0., 1.])
    z = np.array([[-1., .3], [.7, -1.], [2., 1.], [.4, -.5]])
    params = np.array([.2, .4, -.3])
    _, derivative = module._objective(params, c, y, z, .1)
    finite = []
    for j in range(len(params)):
        delta = np.zeros(len(params)); delta[j] = 1e-6
        finite.append((module._objective(params+delta, c, y, z, .1)[0]
                       - module._objective(params-delta, c, y, z, .1)[0]) / 2e-6)
    assert np.allclose(derivative, finite, rtol=0, atol=1e-8)


def test_exact_bias_solution_is_no_worse_than_dense_grid():
    c = np.array([.25, .55, .75, .9])
    y = np.array([0., 0., 1., 1.])
    alpha = module._bias_alpha(c, y)
    actual = np.mean((module.transform(c, -alpha)-y)**2)
    grid = np.linspace(-10., 10., 10001)
    grid_loss = np.mean((module.transform(c[:, None], grid[None, :])-y[:, None])**2, axis=0)
    assert actual <= grid_loss.min()+1e-12


def test_identity_kink_is_explicit_optimum_for_calibrated_constant_features():
    c = np.r_[np.repeat(.2, 5), np.repeat(.8, 5)]
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    x = np.ones((10, 2))*.1
    model = module.fit(c, y, x, np.ones(x.shape, dtype=bool), .1)
    assert model.alpha == 0.
    assert np.array_equal(model.coefficients, np.zeros(2))
    assert np.array_equal(model.predict(c, x, np.ones(x.shape, dtype=bool)), c)


def test_fit_does_not_worsen_identity_or_matched_bias_training_objective():
    c, y, x, mask, _ = sample()
    model = module.fit(c, y, x, mask, .03)
    bias = module.fit(c, y, np.empty((len(c), 0)), np.empty((len(c), 0), dtype=bool), 0., route=np.ones(len(c), dtype=bool))
    assert model.training_objective <= np.mean((c-y)**2)+1e-10
    assert model.training_objective <= bias.training_brier+1e-10
    assert model.receipt()["beta"] == 1
    assert "intercept" not in model.receipt()
    json.dumps(model.receipt(), allow_nan=False)


def test_missing_nan_genuine_zero_and_exact_fallback():
    c, y, x, mask, _ = sample()
    mask[0, :] = False; x[0, :] = np.nan
    x[1, 0] = 0.
    model = module.fit(c, y, x, mask, .1)
    changed = c.copy(); changed[0] = 0.
    assert model.predict(changed, x, mask)[0] == 0.
    changed[0] = 1.
    assert model.predict(changed, x, mask)[0] == 1.
    assert model.standardization["observed_count"][0] == int(mask[:, 0].sum())
    assert model.standardization["mean"][0] == pytest.approx(x[mask[:, 0], 0].mean())


def test_absent_training_column_is_inactive_and_frozen_receipt_replays():
    c, y, x, mask, _ = sample()
    x[:, 1] = np.nan; mask[:, 1] = False
    model = module.fit(c, y, x, mask, .1)
    assert model.standardization["mean"][1] is None
    assert model.coefficients[1] == 0.
    loaded = module.PiecewiseFit.from_receipt(json.loads(json.dumps(model.receipt(), allow_nan=False)))
    held = x.copy(); held[:, 1] = 1e12
    held_mask = mask.copy(); held_mask[:, 1] = True
    assert np.array_equal(model.predict(c, x, mask), loaded.predict(c, held, held_mask))


def test_plan_matches_historical_groups_without_a_logit_offset():
    c, y, _, _, groups = sample()
    piece = module.prepare_folds(c, y, groups)
    old = logit_folds(c, y, groups)
    assert piece.receipt() == old.receipt()
    assert not hasattr(piece, "offset")


def test_nested_folds_and_exact_missing_fallback():
    c, y, x, mask, groups = sample()
    mask[::4, :] = False; x[~mask] = np.nan
    p, records = module.nested_oof(c, y, x, mask, groups, (.03, .1))
    assert np.array_equal(p[::4], c[::4])
    assert len(records) == len(np.unique(groups))
    assert all(r["status"] == module.STATUS and len(r["inner_brier"]) == 2 for r in records)
    assert all("held_dialogue" not in r for r in records)
    json.dumps(records, allow_nan=False)


def test_outer_held_labels_and_features_do_not_change_held_fit_parameters():
    c, y, x, mask, groups = sample()
    first, records = module.nested_oof(c, y, x, mask, groups, (.1,))
    held = groups == "a"
    changed_y = y.copy(); changed_y[held] = 1-y[held]
    # Leave held features unchanged when testing predictions; mutate them separately below.
    second, changed = module.nested_oof(c, changed_y, x, mask, groups, (.1,))
    assert np.array_equal(first[held], second[held])
    assert records[0]["coefficients"] == changed[0]["coefficients"]
    changed_x = x.copy(); changed_x[held & mask[:, 0], 0] = 1e6
    _, shifted = module.nested_oof(c, y, changed_x, mask, groups, (.1,))
    assert records[0]["feature_mean"] == shifted[0]["feature_mean"]
    assert records[0]["feature_scale"] == shifted[0]["feature_scale"]
    assert records[0]["alpha"] == shifted[0]["alpha"]


def test_full_penalty_selection_uses_only_three_dialogue_folds():
    c, y, x, mask, groups = sample()
    penalty, receipt = module.select_full_penalty(c, y, x, mask, groups, (.03, .1))
    assert penalty in (.03, .1)
    assert len(receipt["folds"]) == 3
    assert receipt["selection"] == "3_fold_dialogue_on_full_validation"
    assert all(row["held_dialogues_sha256"] != row["training_dialogues_sha256"] for row in receipt["folds"])


def test_class_deficiency_and_invalid_masks_stop_without_protocol_change():
    c, y, x, mask, groups = sample()
    with pytest.raises(module.NotEstimable, match="both Clean"):
        module.fit(c, np.ones(len(c)), x, mask, .1)
    with pytest.raises(ValueError, match="NaN missing"):
        wrong = x.copy(); wrong[~mask] = 0.
        module.fit(c, y, wrong, mask, .1)
    with pytest.raises(ValueError, match="Piecewise fold plan"):
        module.nested_oof(c, y, x, mask, groups, (.1,), plan=logit_folds(c, y, groups))
