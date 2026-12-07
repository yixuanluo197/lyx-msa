"""Leakage, objective and availability regressions using synthetic data only."""

import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cmerc_availability_aware_exploratory import fit as module


def example(n_groups=6):
    groups = np.repeat([f"d{i}" for i in range(n_groups)], 4)
    labels = np.tile([0, 1, 0, 1], n_groups).astype(float)
    confidence = np.tile([.65, .55, .75, .7], n_groups)
    values = np.c_[labels + np.arange(len(labels)) / 100., np.sin(np.arange(len(labels)))]
    observed = np.ones(values.shape, dtype=bool)
    return confidence, labels, values, observed, groups


def test_analytic_brier_gradient_matches_finite_difference():
    offset = np.array([-.2, .1, 1.3, -.8])
    labels = np.array([0., 1., 1., 0.])
    design = np.array([[0., -1.], [1., 0.], [0., 2.], [-2., .5]])
    params = np.array([.2, -.3, .4])
    _, gradient = module._objective(params, offset, labels, design, .03)
    numerical = []
    for j in range(len(params)):
        step = np.eye(len(params))[j] * 1e-6
        numerical.append((module._objective(params + step, offset, labels, design, .03)[0]
                          - module._objective(params - step, offset, labels, design, .03)[0]) / 2e-6)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-9)


def test_missing_values_are_not_used_as_zero_observations():
    c0, labels, values, observed, _ = example()
    observed[::2, 1] = False
    values[~observed] = np.nan
    model = module.fit(c0, labels, values, observed, .1)
    assert model.standardization["observed_count"] == [len(labels), len(labels) // 2]
    assert model.standardization["mean"][1] == pytest.approx(values[observed[:, 1], 1].mean())
    fake = values.copy()
    fake[~observed] = 0.
    with pytest.raises(ValueError, match="NaN missing"):
        module.fit(c0, labels, fake, observed, .1)


def test_observed_zero_remains_an_observation():
    c0, labels, _, _, _ = example()
    values = np.zeros((len(c0), 1))
    model = module.fit(c0, labels, values, np.ones_like(values, dtype=bool), .1)
    assert model.standardization["observed_count"] == [len(c0)]
    assert model.standardization["active_features"] == [True]
    assert model.coefficients.tolist() == [0.]


def test_constant_decimal_is_standardized_to_exact_zero():
    c0, labels, _, _, _ = example(5)
    values = np.full((len(c0), 1), .1)
    model = module.fit(c0, labels, values, np.ones_like(values, dtype=bool), .03)
    assert model.standardization["mean"] == [.1]
    assert model.standardization["scale"] == [1.]
    assert model.standardization["constant_features"] == [True]
    assert model.coefficients.tolist() == [0.]


def test_unrouted_rows_do_not_affect_loss_and_fallback_is_exact():
    c0, labels, values, observed, _ = example()
    observed[-2:] = False
    values[-2:] = np.nan
    c0[-2:] = [0., 1.]
    route = observed.any(axis=1)
    a = module.fit(c0, labels, values, observed, .03)
    changed = labels.copy()
    changed[~route] = 1 - changed[~route]
    b = module.fit(c0, changed, values, observed, .03)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    assert a.intercept == b.intercept
    scores = a.predict(c0, values, observed)
    np.testing.assert_array_equal(scores[~route], c0[~route])
    assert a.training_routed_rows == len(c0) - 2


def test_routed_endpoints_match_clipped_objective():
    c0 = np.array([0., 1., .6, .8])
    labels = np.array([1., 0., 1., 0.])
    x = np.empty((4, 0))
    mask = np.empty((4, 0), dtype=bool)
    route = np.ones(4, dtype=bool)
    model = module.fit(c0, labels, x, mask, 0., route=route)
    scores = model.predict(c0, x, mask, route=route)
    assert np.isfinite(scores).all()
    assert np.mean((scores - labels) ** 2) == pytest.approx(model.training_brier, abs=1e-14)


def test_bias_requires_same_explicit_route():
    c0, labels, _, _, _ = example()
    x, observed = np.empty((len(c0), 0)), np.empty((len(c0), 0), dtype=bool)
    with pytest.raises(ValueError, match="explicit"):
        module.fit(c0, labels, x, observed, 0.)
    route = np.ones(len(c0), dtype=bool)
    route[-2:] = False
    model = module.fit(c0, labels, x, observed, 0., route=route)
    scores = model.predict(c0, x, observed, route=route)
    np.testing.assert_array_equal(scores[~route], c0[~route])
    assert model.training_routed_rows == len(c0) - 2


def test_same_plan_has_disjoint_lodo_and_inner_dialogues():
    c0, labels, _, _, groups = example()
    plan = module.prepare_folds(c0, labels, groups)
    assert len(plan.folds) == len(np.unique(groups))
    covered = []
    for fold in plan.folds:
        covered.extend(fold.outer.held.tolist())
        assert len(set(groups[fold.outer.held])) == 1
        assert not set(groups[fold.outer.train]) & set(groups[fold.outer.held])
        inner_covered = []
        for split in fold.inner:
            inner_covered.extend(split.held.tolist())
            assert not set(groups[split.train]) & set(groups[split.held])
            assert set(split.train) | set(split.held) == set(fold.outer.train)
        assert sorted(inner_covered) == sorted(fold.outer.train.tolist())
    assert sorted(covered) == list(range(len(c0)))
    serialized = json.dumps(plan.receipt())
    assert all(json.dumps(str(group)) not in serialized for group in np.unique(groups))


def test_outer_held_labels_cannot_change_own_fold_fit_or_prediction():
    c0, labels, values, observed, groups = example()
    a, records_a = module.nested_oof(c0, labels, values, observed, groups, (.03, .1))
    changed = labels.copy()
    first = groups == "d0"
    changed[first] = 1 - changed[first]
    b, records_b = module.nested_oof(c0, changed, values, observed, groups, (.03, .1))
    np.testing.assert_array_equal(a[first], b[first])
    assert records_a[0] == records_b[0]


def test_held_values_do_not_leak_into_scaler_or_hyperparameter_selection():
    c0, labels, values, observed, groups = example()
    plan = module.prepare_folds(c0, labels, groups)
    _, a = module.nested_oof(c0, labels, values, observed, groups, (.03, .1), plan=plan)
    changed = values.copy()
    changed[groups == "d0"] += 10000
    _, b = module.nested_oof(c0, labels, changed, observed, groups, (.03, .1), plan=plan)
    assert a[0] == b[0]


def test_feature_with_no_training_observations_remains_inactive():
    c0, labels, values, observed, groups = example()
    observed[:, 1] = groups == "d0"
    values[~observed] = np.nan
    scores, records = module.nested_oof(c0, labels, values, observed, groups, (.03,))
    record = records[0]
    assert record["feature_mean"][1] is None
    assert record["feature_scale"][1] is None
    assert record["observed_count"][1] == 0
    assert record["active_features"][1] is False
    assert record["coefficients"][1] == 0.
    assert np.isfinite(scores).all()


def test_shared_plan_and_cached_bias_reused_across_different_features():
    c0, labels, values, observed, groups = example()
    plan = module.prepare_folds(c0, labels, groups)
    _, a = module.nested_oof(c0, labels, values[:, :1], observed[:, :1], groups, (.03,), plan=plan)
    count = len(plan.bias_cache)
    _, b = module.nested_oof(c0, labels, values[:, 1:], observed[:, 1:], groups, (.03,), plan=plan)
    assert len(plan.bias_cache) == count
    assert [r["held_dialogue_sha256"] for r in a] == [r["held_dialogue_sha256"] for r in b]
    assert [r["inner_held_dialogues_sha256"] for r in a] == [r["inner_held_dialogues_sha256"] for r in b]


def test_mismatched_plan_is_rejected():
    c0, labels, values, observed, groups = example()
    plan = module.prepare_folds(c0, labels, groups)
    with pytest.raises(ValueError, match="Shared fold plan differs"):
        module.nested_oof(c0 + .01, labels, values, observed, groups, (.03,), plan=plan)


@pytest.mark.parametrize("labels", [[1., 1., 1., 1.], [0., 0., 0., 0.]])
def test_routed_single_class_training_is_not_estimable(labels):
    x = np.arange(4.)[:, None]
    with pytest.raises(module.NotEstimable, match="both Clean"):
        module.fit(np.full(4, .6), labels, x, np.ones_like(x, dtype=bool), .1)


def test_inner_without_routed_validation_is_not_silently_dropped():
    c0, labels, values, observed, groups = example()
    observed[:] = np.isin(groups, ["d0", "d1", "d2"])[:, None]
    values[~observed] = np.nan
    with pytest.raises(module.NotEstimable, match="no routed validation"):
        module.nested_oof(c0, labels, values, observed, groups, (.03,))


def test_routed_training_class_deficiency_marks_whole_method():
    c0, labels, values, observed, groups = example()
    observed[:] = ((labels == 1) | (groups == "d0"))[:, None]
    values[~observed] = np.nan
    with pytest.raises(module.NotEstimable, match="lacks both"):
        module.nested_oof(c0, labels, values, observed, groups, (.03,))


def test_optimizer_failure_is_explicit(monkeypatch):
    c0, labels, values, observed, _ = example()
    monkeypatch.setattr(module, "minimize", lambda *a, **kw: SimpleNamespace(success=False))
    with pytest.raises(module.NotEstimable, match="optimizer failed"):
        module.fit(c0, labels, values, observed, .03)


def test_bias_and_feature_fits_use_matching_routes_in_nested_validation():
    c0, labels, values, observed, groups = example()
    observed[3::4] = False
    values[~observed] = np.nan
    route = observed.any(axis=1)
    plan = module.prepare_folds(c0, labels, groups)
    scores, features = module.nested_oof(c0, labels, values, observed, groups, (.03,), plan=plan)
    bias, controls = module.nested_oof(c0, labels, np.empty((len(c0), 0)),
                                     np.empty((len(c0), 0), dtype=bool), groups,
                                     (0.,), route=route, plan=plan)
    assert [r["training_routed_rows"] for r in features] == [r["training_routed_rows"] for r in controls]
    assert [r["route_sha256"] for r in features] == [r["route_sha256"] for r in controls]
    np.testing.assert_array_equal(scores[~route], c0[~route])
    np.testing.assert_array_equal(bias[~route], c0[~route])


@pytest.mark.parametrize("bad", [-.1, float("nan"), float("inf")])
def test_invalid_penalties_rejected(bad):
    c0, labels, values, observed, _ = example()
    with pytest.raises(ValueError, match="L2"):
        module.fit(c0, labels, values, observed, bad)


def test_fit_api_does_not_accept_e1_or_nonbinary_targets():
    assert "e1" not in inspect.signature(module.fit).parameters
    assert "e1" not in inspect.signature(module.nested_oof).parameters
    c0, labels, values, observed, _ = example()
    labels[0] = .5
    with pytest.raises(ValueError, match="binary correctness"):
        module.fit(c0, labels, values, observed, .03)


def test_receipts_are_json_safe_and_status_is_exploratory():
    c0, labels, values, observed, groups = example(4)
    _, records = module.nested_oof(c0, labels, values, observed, groups, (.03,))
    json.dumps(records, allow_nan=False)
    assert all(row["status"] == module.STATUS for row in records)
    assert all("held_dialogue" not in row for row in records)
    assert all(row["training_objective"] >= row["training_brier"] for row in records)
