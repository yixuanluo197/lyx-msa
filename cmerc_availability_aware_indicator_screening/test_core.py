"""Regressions for behavior semantics, observation masks and formal supervision gate."""

import numpy as np
import pytest
from scipy.special import expit, logit

from cmerc_behavior_indicator_screening.assets import _metric_row
from cmerc_behavioral_reliability_calibration.data import behavior

from .core import (build_availability, masked_standardize, require_formal_ready,
                   routed_predict, summarize)


KEYS = [("d1", "u1", 0), ("d2", "u2", 0)]


def row(condition="mild", key=KEYS[0], **changes):
    value = {"seed": 1, "dialogue_id": key[0], "utterance_id": key[1],
             "source_utterance_index": key[2], "condition": condition,
             "role": "primary", "k": 1, "c0": .8, "r0": 1,
             "js": .1, "drop": .2, "mu": 0., "delta": .2}
    value.update(changes)
    return value


def test_nonflipping_support_drop_is_not_mu():
    p, q = np.array([.8, .15, .05]), np.array([.6, .25, .15])
    physical = _metric_row(p, q, 0)
    reduced = behavior([physical], .8)
    assert reduced["drop"] == pytest.approx(.2)
    assert reduced["mu"] == 0
    assert not physical["flip"] and physical["js"] > 0


def test_absolute_delta_follows_signed_condition_and_modality_reduction():
    p = np.array([.8, .2])
    physical = [_metric_row(p, np.array([.9, .1]), 0),
                _metric_row(p, np.array([.7, .3]), 0)]
    reduced = behavior(physical, .8)
    assert abs(reduced["delta"]) == pytest.approx(0, abs=1e-15)
    values, mask, meta = build_availability([
        row("pitch_p1", delta=.2, k=10), row("pitch_m1", delta=-.2, k=1),
        row("pitch_p2", delta=.9, role="auxiliary")], KEYS, 1)
    assert values[0, 8] == 0 and values[0, 9] == 0
    assert np.all(mask[0, 5:10]) and not mask[:, :5].any()
    assert meta[0]["conditions"]["audio"] == ["pitch_m1", "pitch_p1"]
    assert meta[0]["available_modalities"] == ["audio"]
    assert np.isnan(values[1]).all() and not mask[1].any()


def test_canonical_order_and_actual_zero_are_preserved():
    values, mask, meta = build_availability([row(key=KEYS[1], js=0)], KEYS, 1)
    assert np.isnan(values[0]).all() and mask[1, 0] and values[1, 0] == 0
    assert [entry["key"] for entry in meta] == KEYS
    assert meta[0]["available_modalities"] == []


@pytest.mark.parametrize("rows,keys", [
    ([row(e1=.7)], KEYS), ([row(e1_calibrated=.7)], KEYS),
    ([row(), row()], KEYS), ([row(), row("pitch_p1", c0=.9)], KEYS),
    ([row(js=np.nan)], KEYS), ([row(k=0)], KEYS),
    ([row(role="auxiliary")], KEYS), ([row()], [KEYS[1]]),
    ([], [KEYS[0], KEYS[0]])])
def test_invalid_behavior_or_source_is_rejected(rows, keys):
    with pytest.raises(ValueError):
        build_availability(rows, keys, 1)


def test_other_seed_and_auxiliary_strength_do_not_supply_primary_observation():
    values, mask, _ = build_availability([
        row(seed=2), row("strong", role="auxiliary")], KEYS, 1)
    assert not mask.any() and np.isnan(values).all()


def test_train_observations_only_and_unobserved_training_feature_inactive():
    train = np.array([[1., np.nan, 0.], [3., np.nan, np.nan], [999., np.nan, 0.]])
    train_mask = np.array([[True, False, True], [True, False, False], [False, False, True]])
    held = np.array([[4., 1000., 1.], [np.nan, 2000., np.nan]])
    held_mask = np.array([[True, True, True], [False, True, False]])
    z, active, params = masked_standardize(train, train_mask, held, held_mask)
    assert params == {"mean": [2., None, 0.], "scale": [1., None, 1.],
                      "observed_count": [2, 0, 2], "active_features": [True, False, True]}
    np.testing.assert_array_equal(active, [[True, False, True], [False, False, False]])
    assert z[0, 0] == 2 and z[0, 2] == 1
    assert np.isnan(z[:, 1]).all() and np.isnan(z[1]).all()


def test_routing_uses_only_masked_observations_and_falls_back_exactly():
    c0 = np.array([.8, .3, 0., 1.])
    z = np.array([[2., np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]])
    mask = np.isfinite(z)
    out = routed_predict(c0, z, mask, .1, np.array([.2, 999.]), np.array([True, False, False, False]))
    assert out[0] == pytest.approx(expit(logit(.8) + .1 + .4))
    np.testing.assert_array_equal(out[1:], c0[1:])


def test_bias_only_routes_on_explicit_modality_union():
    c0 = np.array([.4, .6])
    out = routed_predict(c0, np.empty((2, 0)), np.empty((2, 0), bool), .2,
                         np.empty(0), np.array([True, False]))
    assert out[0] == pytest.approx(expit(logit(.4) + .2))
    assert out[1] == c0[1]


@pytest.mark.parametrize("change", ["nonfinite_observed", "invalid_route", "bad_weight", "bad_mask"])
def test_prediction_rejects_invalid_inputs(change):
    z, mask, weights, route = np.array([[0.]]), np.array([[True]]), np.array([.2]), np.array([True])
    if change == "nonfinite_observed": z[0, 0] = np.nan
    if change == "invalid_route": route[0] = False
    if change == "bad_weight": weights[0] = np.nan
    if change == "bad_mask": mask = mask.astype(int)
    with pytest.raises(ValueError): routed_predict(np.array([.5]), z, mask, 0., weights, route)


def test_summary_counts_signed_and_near_zero_values():
    result = summarize([-1., 0., 1e-12, 1.])
    assert result["n"] == 4 and result["negative_count"] == 1 and result["near_zero_count"] == 2
    assert result["std"] == pytest.approx(np.std([-1., 0., 1e-12, 1.]))


@pytest.mark.parametrize("values", [[], [np.nan], [[1, 2]]])
def test_summary_rejects_absent_or_nonfinite_values(values):
    with pytest.raises(ValueError): summarize(values)


@pytest.mark.parametrize("count,complete,definitions", [(0, True, True), (1, False, True),
    (1, True, False), (-1, True, True), (True, True, True)])
def test_formal_fitting_gate(count, complete, definitions):
    with pytest.raises(ValueError): require_formal_ready(count, complete, definitions)


def test_verified_nonempty_formal_gate_returns_no_fit():
    assert require_formal_ready(1, True, True) is None
