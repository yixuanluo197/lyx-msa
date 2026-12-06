from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.special import expit

from .cv import (
    CANDIDATE_C, INNER_FOLDS, METHODS, OUTER_FOLDS, build_folds, fit_logistic,
    nested_oof, reliability_bins, risk_coverage, weighted_metrics,
)


def fixture_rows():
    rows = []
    for seed in (20261203, 20261204):
        for group in range(10):
            for i in range(4):
                rows.append({
                    "seed": seed, "dialogue_id": f"d{group}", "condition": "mild",
                    "confidence": 0.4 + 0.03 * i + 0.012 * group,
                    "js": 0.001 + 0.0001 * (group + 1) * (i + 1),
                    "drop": (i - 1.5) * 0.02,
                    "correct": (group + i + seed) % 2, "weight": 0.5,
                })
    return rows


def test_shared_fold_plan_is_label_blind_and_stable_under_row_reorder():
    rows = fixture_rows()
    reversed_rows = [dict(row, correct=1 - row["correct"]) for row in reversed(rows)]
    plan = build_folds(rows)
    assert plan == build_folds(reversed_rows)
    assert set(plan.outer.values()) == set(range(OUTER_FOLDS))
    for outer_fold, membership in enumerate(plan.inner):
        assert set(membership.values()) == set(range(INNER_FOLDS))
        assert set(membership) == {group for group, fold in plan.outer.items() if fold != outer_fold}
    published = json.dumps(plan.receipt())
    assert '"d0"' not in published


def test_nested_oof_is_replayable_and_auxiliary_labels_never_fit():
    rows = fixture_rows()
    plan = build_folds(rows)
    fit = [row for row in rows if row["seed"] == 20261203]
    auxiliary = [dict(row, condition="strong", js=row["js"] * 4) for row in fit]
    scored = fit + auxiliary
    predictions, parameters = nested_oof(fit, scored, plan)
    replacements = [dict(row, correct=1 - row["correct"]) for row in auxiliary]
    changed_predictions, changed_parameters = nested_oof(fit, fit + replacements, plan)
    assert parameters == changed_parameters
    assert len(parameters) == len(METHODS) * OUTER_FOLDS
    assert set(predictions) == {"raw", *METHODS}
    np.testing.assert_array_equal(predictions["raw"], [row["confidence"] for row in scored])
    for key, values in predictions.items():
        np.testing.assert_array_equal(values, changed_predictions[key])
        assert np.all(values >= 0) and np.all(values <= 1)
    for record in parameters:
        groups = plan.outer
        use = [i for i, row in enumerate(scored) if groups[row["dialogue_id"]] == record["outer_fold"]]
        x = np.array([[scored[i][name] for name in record["features"]] for i in use])
        q = expit((x - record["mean"]) / record["scale"] @ np.array(record["coef"]) + record["intercept"])
        np.testing.assert_allclose(q, predictions[record["method"]][use], rtol=0, atol=1e-15)
        assert record["C"] in CANDIDATE_C


def test_held_dialogue_does_not_change_training_standardization_or_c():
    rows = fixture_rows()
    plan = build_folds(rows)
    fit = [row for row in rows if row["seed"] == 20261203]
    changed = deepcopy(fit)
    for row in changed:
        if plan.outer[row["dialogue_id"]] == 0:
            row["js"] += 10
            row["correct"] = 1 - row["correct"]
    _, original = nested_oof(fit, fit, plan)
    _, updated = nested_oof(changed, changed, plan)
    assert [p for p in original if p["outer_fold"] == 0] == [p for p in updated if p["outer_fold"] == 0]


def test_weighted_metrics_agree_with_closed_form_and_tie_grouped_ranking():
    y, p, w = [1, 0, 1, 0], [0.8, 0.8, 0.1, 0.1], [2, 1, 1, 2]
    scored = weighted_metrics(y, p, w)
    assert scored["brier"] == pytest.approx((2 * 0.04 + 0.64 + 0.81 + 2 * 0.01) / 6)
    assert scored["nll"] == pytest.approx(-(2*np.log(0.8) + np.log(0.2) + np.log(0.1) + 2*np.log(0.9)) / 6)
    assert scored["ece"] == pytest.approx((abs(0.8 - 2/3) + abs(0.1 - 1/3)) / 2)
    assert scored["auroc"] == pytest.approx(2/3)
    assert scored["auprc"] == pytest.approx(2/3 * 2/3 + 1/3 * 0.5)
    cov, risk = risk_coverage(y, p, w)
    np.testing.assert_allclose(cov, [0, 0.5, 1])
    np.testing.assert_allclose(risk, [0, 1/3, 0.5])
    assert scored["aurc"] == pytest.approx((1/3 + 0.5) / 2)
    assert scored == pytest.approx(weighted_metrics(y[::-1], p[::-1], w[::-1]))
    bins = reliability_bins(y, p, w)
    assert len(bins) == 15 and sum(b["weight"] > 0 for b in bins) == 2


def test_single_class_fitting_fails_and_constant_coordinates_are_valid():
    x = np.full((5, 2), 0.7)
    with pytest.raises(ValueError, match="both correct and incorrect"):
        fit_logistic(x, np.zeros(5), np.ones(5), 1.0)
    fit = fit_logistic(x, np.r_[1, 1, 0, 0, 0], np.ones(5), 1.0)
    np.testing.assert_allclose(fit.scale, [1.0, 1.0])
    np.testing.assert_allclose(fit.predict(x), np.repeat(0.4, 5), atol=1e-10)
