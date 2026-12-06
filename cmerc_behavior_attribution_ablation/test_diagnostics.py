"""Tests of aggregate attribution diagnostics and train-only transformations."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cmerc_behavior_indicator_screening.cv import digest_groups
from cmerc_behavioral_reliability_calibration.models import _normalized, _raw_lambda
from cmerc_behavioral_reliability_calibration.six_weight import FEATURES

from .diagnostics import diagnostics


def example():
    n = 12
    delta = np.array([0., -1e-12, -.2, .3, .15, -.1, .05, .07, -.3, .08, .12, .1])
    y = np.tile([0, 1], 6)
    features = np.column_stack((y, 1 - y, np.arange(n) / n,
                                np.arange(n)[::-1] / n, np.zeros(n), y))
    c = SimpleNamespace(keys=tuple((f"private_dialogue_{i // 3}", f"private_utterance_{i}", i) for i in range(n)),
                        confidence=np.linspace(.4, .9, n), correct=y, features=features,
                        instability=np.column_stack((np.zeros(n), delta)))
    folds = []
    for i in range(4):
        mask = np.arange(n) // 3 == i
        folds.append({"dataset": "IEMOCAP", "seed": 1, "method": "six", "cohort": "common",
                      "fold": i, "held_dialogue_sha256": digest_groups([f"private_dialogue_{i}"]),
                      "feature_names": list(FEATURES), "feature_mean": [.5] * 6,
                      "feature_scale": [1.] * 6, "coefficients": [1., 1., 1., 1., 1., 1.]})
        for absolute in (False, True):
            raw = _raw_lambda(*c.instability.T, absolute)
            folds.append({"dataset": "IEMOCAP", "seed": 1, "method": f"lambda_{absolute}", "cohort": "common",
                          "fold": i, "held_dialogue_sha256": digest_groups([f"private_dialogue_{i}"]),
                          "feature_names": ["lambda_absolute" if absolute else "lambda_signed"],
                          "absolute_delta": absolute, "lambda_min": raw[~mask].min(),
                          "lambda_max": raw[~mask].max(), "slope": -float(i + 1)})
    return c, folds


def test_associations_and_aggregate_privacy():
    c, folds = example()
    result = diagnostics("IEMOCAP", 1, c, [], folds)
    association = {row["feature"]: row for row in result["FEATURE_ASSOCIATION"]}
    assert association["js_text"]["pearson_clean_correct"] == pytest.approx(1.)
    assert association["d_text"]["pearson_clean_correct"] == pytest.approx(-1.)
    assert association["js_text"]["partial_pearson_controlling_logit_c0"] == pytest.approx(1.)
    assert association["js_visual"]["pearson_clean_correct"] is None
    assert association["mu"]["association_status"] == "constant_feature"
    exported = json.dumps(result, allow_nan=False)
    assert "private_dialogue" not in exported and "private_utterance" not in exported
    assert "PENDING_HUMAN_REVIEW" in exported


def test_lambda_definition_near_zero_and_train_only_minmax():
    c, folds = example()
    result = diagnostics("IEMOCAP", 1, c, [], folds)["CALIDIST_COMPONENTS"]
    for absolute, name in ((False, "lambda_signed"), (True, "lambda_absolute")):
        raw = _raw_lambda(*c.instability.T, absolute)
        global_row = next(row for row in result if row["feature"] == name and
                          row["record_type"] == "raw_lambda_distribution")
        assert global_row["maximum"] == raw.max()
        assert global_row["minimum"] == raw.min()
        held = np.arange(12) < 3
        scaled = _normalized(raw[held], raw[~held].min(), raw[~held].max())
        row = next(row for row in result if row["feature"] == name and row.get("fold") == 0 and
                   row.get("normalization_stage") == "held_minmax_before_clip")
        assert row["maximum"] == scaled.max()
        assert row["outside_training_range_fraction"] == pytest.approx(2 / 3)
        assert row["matched_archived_parameter_records"] == 1
        assert row["clipped_fraction"] == pytest.approx(2 / 3)
    delta = next(row for row in result if row["feature"] == "delta_signed")
    assert delta["negative_fraction"] == pytest.approx(4 / 12)
    assert delta["near_zero_fraction_eps_1e_minus_10"] == pytest.approx(2 / 12)


def test_archive_range_mismatch_cannot_be_silently_recomputed():
    c, folds = example()
    folds[1]["lambda_max"] += 1.
    with pytest.raises(ValueError, match="MinMax differs"):
        diagnostics("IEMOCAP", 1, c, [], folds)


def test_cancellation_and_fold_sign_stability():
    c, folds = example()
    result = diagnostics("IEMOCAP", 1, c, [], folds)
    cancellation = [row for row in result["CONDITION_DIAGNOSTICS"]
                    if row["record_type"] == "held_feature_contribution_cancellation"]
    assert len(cancellation) == 4
    assert all(row["mean_cancellation_fraction"] > 0. for row in cancellation)
    slopes = [row for row in result["COEFFICIENT_STABILITY"] if row["feature"] == "lambda"]
    assert len(slopes) == 2
    assert all(row["negative_fraction"] == 1. and row["coefficient_sd"] > 0. for row in slopes)


def test_condition_coverage_and_duplicate_rejection():
    c, folds = example()
    key = c.keys[0]
    row = dict(zip(("dialogue_id", "utterance_id", "source_utterance_index"), key))
    row.update(seed=1, condition="mild", role="primary", k=2, mu=0., delta=-.1, js=.2, drop=.3)
    result = diagnostics("IEMOCAP", 1, c, [row], folds)
    conditions = [r for r in result["CONDITION_DIAGNOSTICS"] if r["record_type"] == "observed_condition_distribution"]
    assert len(conditions) == 4
    assert all(r["coverage_fraction_of_common"] == pytest.approx(1 / 12) and r["k_min"] == 2
               for r in conditions)
    with pytest.raises(ValueError, match="duplicate"):
        diagnostics("IEMOCAP", 1, c, [row, row], folds)


def test_signed_undefined_denominator_is_reported_as_error():
    c, folds = example()
    c.instability[0, 1] = -1e-10
    with pytest.raises(ValueError, match="undefined"):
        diagnostics("IEMOCAP", 1, c, [], folds)
