import numpy as np
import pytest
from scipy.special import expit

from cmerc_behavioral_reliability_calibration.data import reduce_conditions, replay_existing_oof


def pair(pair_id, *, condition="mild", k=2, flip=False, confidence=0.60, seed=20261203, anchor=False):
    return {
        "seed": seed, "dialogue_id": "d1", "utterance_id": "u1", "source_utterance_index": 1,
        "condition": condition, "role": "primary", "k": k, "pair_id": pair_id, "is_joint_anchor": anchor,
        "flip": flip, "confidence": confidence, "clean_confidence": 0.70, "js": 0.1, "drop": 0.03,
    }


def existing_e1():
    return {seed: {("d1", "u1", 1): (0.70, int(seed == 20261203), 0.76)} for seed in (20261203, 20261204)}


def test_condition_aggregation_keeps_signed_delta_and_true_k():
    rows = [
        pair("a", flip=True, confidence=0.90, anchor=True),
        pair("b", confidence=0.80),
        pair("c", condition="strong", k=1, confidence=0.65),
        pair("d", k=1, seed=20261204, confidence=0.61),
    ]
    (mild, strong, other_seed), maximum = reduce_conditions(rows, existing_e1())
    assert maximum == 0.0
    assert (mild["k"], strong["k"], other_seed["k"]) == (2, 1, 1)
    assert mild["mu"] == pytest.approx(0.45)
    assert mild["delta"] == pytest.approx(-0.15)
    assert mild["anchor"]["mu"] == pytest.approx(0.90)
    assert mild["r0"] == 1
    assert other_seed["r0"] == 0
    assert mild["e1"] == 0.76


def test_behavior_uses_the_original_c0_within_clean_replay_tolerance():
    row = pair("a", k=1, confidence=0.71)
    row["clean_confidence"] = 0.70002
    row["drop"] = 0.04002
    (actual,), maximum = reduce_conditions([row], existing_e1())
    assert maximum == pytest.approx(0.00002)
    assert actual["c0"] == 0.70
    assert actual["delta"] == pytest.approx(-0.01)
    assert actual["drop"] == pytest.approx(0.04)


def test_condition_reduction_rejects_missing_identity_duplicate_and_confidence_drift():
    with pytest.raises(ValueError, match="aligned E1 OOF"):
        reduce_conditions([pair("a", k=1)], {})
    with pytest.raises(ValueError, match="Formal condition K"):
        reduce_conditions([pair("a"), pair("a")], existing_e1())
    row = pair("a", k=1)
    row["clean_confidence"] = 0.72
    with pytest.raises(ValueError, match="beyond tolerance"):
        reduce_conditions([row], existing_e1())


def test_existing_e1_coefficients_replay_group_held_out_scores():
    archive = {
        "dialogue_id": np.array(["left"] * 2 + ["right"] * 2),
        "correct": np.array([0, 1, 0, 0]),
        "confidence": np.array([0.3, 0.8, 0.7, 0.6]),
        "calibrated": expit([0.3, 0.8, 1.4, 1.2]),
    }
    ledger = {"selection": "leave_one_dialogue_out", "folds": [
        {"dialogue_id": "left", "status": "success", "training_rows": 2, "holdout_rows": 2,
         "training_correct": 0, "a": 0.0, "b": 1.0},
        {"dialogue_id": "right", "status": "success", "training_rows": 2, "holdout_rows": 2,
         "training_correct": 1, "a": 0.0, "b": 2.0},
    ]}
    replay_existing_oof(archive, ledger)
    archive["calibrated"][0] = 0.69
    with pytest.raises(ValueError, match="does not match"):
        replay_existing_oof(archive, ledger)
