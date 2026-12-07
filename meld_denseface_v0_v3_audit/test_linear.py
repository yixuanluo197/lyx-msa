"""Synthetic paired-cohort and leakage regression checks."""

import numpy as np
import pytest

from .linear import diagnose


def fixture():
    train = np.array([[-3., -2.], [-2., -3.], [2., 3.], [3., 2.], [999., 999.]])
    val = np.array([[-4., -3.], [4., 3.], [999., 999.]])
    return ({"v0": train, "v3": -train}, {"v0": val, "v3": -val},
            np.array([0, 0, 1, 1, 0]), np.array([0, 1, 0]),
            np.array([True, True, True, True, False]), np.array([True, True, False]))


def test_same_rows_and_training_source_scaler_distinguish_transfer_from_refit():
    rows = diagnose(*fixture(), comparison="toy", class_order=(0, 1), transfer=True)
    assert len(rows) == 4
    same = [r for r in rows if r["train_source"] == r["evaluation_source"]]
    cross = [r for r in rows if r["train_source"] != r["evaluation_source"]]
    assert all(r["accuracy"] == 1. for r in same)
    assert all(r["accuracy"] == 0. for r in cross)
    assert all((r["train_n"], r["validation_n"], r["scaler_fit_n"]) == (4, 2, 4) for r in rows)
    assert all(r["scaler_source"] == r["train_source"] for r in rows)
    assert all(not r["validation_used_for_scaler_or_fit"] for r in rows)


def test_excluded_outliers_and_validation_changes_cannot_change_training_scaler():
    args = fixture()
    before = diagnose(*args, comparison="toy", class_order=(0, 1))
    args[0]["v0"][-1] *= 1000
    args[0]["v3"][-1] *= 2000
    args[1]["v0"] *= 3000
    args[1]["v3"] *= 4000
    after = diagnose(*args, comparison="toy", class_order=(0, 1))
    assert [r["scaler_mean_sha256"] for r in before] == [r["scaler_mean_sha256"] for r in after]
    assert [r["scaler_scale_sha256"] for r in before] == [r["scaler_scale_sha256"] for r in after]


def test_missing_class_is_explicit_and_misaligned_masks_are_rejected():
    args = list(fixture())
    args[2] = np.zeros(5, dtype=int)
    rows = diagnose(*args, comparison="toy", class_order=(0, 1), transfer=True)
    assert len(rows) == 4
    assert all(r["accuracy"] is None and r["status"].startswith("not_estimable") for r in rows)
    args[-1] = np.array([True])
    with pytest.raises(ValueError, match="aligned"):
        diagnose(*args, comparison="toy", class_order=(0, 1))
