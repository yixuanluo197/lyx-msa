"""Synthetic validity checks; the real same-crop experiment is recorded privately."""

import numpy as np
import pytest

from .encoder import numerical_comparison, sample_crops


def test_roundoff_is_reported_separately_from_exact_equality():
    a = np.ones((2, 342), np.float32)
    b = a.copy()
    b[0, 0] = np.nextafter(b[0, 0], np.float32(2.))
    out = numerical_comparison(a, b)
    assert not out["bitexact"] and out["within_declared_tolerance"] and out["max_absolute_error"] > 0
    b[0, 0] += 1.
    assert not numerical_comparison(a, b)["within_declared_tolerance"]


def test_invalid_outputs_fail_instead_of_entering_consistency_statistics():
    a = np.zeros((1, 342), np.float32)
    with pytest.raises(ValueError):
        numerical_comparison(a, np.zeros((2, 342), np.float32))
    b = a.copy()
    b[0, 0] = np.nan
    with pytest.raises(ValueError):
        numerical_comparison(a, b)


def test_same_crop_sampling_rejects_unapproved_split_before_pixels():
    with pytest.raises(ValueError, match="Train/Validation"):
        sample_crops({"rows": {"other": []}})
