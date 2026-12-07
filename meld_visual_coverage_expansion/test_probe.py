"""Regression coverage for recovered visual pairs and true no-change observations."""

import numpy as np
import pytest

from meld_visual_coverage_expansion.probe import EDITS, forward_features, replace_target


def _fake_encoder(frames, offsets):
    """Deterministic toy encoder that responds to either registered physical edit."""
    vectors = []
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        pixels = frames[start:stop].astype(np.float64)
        signature = (pixels.mean(), pixels.var(), pixels.min(), pixels.max())
        vectors.append(np.resize(signature, 342).astype(np.float32))
    return np.stack(vectors)


def test_paired_pixel_edits_reproducible_on_same_frames():
    clean = np.random.default_rng(133).integers(0, 256, (5, 64, 64), dtype=np.uint8)
    vectors, record = forward_features([clean[:3], clean[3:]], _fake_encoder)
    assert list(vectors) == ["recovered_clean", *EDITS]
    assert all(v.shape == (2, 342) and v.dtype == np.float32 for v in vectors.values())
    assert [r["frame_count"] for r in record] == [3, 2]
    for condition in EDITS:
        assert all(r[condition]["valid"] and r[condition]["changed_frames"] == r["frame_count"] for r in record)


def test_no_change_reason_is_retained():
    unchanged = np.full((3, 64, 64), 131, dtype=np.uint8)
    _, record = forward_features([unchanged], _fake_encoder)
    assert all(record[0][c]["reason"] == "UNCHANGED_PIXELS" and not record[0][c]["valid"] for c in EDITS)


def test_restore_and_corrupt_share_visual_mask_and_do_not_touch_peers():
    from paired_inference.pipeline import Features

    freeze = {
        "text": object(),
        "audio": object(),
        "visual": Features(np.vstack((np.zeros(342), np.ones(342))).astype(np.float32),
                           np.array([False, True]), np.array(["missing", ""])),
    }
    restored = replace_target(freeze, 0, np.full(342, 4., dtype=np.float32), True)
    blurred = replace_target(restored, 0, np.full(342, 5., dtype=np.float32), False)
    assert freeze["visual"].valid.tolist() == [False, True]
    assert restored["visual"].valid.tolist() == blurred["visual"].valid.tolist() == [True, True]
    assert restored["visual"].reasons.tolist() == blurred["visual"].reasons.tolist() == ["", ""]
    assert np.array_equal(blurred["visual"].values[1], freeze["visual"].values[1])
    assert restored["audio"] is blurred["audio"] is freeze["audio"]
    assert restored["text"] is blurred["text"] is freeze["text"]
    with pytest.raises(ValueError, match="restoration stage"):
        replace_target(freeze, 1, np.full(342, 5., dtype=np.float32), True)
    with pytest.raises(ValueError, match="changed target"):
        replace_target(restored, 0, restored["visual"].values[0], False)
