import hashlib

import numpy as np
import pytest

from visual_pilot.pixels import CONDITIONS, apply_condition, describe_condition, occlusion_mask


def test_protocol_defines_all_six_variants():
    assert CONDITIONS == (
        "occlusion_10", "occlusion_20", "occlusion_30",
        "blur_sigma1", "blur_sigma2", "blur_sigma3",
    )


def test_occlusion_masks_are_exact_nested_and_in_the_lower_face():
    masks = [occlusion_mask(name) for name in CONDITIONS[:3]]
    assert all(m.shape == (64, 64) and m.dtype == bool for m in masks)
    assert [int(m.sum()) for m in masks] == [410, 819, 1229]
    assert all(not m[:32].any() for m in masks)
    assert all(np.all(after[before]) for before, after in zip(masks[:-1], masks[1:]))
    for mask in masks:
        ys, xs = np.where(mask)
        assert abs(xs.mean() - 31.5) < 0.10
        assert abs(ys.mean() - 47.5) < 0.10


def test_occlusion_only_changes_the_mask_uses_frozen_mean_and_is_repeatable():
    ys, xs = np.indices((64, 64))
    frame = ((ys * 3 + xs) % 128).astype(np.uint8)
    clean = np.stack([frame, 255-frame], axis=0)[:, :, ::-1]
    snapshot = clean.copy()
    changed, proof = apply_condition(clean, "occlusion_20")
    replay, replay_proof = apply_condition(clean, "occlusion_20")
    mask = occlusion_mask("occlusion_20")
    assert not np.shares_memory(clean, changed)
    np.testing.assert_array_equal(clean, snapshot)
    np.testing.assert_array_equal(changed[:, ~mask], clean[:, ~mask])
    assert np.all(changed[:, mask] == 131)
    assert changed.dtype == clean.dtype and changed.shape == clean.shape
    np.testing.assert_array_equal(replay, changed)
    assert replay_proof == proof
    assert proof["clean_pixels_sha256"] == hashlib.sha256(snapshot.tobytes()).hexdigest()
    assert proof["edited_pixels_sha256"] == hashlib.sha256(changed.tobytes()).hexdigest()
    assert proof["frames"] == proof["changed_frames"] == 2
    assert proof["parameters"]["actual_area_fraction"] == 819 / 4096
    assert proof["parameters"]["frozen_gray_mean"] == 131.0754
    assert abs(proof["parameters"]["fill_normalized"]) < .002


@pytest.mark.parametrize("sigma", [1, 2, 3])
def test_blur_does_not_mix_frames_and_preserves_constant_images(sigma):
    clean = np.zeros((3, 64, 64), np.uint8)
    clean[1] = 240
    clean[2, 32, 32] = 255
    edited, proof = apply_condition(clean, f"blur_sigma{sigma}")
    replay, replay_proof = apply_condition(clean, f"blur_sigma{sigma}")
    np.testing.assert_array_equal(edited[:2], clean[:2])
    np.testing.assert_array_equal(replay, edited)
    assert proof == replay_proof
    assert edited.dtype == clean.dtype and edited.shape == clean.shape
    assert proof["changed_frames"] == 1
    assert 0 < edited[2, 32, 32] < 255
    assert edited[2, 32, 31] == edited[2, 32, 33] == edited[2, 31, 32] == edited[2, 33, 32]
    assert edited[2, 0, 0] == 0
    assert proof["parameters"]["kernel_radius_pixels"] == 4 * sigma


def test_blur_mirrors_boundary_and_rounds_only_the_final_output():
    clean = np.zeros((1, 64, 64), np.uint8)
    clean[:, :, 1] = 255
    edited, _ = apply_condition(clean, "blur_sigma1")
    k = np.exp(-0.5*np.arange(-4, 5, dtype=float)**2)
    k /= k.sum()
    # A left-border sample sees the column-one impulse at both +1 and -1.
    assert edited[0, 0, 0] == round(255 * (k[3] + k[5]))
    assert edited[0, 63, 1] == round(255 * (k[4] + k[2]))


@pytest.mark.parametrize("frames", [
    np.empty((0, 64, 64), np.uint8),
    np.zeros((1, 63, 64), np.uint8),
    np.zeros((1, 64, 64), np.float32),
    np.zeros((64, 64), np.uint8),
])
def test_rejects_noncanonical_crop_input(frames):
    with pytest.raises(ValueError, match="uint8"):
        apply_condition(frames, "occlusion_10")


def test_rejects_unregistered_conditions():
    with pytest.raises(ValueError, match="Unknown"):
        describe_condition("blur_sigma4")
    with pytest.raises(ValueError, match="occlusion"):
        occlusion_mask("blur_sigma1")
