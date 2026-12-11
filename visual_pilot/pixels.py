"""Pixel interventions on frozen, speaker-aligned 64x64 DenseFace crops."""

from hashlib import sha256

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


SIZE = 64
# Both signed DenseFace recipes use these values on the native uint8 scale.
GRAY_MEAN = 131.0754
GRAY_STD = 47.858177
FILL_UINT8 = int(round(GRAY_MEAN))
CONDITIONS = (
    "occlusion_10", "occlusion_20", "occlusion_30",
    "blur_sigma1", "blur_sigma2", "blur_sigma3",
)
_LEVELS = ("mild", "moderate", "strong")


def require_frozen_normalization(mean, std):
    """Reject an encoder whose gray recipe differs from the occlusion fill."""
    if float(mean) != GRAY_MEAN or float(std) != GRAY_STD:
        raise ValueError("Expected the frozen 131.0754 / 47.858177 gray normalization")


def describe_condition(name):
    """Return the exact geometry or kernel for a registered condition."""
    if name not in CONDITIONS:
        raise ValueError(f"Unknown visual condition: {name}")
    level = CONDITIONS.index(name)
    if level < 3:
        fraction = (level + 1) / 10
        pixels = round(SIZE**2 * fraction)
        return {
            "kind": "occlusion",
            "strength": _LEVELS[level],
            "parameter": fraction,
            "requested_area_fraction": fraction,
            "actual_area_fraction": pixels / SIZE**2,
            "mask_pixels": pixels,
            "ellipse_center_xy": [31.5, 47.5],
            "ellipse_horizontal_to_vertical_ratio": 1.5,
            "eligible_rows": [32, 63],
            "equal_radius_tie_break": "ascending row then column",
            "fill_uint8": FILL_UINT8,
            "frozen_gray_mean": GRAY_MEAN,
            "frozen_gray_std": GRAY_STD,
            "fill_normalized": (FILL_UINT8 - GRAY_MEAN) / GRAY_STD,
        }
    sigma = level - 2
    return {
        "kind": "blur",
        "strength": _LEVELS[level - 3],
        "parameter": sigma,
        "sigma_pixels": sigma,
        "kernel_radius_pixels": 4 * sigma,
        "kernel": "normalized sampled Gaussian, separable float64",
        "boundary": "mirror without repeating the edge",
        "quantization": "round once to nearest integer, ties to even",
    }


def occlusion_mask(name):
    """Return a fixed, nested central nose/mouth mask as a boolean array."""
    params = describe_condition(name)
    if params["kind"] != "occlusion":
        raise ValueError("An occlusion condition is required to make a mask")
    yy, xx = np.mgrid[32:SIZE, 0:SIZE]
    # Integer coordinates in half-pixel units. Equal distances use stable row-major order.
    distance_squared = 4 * (2*xx - 63)**2 + 9 * (2*yy - 95)**2
    nearest = np.argsort(distance_squared.ravel(), kind="stable")[:params["mask_pixels"]]
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask.ravel()[SIZE * 32 + nearest] = True
    return mask


def gaussian_blur(frames, sigma, radius):
    coordinate = np.arange(-radius, radius+1, dtype=np.float64)
    weights = np.exp(-0.5 * (coordinate / sigma)**2)
    weights /= weights.sum()
    padded = np.pad(frames.astype(np.float64), ((0, 0), (0, 0), (radius, radius)), mode="reflect")
    horizontal = np.einsum("...i,i->...", sliding_window_view(padded, len(weights), axis=-1), weights)
    padded = np.pad(horizontal, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    filtered = np.einsum("...i,i->...", sliding_window_view(padded, len(weights), axis=-2), weights)
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def pixel_sha256(frames):
    """Hash the native frame pixels in C-order, independent of array strides."""
    return sha256(frames.tobytes(order="C")).hexdigest()


def apply_condition(gray_uint8, name):
    """Return edited crops and signed-input/output digests without changing frame order."""
    frames = np.asarray(gray_uint8)
    if frames.ndim != 3 or frames.shape[1:] != (SIZE, SIZE) or frames.dtype != np.uint8 or not len(frames):
        raise ValueError("Expected nonempty uint8 [N,64,64] aligned grayscale crops")
    params = describe_condition(name)
    if params["kind"] == "occlusion":
        edited = frames.copy()
        edited[:, occlusion_mask(name)] = FILL_UINT8
    else:
        edited = gaussian_blur(frames, params["sigma_pixels"], params["kernel_radius_pixels"])
    return edited, {
        "variant_id": name,
        "parameters": params,
        "frames": len(frames),
        "changed_frames": int(np.count_nonzero(np.any(edited != frames, axis=(1, 2)))),
        "clean_pixels_sha256": pixel_sha256(frames),
        "edited_pixels_sha256": pixel_sha256(edited),
    }
