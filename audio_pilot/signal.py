"""Deterministic waveform edits on the frozen decoder's 16 kHz mono observation."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import wave

import numpy as np


SAMPLE_RATE = 16000
PCM_SCALE = 32768.0
PCM_MAX = (PCM_SCALE - 1) / PCM_SCALE
PITCH_FLOOR_HZ = 70.0
PITCH_CEILING_HZ = 600.0
PITCH_STEP_SECONDS = 0.01
FORMANT_CEILING_HZ = 5500.0
MIN_DURATION_SECONDS = 0.30
MIN_VOICED_FRAMES = 8
MIN_FRAME_LEVEL = 0.003
MAX_CLEAN_CLIPPED_FRACTION = 0.005
MAX_PITCH_ERROR_SEMITONES = 0.65
MAX_TIMBRE_F0_DRIFT_SEMITONES = 0.5
MAX_TIMBRE_CONTOUR_ERROR_SEMITONES = 0.7
MAX_SNR_ERROR_DB = 0.25
FORMANT_ABSOLUTE_LOG_DRIFT_FLAG = 0.12

VARIANTS = tuple(
    {"id": f"pitch_{'m' if offset < 0 else 'p'}{abs(offset)}", "kind": "pitch",
     "strength": strength, "parameter": offset, "direction": "lower" if offset < 0 else "raise",
     "formant_shift_ratio": 1.0, "duration_factor": 1.0, "pitch_range_factor": 1.0}
    for steps, strength in ((1, "mild"), (2, "moderate"), (3, "strong")) for offset in (-steps, steps)
) + tuple(
    {"id": f"timbre_{strength}", "kind": "timbre", "strength": strength,
     "parameter": ratio, "direction": "up", "new_pitch_median_hz": 0.0, "duration_factor": 1.0,
     "pitch_range_factor": 1.0}
    for strength, ratio in (("mild", 1.05), ("strong", 1.12))
) + tuple(
    {"id": f"noise_{level}db", "kind": "noise", "strength": strength, "parameter": level,
     "direction": "add", "distribution": "white_gaussian_pcg64", "snr_scope": "whole_utterance_rms"}
    for level, strength in ((30, "mild"), (20, "moderate"), (10, "strong"))
)

PRAAT_WHEEL_SHA256 = "319cd87cc648b57b49f443249bb30612c1c0ac7e084f49ce219e384d96c16098"
PRAAT_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/12/28/020eaa62e6aa75024a3ab7b04305854fabb6c014bfc7fee9c6ac40b28c85/"
    "praat_parselmouth-0.4.7-cp310-cp310-manylinux_2_12_x86_64.manylinux2010_x86_64.whl"
)
PRAAT_METHOD_URL = "https://praat.org/manual/Sound___Pitch__Change_gender___.html"
PRAAT_RNG_URL = "https://praat.org/manual/Formulas_5__Mathematical_functions.html"
# Praat PSOLA uses its global RNG for unvoiced intervals. Do not interleave seeded synthesis.
_PRAAT_SYNTHESIS_LOCK = Lock()
_PRAAT_SEED_MODULUS = 1 << 53


def praat_seed(seed):
    """Map manifest hash seeds to integers exactly representable in Praat formulas."""
    return int(seed) % _PRAAT_SEED_MODULUS


def runtime_info():
    import parselmouth

    if (parselmouth.__version__, parselmouth.PRAAT_VERSION) != ("0.4.7", "6.1.38"):
        raise ValueError("Audio edits require pinned Parselmouth 0.4.7 with Praat 6.1.38")
    return {
        "parselmouth_version": parselmouth.__version__, "praat_version": parselmouth.PRAAT_VERSION,
        "wheel_sha256": PRAAT_WHEEL_SHA256, "wheel_url": PRAAT_WHEEL_URL,
        "backend_binary_sha256": sha256(Path(parselmouth.__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "praat_method_url": PRAAT_METHOD_URL,
        "praat_rng": {
            "source": PRAAT_RNG_URL, "seed_modulus": _PRAAT_SEED_MODULUS,
            "scope": "serialize initialization, PSOLA synthesis and reset",
        },
        "pitch_tracker": {"floor_hz": PITCH_FLOOR_HZ, "ceiling_hz": PITCH_CEILING_HZ, "step_s": PITCH_STEP_SECONDS},
        "burg_formant_ceiling_hz": FORMANT_CEILING_HZ,
        "thresholds": {
            "clean_min_duration_s": MIN_DURATION_SECONDS, "min_voiced_frames": MIN_VOICED_FRAMES,
            "clean_max_clipped_fraction": MAX_CLEAN_CLIPPED_FRACTION, "low_energy_frame_rms": MIN_FRAME_LEVEL,
            "max_pitch_error_st": MAX_PITCH_ERROR_SEMITONES, "max_timbre_f0_drift_st": MAX_TIMBRE_F0_DRIFT_SEMITONES,
            "max_timbre_contour_error_st": MAX_TIMBRE_CONTOUR_ERROR_SEMITONES, "max_snr_error_db": MAX_SNR_ERROR_DB,
            "pitch_abs_median_formant_log_drift_flag": FORMANT_ABSOLUTE_LOG_DRIFT_FLAG,
            "timbre_min_measured_formant_ratio": {"mild": 1.01, "strong": 1.02},
        },
    }


def read_wav_pcm(path):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate() != SAMPLE_RATE or source.getnchannels() != 1
                or source.getsampwidth() != 2 or source.getcomptype() != "NONE"):
            raise ValueError("Expected 16 kHz mono signed PCM16")
        frames = source.getnframes()
        payload = source.readframes(frames)
    if len(payload) != frames * 2 or frames == 0:
        raise ValueError("Empty or truncated PCM payload")
    return np.frombuffer(payload, dtype="<i2").astype(np.float64) / PCM_SCALE


def decode_pcm(path, ffmpeg):
    """Decode original WAV/MP4 exactly as the registered openSMILE frontend."""
    from extractor_reconstruction.audio.pipeline import preprocess

    with TemporaryDirectory(prefix="lyx-audio-pcm-") as directory:
        canonical = Path(directory) / "decoded.wav"
        preprocess(path, canonical, ffmpeg)
        return read_wav_pcm(canonical)


def pcm_bytes(pcm):
    samples = np.asarray(pcm, dtype=np.float64)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected one finite, nonempty PCM sequence")
    quantized = np.rint(samples * PCM_SCALE)
    if np.max(quantized) >= PCM_SCALE or np.min(quantized) < -PCM_SCALE:
        raise ValueError("PCM quantization would clip")
    return quantized.astype("<i2").tobytes()


def write_wav(path, pcm):
    payload = pcm_bytes(pcm)
    with open(path, "xb") as stream, wave.open(stream, "wb") as target:
        target.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        target.writeframes(payload)


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples))))


def energy_metrics(samples):
    # Nonoverlapping 20 ms frames, retaining the true duration for any tail.
    step = SAMPLE_RATE // 50
    low, longest, run = 0, 0, 0
    for first in range(0, len(samples), step):
        frame = samples[first:first + step]
        if rms(frame) < MIN_FRAME_LEVEL:
            count = len(frame)
            low += count
            run += count
            longest = max(run, longest)
        else:
            run = 0
    return low / len(samples), longest / SAMPLE_RATE


def _sound_pitch(samples):
    import parselmouth

    sound = parselmouth.Sound(samples, sampling_frequency=SAMPLE_RATE)
    pitch = sound.to_pitch(time_step=PITCH_STEP_SECONDS, pitch_floor=PITCH_FLOOR_HZ,
                           pitch_ceiling=PITCH_CEILING_HZ)
    return sound, pitch


def _pitch_values(pitch):
    return pitch.selected_array["frequency"]


def _formants(sound, times):
    if len(times) < MIN_VOICED_FRAMES:
        return [None] * 3
    formants = sound.to_formant_burg(time_step=PITCH_STEP_SECONDS, max_number_of_formants=5.0,
                                     maximum_formant=FORMANT_CEILING_HZ, window_length=0.025,
                                     pre_emphasis_from=50.0)
    output = []
    # Sample every second Clean voiced frame; both arms use that same time grid.
    for number in (1, 2, 3):
        values = np.array([formants.get_value_at_time(number, float(t)) for t in times[::2]])
        values = values[np.isfinite(values) & (values > 0)]
        output.append(float(np.median(values)) if len(values) >= 4 else None)
    return output


def _diagnostics(samples, sound=None, pitch=None, times=None):
    quantized = np.frombuffer(pcm_bytes(samples), dtype="<i2")
    low, longest = energy_metrics(samples)
    values = _pitch_values(pitch) if pitch is not None else np.array([])
    voiced = values > 0
    if times is None and sound is not None:
        times = pitch.xs()[voiced]
    return {
        "sample_count": len(samples), "sample_rate_hz": SAMPLE_RATE, "channels": 1,
        "duration_seconds": len(samples) / SAMPLE_RATE, "pcm_sha256": sha256(quantized.tobytes()).hexdigest(),
        "peak": float(np.max(np.abs(samples))), "rms": rms(samples),
        "overload_samples": int(np.sum((quantized == -32768) | (quantized == 32767))),
        "low_energy_fraction": low, "longest_low_energy_seconds": longest,
        "voiced_frame_count": int(voiced.sum()), "voiced_frame_fraction": float(voiced.mean()) if len(voiced) else None,
        "f0_median_hz": float(np.median(values[voiced])) if voiced.any() else None,
        "median_formants_hz": _formants(sound, times) if sound is not None else [None] * 3,
    }


def inspect_clean(pcm):
    from parselmouth import PraatError

    samples = np.asarray(pcm, dtype=np.float64)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        return {"valid": False, "reason": "malformed_pcm"}
    if len(samples) < MIN_DURATION_SECONDS * SAMPLE_RATE:
        return {**_diagnostics(samples), "valid": False, "reason": "duration_below_300_ms"}
    if rms(samples) < MIN_FRAME_LEVEL:
        return {**_diagnostics(samples), "valid": False, "reason": "silent_or_very_low_level"}
    try:
        sound, pitch = _sound_pitch(samples)
        values = _diagnostics(samples, sound, pitch)
    except PraatError:
        return {**_diagnostics(samples), "valid": False, "reason": "clean_praat_estimate_failed"}
    if values["overload_samples"] / len(samples) > MAX_CLEAN_CLIPPED_FRACTION:
        reason = "excess_clean_clipping"
    elif values["voiced_frame_count"] < MIN_VOICED_FRAMES:
        reason = "insufficient_clean_voicing"
    else:
        reason = None
    return {**values, "valid": reason is None, "reason": reason}


def _variant(kind, parameter, samples, sound, pitch, seed):
    from parselmouth.praat import call, run

    if kind == "noise":
        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.standard_normal(len(samples))
        noise -= noise.mean()
        return samples + (rms(samples) / (rms(noise) * 10 ** (parameter / 20))) * noise
    if kind == "pitch":
        original = float(call(pitch, "Get quantile", 0.0, 0.0, 0.5, "Hertz"))
        formant, median = 1.0, original * 2 ** (parameter / 12)
    else:
        formant, median = parameter, 0.0
    with _PRAAT_SYNTHESIS_LOCK:
        run(f"seedResult = random_initializeWithSeedUnsafelyButPredictably ({praat_seed(seed)})")
        try:
            result = call([sound, pitch], "Change gender", formant, median, 1.0, 1.0)
        finally:
            run("seedResult = random_initializeSafelyAndUnpredictably ()")
    if result.n_channels != 1 or result.sampling_frequency != SAMPLE_RATE:
        raise ValueError("Praat changed sample rate or channels")
    return result.values[0].copy()


def _formant_ratios(before, after):
    return [float(b / a) if a is not None and b is not None else None for a, b in zip(before, after, strict=True)]


def _paired_pitch_error(before, after, expected_change):
    a, b = _pitch_values(before), _pitch_values(after)
    if (len(a) != len(b) or not np.allclose(before.xs(), after.xs(), rtol=0, atol=1e-9)):
        return None
    keep = (a > 0) & (b > 0)
    if keep.sum() < MIN_VOICED_FRAMES:
        return None
    return float(np.median(np.abs(12 * np.log2(b[keep] / a[keep]) - expected_change)))


def perturb(pcm, variant, seed, clean_qc=None):
    """Return the exact PCM16 observation (as float64) and post-write-equivalent QC."""
    from parselmouth import PraatError

    source = np.asarray(pcm, dtype=np.float64)
    if not any(variant == item for item in VARIANTS):
        raise ValueError("A preregistered Audio Pilot variant is required")
    clean = inspect_clean(source) if clean_qc is None else clean_qc
    if not clean["valid"]:
        return source.copy(), {"valid": False, "reason": clean["reason"]}
    if clean["pcm_sha256"] != sha256(pcm_bytes(source)).hexdigest():
        raise ValueError("Clean QC is associated with a different PCM observation")
    kind, target = variant["kind"], variant["parameter"]
    try:
        sound, pitch = _sound_pitch(source)
        edited = _variant(kind, target, source, sound, pitch, seed)
        if len(edited) != len(source) or not np.isfinite(edited).all() or rms(edited) == 0:
            return source.copy(), {"valid": False, "reason": "duration_or_waveform_changed_unexpectedly"}
        # Retain requested additive SNR when a single common gain is needed for PCM headroom.
        level_gain = 1.0 if kind == "noise" else rms(source) / rms(edited)
        level_matched = level_gain * edited
        headroom_gain = min(1.0, (PCM_MAX - 1 / PCM_SCALE) / float(np.max(np.abs(level_matched))))
        encoded = np.frombuffer(pcm_bytes(level_matched * headroom_gain), dtype="<i2").astype(np.float64) / PCM_SCALE
        changed_sound, changed_pitch = _sound_pitch(encoded)
        clean_times = pitch.xs()[_pitch_values(pitch) > 0]
        edited_metrics = _diagnostics(encoded, changed_sound, changed_pitch, clean_times)
    except PraatError:
        return source.copy(), {"valid": False, "reason": "praat_variant_estimate_failed"}

    change_hz = edited_metrics["f0_median_hz"]
    f0_change = float(12 * np.log2(change_hz / clean["f0_median_hz"])) if change_hz is not None else None
    contour_error = _paired_pitch_error(pitch, changed_pitch, target if kind == "pitch" else 0)
    formant_ratios = _formant_ratios(clean["median_formants_hz"], edited_metrics["median_formants_hz"])
    available = [value for value in formant_ratios if value is not None]
    measured_formant = float(np.median(available)) if len(available) >= 2 else None
    snr = None
    if kind == "noise":
        reference = source * headroom_gain
        residual = rms(encoded - reference)
        if residual > 0:
            snr = float(20 * np.log10(rms(reference) / residual))

    flags = []
    if (kind == "pitch" and measured_formant is not None
            and abs(np.log(measured_formant)) > FORMANT_ABSOLUTE_LOG_DRIFT_FLAG):
        flags.append("large_praat_formant_drift")
    if headroom_gain < 1.0:
        flags.append("common_headroom_gain")
    reason = None
    if edited_metrics["overload_samples"] or clean["pcm_sha256"] == edited_metrics["pcm_sha256"]:
        reason = "clipped_or_unchanged_pcm"
    elif headroom_gain < 0.70:
        reason = "excessive_headroom_attenuation"
    elif (kind != "noise" and edited_metrics["longest_low_energy_seconds"] > clean["longest_low_energy_seconds"] + 0.25
          and edited_metrics["low_energy_fraction"] > clean["low_energy_fraction"] + 0.20):
        reason = "new_extended_low_energy_gap"
    elif kind == "pitch" and (f0_change is None or abs(f0_change - target) > MAX_PITCH_ERROR_SEMITONES):
        reason = "pitch_outside_target_tolerance"
    elif kind == "timbre" and (f0_change is None or abs(f0_change) > MAX_TIMBRE_F0_DRIFT_SEMITONES
                               or contour_error is None or contour_error > MAX_TIMBRE_CONTOUR_ERROR_SEMITONES):
        reason = "timbre_f0_not_preserved"
    elif kind == "timbre" and (measured_formant is None or measured_formant < (1.01 if target == 1.05 else 1.02)):
        reason = "timbre_formant_shift_unverified"
    elif kind == "noise" and (snr is None or abs(snr - target) > MAX_SNR_ERROR_DB):
        reason = "noise_snr_outside_target_tolerance"

    return encoded, {
        **edited_metrics, "variant": variant["id"], "valid": reason is None, "reason": reason, "flags": flags,
        "clean_pcm_sha256": clean["pcm_sha256"], "clean_f0_median_hz": clean["f0_median_hz"],
        "clean_median_formants_hz": clean["median_formants_hz"], "f0_change_semitones": f0_change,
        "f0_contour_median_abs_error_semitones": contour_error, "formant_ratios_f1_f2_f3": formant_ratios,
        "formant_ratio_measured": measured_formant, "snr_actual_db": snr,
        "rms_matching_gain": level_gain, "headroom_gain": headroom_gain,
        "actual_parameter": target, "noise_seed": int(seed) if kind == "noise" else None,
        "praat_seed": praat_seed(seed) if kind in ("pitch", "timbre") else None,
    }
