from hashlib import sha256
import wave

import numpy as np
import pytest
from scipy.signal import lfilter

pytest.importorskip("parselmouth")

from audio_pilot.signal import (
    PCM_SCALE, SAMPLE_RATE, VARIANTS, inspect_clean, pcm_bytes, perturb, read_wav_pcm, runtime_info, write_wav,
)


@pytest.fixture(scope="module")
def synthetic_vowel():
    # 140 Hz period train with three all-pole resonances and a speech-like envelope.
    impulse = np.zeros(SAMPLE_RATE)
    impulse[::114] = 1
    vowel = impulse
    for center, damping in ((650, 150), (1250, 120), (2450, 160)):
        pole = np.exp((-2 * np.pi * damping + 2j * np.pi * center) / SAMPLE_RATE)
        vowel = lfilter([1], np.poly([pole, pole.conjugate()]).real, vowel)
    vowel *= np.hanning(len(vowel)) * 0.5 / np.max(np.abs(vowel))
    return np.frombuffer(pcm_bytes(vowel), dtype="<i2").astype(np.float64) / PCM_SCALE


@pytest.mark.parametrize("variant", [case for case in VARIANTS if case["kind"] == "pitch"], ids=lambda v: v["id"])
def test_pitch_preserves_time_and_synthetic_formant_median(synthetic_vowel, variant):
    converted, qc = perturb(synthetic_vowel, variant, seed=5)
    assert qc["valid"]
    assert converted.shape == synthetic_vowel.shape
    assert qc["f0_change_semitones"] == pytest.approx(variant["parameter"], abs=0.08)
    assert qc["formant_ratio_measured"] == pytest.approx(1.0, abs=0.05)
    assert qc["channels"] == 1 and qc["sample_rate_hz"] == SAMPLE_RATE
    assert qc["overload_samples"] == 0


def test_timbre_levels_shift_formants_while_holding_voiced_f0(synthetic_vowel):
    variants = [case for case in VARIANTS if case["kind"] == "timbre"]
    results = [perturb(synthetic_vowel, case, seed=6) for case in variants]
    assert all(info["valid"] and len(edited) == len(synthetic_vowel) for edited, info in results)
    mild, strong = [info for _, info in results]
    assert 1.01 < mild["formant_ratio_measured"] < strong["formant_ratio_measured"]
    assert abs(mild["f0_change_semitones"]) < 0.08
    assert abs(strong["f0_change_semitones"]) < 0.08


@pytest.mark.parametrize("variant", [case for case in VARIANTS if case["kind"] == "noise"], ids=lambda v: v["id"])
def test_seeded_noise_snr_is_measured_after_quantization(synthetic_vowel, variant):
    a, qa = perturb(synthetic_vowel, variant, seed=42)
    b, qb = perturb(synthetic_vowel, variant, seed=42)
    c, _ = perturb(synthetic_vowel, variant, seed=43)
    assert qa["valid"] and qa == qb and np.array_equal(a, b)
    assert not np.array_equal(a, c)
    measured = 20 * np.log10(np.linalg.norm(synthetic_vowel) / np.linalg.norm(a - synthetic_vowel))
    assert qa["snr_actual_db"] == pytest.approx(variant["parameter"], abs=0.01)
    assert qa["snr_actual_db"] == pytest.approx(measured, abs=1e-9)
    assert qa["pcm_sha256"] == sha256(pcm_bytes(a)).hexdigest()


def test_pcm_round_trip_preserves_waveform_metadata_and_exclusivity(synthetic_vowel, tmp_path):
    path = tmp_path / "synthetic.wav"
    write_wav(path, synthetic_vowel)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (
            1, 2, SAMPLE_RATE, len(synthetic_vowel))
    assert np.array_equal(read_wav_pcm(path), synthetic_vowel)
    with pytest.raises(FileExistsError):
        write_wav(path, synthetic_vowel)
    with pytest.raises(ValueError, match="clip"):
        write_wav(tmp_path / "clipped.wav", 6 * synthetic_vowel)


def test_clean_qc_rejects_short_silent_and_invalid_input(synthetic_vowel):
    assert inspect_clean(synthetic_vowel[:100])["reason"] == "duration_below_300_ms"
    assert inspect_clean(np.zeros(SAMPLE_RATE))["reason"] == "silent_or_very_low_level"
    assert inspect_clean(np.array([np.nan]))["reason"] == "malformed_pcm"
    assert runtime_info()["praat_version"] == "6.1.38"


def test_changed_pcm_cannot_reuse_mismatched_clean_qc(synthetic_vowel):
    with pytest.raises(ValueError, match="different PCM"):
        perturb(synthetic_vowel / 2, VARIANTS[0], 3, clean_qc=inspect_clean(synthetic_vowel))


@pytest.mark.parametrize("variant", [
    next(case for case in VARIANTS if case["id"] == "pitch_p1"),
    next(case for case in VARIANTS if case["id"] == "timbre_mild"),
], ids=lambda case: case["id"])
def test_psola_unvoiced_segments_replay_with_distinct_interleaved_seeds(synthetic_vowel, variant):
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(1542)
    fricative = rng.normal(0.0, 0.013, SAMPLE_RATE // 4)
    speech = np.concatenate((fricative, synthetic_vowel[:8000], fricative,
                             synthetic_vowel[8000:], fricative))
    speech = np.frombuffer(pcm_bytes(speech), dtype="<i2").astype(np.float64) / PCM_SCALE
    clean = inspect_clean(speech)
    assert clean["valid"] and clean["voiced_frame_fraction"] < 0.9
    base_seed = 2**63 + 53
    with ThreadPoolExecutor(max_workers=4) as pool:
        attempts = list(pool.map(
            lambda seed: perturb(speech, variant, seed=seed, clean_qc=clean),
            [base_seed, base_seed + 1, base_seed, base_seed],
        ))
    assert attempts[0][1]["praat_seed"] == 53
    assert np.array_equal(attempts[0][0], attempts[2][0])
    assert np.array_equal(attempts[0][0], attempts[3][0])
    assert attempts[0][1] == attempts[2][1] == attempts[3][1]
    assert not np.array_equal(attempts[0][0], attempts[1][0])
