from pathlib import Path
import wave

import numpy as np
import pytest

from meld_audio_feature_diagnosis.diagnose import DIM_TOL, metric, normalized_delta, waveform_digest
from meld_audio_feature_diagnosis.report import response_row


def test_minmax_standardized_changes_preserve_units():
    start = np.asarray([-13.1, 30.])
    end = np.asarray([7.8, 28.])
    low = np.asarray([-120., -2.])
    span = np.asarray([335., 92.])
    samples = np.asarray([12., 20.])
    before = (start - low) / span
    after = (end - low) / span
    native, usable = normalized_delta(end - start, samples)
    scaled, usable_scaled = normalized_delta(after - before, samples / span)
    np.testing.assert_allclose(scaled, native, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(usable, usable_scaled)


def test_zero_variance_columns_are_omitted_in_diagnostic_units():
    result, usable = normalized_delta(np.array([7., 16.]), np.array([0., 2.]))
    np.testing.assert_array_equal(usable, [False, True])
    np.testing.assert_array_equal(result, [0., 8.])


def test_change_counts_require_delta_above_declared_threshold():
    result = metric(np.array([1., 0., 100.]), np.array([1., 2*DIM_TOL, 103.]))
    assert result['changed_dims_gt_1e_6'] == 2
    assert result['max_abs'] == 3


def test_pcm_sha_and_file_sha_independently_verified(tmp_path):
    from hashlib import sha256
    path = tmp_path / "clip.wav"
    pcm = np.asarray([0, 17, -18, 1], np.int16).tobytes()
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        out.writeframes(pcm)
    file_sha = sha256(path.read_bytes()).hexdigest()
    pcm_sha = sha256(pcm).hexdigest()
    assert waveform_digest(path, file_sha, pcm_sha) == 4
    with pytest.raises(ValueError, match="PCM SHA"):
        waveform_digest(path, file_sha, 'bad')


def test_response_counts_stable_top1_with_moved_probability_distribution():
    from text_adjective_masking_pilot.analysis import response
    p, q = [0.8, 0.2], [0.7, 0.3]
    calc = response(p, q, 0)
    row = dict(clean_probs=p, corrupted_probs=q, clean_logits=[-1., -2.], edited_logits=[6., 5.],
               clean_e1=.8, corrupted_e1=.7, **calc)
    out = response_row("pitch_m1", "m3net", 20261203, [row])
    assert out["nonflip_js_gt_1e_minus_8"] == 1
    assert out["flip_rate"] == 0 and out["accuracy_change"] == 0
    assert out["logits_centered_delta_rms_mean"] == 0
    assert out["logits_delta_rms_mean"] == 7
