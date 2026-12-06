"""Validation-only audio condition and immutable context checks."""

import numpy as np

from formal_modality_interference.audio import (
    CONDITIONS, clean_block_reason, replace_descriptor, skeleton,
)


def sample():
    return {"dialogue_id": 8, "utterance_id": 1, "source_utterance_index": 1,
            "audio_path": "clip.wav", "audio_sha256": "a" * 64, "label": 3}


def test_conditions_are_registered_and_exclude_historical_only_arms():
    assert set(CONDITIONS) == {
        "pitch_p1", "pitch_m1", "pitch_p2", "pitch_m2", "timbre_mild", "timbre_strong",
    }


def test_eligibility_checks_label_media_and_downstream_mask():
    context = sample()
    eligible = {(8, 1, 1): True}
    assert clean_block_reason(context, eligible) == ""
    assert clean_block_reason(dict(context, label=None), eligible) == "unknown_label"
    assert clean_block_reason(dict(context, audio_path=None), eligible) == "missing_signed_original_audio"
    assert clean_block_reason(context, {(8, 1, 1): False}) == "frozen_downstream_audio_invalid"


def test_replace_target_preserves_original_peer_rows():
    vectors = np.array([[1., 2.], [5., 6.], [9., 0.]], dtype=np.float32)
    valid = np.array([True, True, False])
    reason = np.array(["", "", "source_missing"])
    result, peers = replace_descriptor((vectors, valid, reason), 1, (np.array([3., 4.]), True, ""))
    assert peers == [0, 2]
    np.testing.assert_array_equal(vectors[1], [5., 6.])
    np.testing.assert_array_equal(result[0][1], [3., 4.])
    np.testing.assert_array_equal(result[0][peers], vectors[peers])
    np.testing.assert_array_equal(result[1], valid)
    np.testing.assert_array_equal(result[2], reason)


def test_skeleton_accounts_for_all_conditions_on_blocked_row():
    records, _ = skeleton([sample()], [{"index": 0, "clean_reason": "unknown_label", "variants": []}])
    assert len(records) == len(CONDITIONS)
    assert all(not row["valid"] and row["reason"] == "unknown_label" and
               row["edited_sha256"] is None and row["start"] == row["stop"] for row in records)
