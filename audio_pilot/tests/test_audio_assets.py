from types import SimpleNamespace

import numpy as np
import pytest

from audio_pilot import assets


def test_clean_selection_balanced_and_reproducible():
    rows = [
        {"dialogue_id": f"d{dialogue}", "utterance_id": f"u{label}", "source_utterance_index": label,
         "label": label, "available": not (dialogue == 1 and label == 0)}
        for dialogue in range(5) for label in range(3)
    ]

    def inspect(row):
        return None, {"valid": row["available"], "reason": "synthetic_decode_failure"}

    first, _ = assets.balanced_clean(rows, inspect, budget=6)
    second, _ = assets.balanced_clean(list(reversed(rows)), inspect, budget=6)
    first = [row for row, _, _ in first]
    assert first == [row for row, _, _ in second]
    assert [row["label"] for row in first] == [0, 1, 2, 0, 1, 2]
    assert len({row["dialogue_id"] for row in first}) == 5
    assert all(row["available"] for row in first)


def test_clean_qc_handles_malformed_inspection_and_severe_truncation(tmp_path):
    media = tmp_path / "source.wav"
    media.write_bytes(b"synthetic-test")
    row = {"audio_path": str(media), "audio_sha256": assets.sha256(media),
           "utterance_start_seconds": 0., "utterance_end_seconds": 2.}
    signal = SimpleNamespace(decode_pcm=lambda *_: np.ones(1600),
                             inspect_clean=lambda _: {"valid": False, "reason": "malformed_pcm"})
    assert assets.validate_clean(row, "mock", signal)[1]["reason"] == "malformed_pcm"
    signal.inspect_clean = lambda _: {"valid": True, "reason": None, "duration_seconds": 1.1}
    assert assets.validate_clean(row, "mock", signal)[1]["reason"] == "decoded_duration_under_80_percent_of_annotated"
    with pytest.raises(ValueError, match="changed identity"):
        assets.validate_clean({**row, "audio_sha256": "wrong"}, "mock", signal)


def test_meld_batched_context_slots_never_mix_source_rows(monkeypatch):
    from audio_pilot.features import FrozenValidationLane

    lane = FrozenValidationLane.__new__(FrozenValidationLane)
    lane.dataset = "MELD"
    original_rows = [{"dialogue_id": 98, "utterance_id": 2}, {"dialogue_id": 98, "utterance_id": 0}]
    valid, reason = np.array([True, False]), np.array(["", "missing"])
    packed = []
    def fake_encode(features, rows):
        packed.extend((row["dialogue_id"], row["utterance_id"]) for row in rows)
        return features
    monkeypatch.setattr(lane, "encode", fake_encode)
    first = (np.array([[1., 2.], [0., 0.]]), valid, reason)
    edited = (np.array([[4., 5.], [0., 0.]]), valid, reason)
    matched = lane.encode_contexts([first, edited], original_rows)
    assert packed == [(0, 2), (0, 0), (1, 2), (1, 0)]
    assert [row["dialogue_id"] for row in original_rows] == [98, 98]
    for left, right in zip(matched, (first, edited), strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(left, right, strict=True))
