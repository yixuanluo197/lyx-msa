"""Check visual component identity and technical QC independently of model weights."""

from time import monotonic

import numpy as np
import pytest

from formal_modality_interference import visual
from visual_pilot.pixels import CONDITIONS


def row(position):
    return {"dataset": "IEMOCAP", "dialogue_id": "d", "utterance_id": f"u{position}",
            "source_utterance_index": position, "case_id": f"c{position}",
            "speaker": "F", "video_sha256": "1" * 64, "label": 1, "source_emotion": "sad"}


def track(item, *, reason="", count=1):
    return {"case_id": item["case_id"], "speaker": item["speaker"], "video_sha256": item["video_sha256"],
            "missing_reason": reason, "frame_indices": list(range(count)), "sampled_frames": count}


def forward(frames, offsets):
    pooled = [frames[first:last, 5:55, 5:55].mean(dtype=np.float64)
              for first, last in zip(offsets[:-1], offsets[1:])]
    return np.repeat(np.asarray(pooled, dtype=np.float32)[:, None], visual.WIDTH, axis=1)


def test_visual_publication_tracks_fixed_rows_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(visual, "frozen_encoder", lambda _: (
        forward, {"gray_mean": 131.0754, "gray_std": 47.858177}))
    rows = [row(i) for i in range(3)]
    texture = np.random.default_rng(7).integers(0, 255, (1, 64, 64), dtype=np.uint8)
    flat = np.full((1, 64, 64), 131, dtype=np.uint8)
    missing = np.empty((0, 64, 64), dtype=np.uint8)
    tracks = [track(rows[0]), track(rows[1]), track(rows[2], reason="NO_DIRECT_ALIGNED_OBSERVATION", count=0)]
    refs = np.r_[forward(np.concatenate((texture, flat)), [0, 1, 2]),
                 np.zeros((1, visual.WIDTH), np.float32)]
    report = visual.publish("IEMOCAP", rows, refs, list(zip((texture, flat, missing), tracks)),
                            {}, {}, tmp_path, monotonic())
    record = report["records"]
    assert len(record) == 3 * len(CONDITIONS)
    assert all(item["valid"] and item["feature_keys"] == [item["key"]] for item in record[:6])
    assert {item["reason"] for item in record[6:12]} == {"NO_EFFECTIVE_PIXEL_OR_EMBEDDING_CHANGE"}
    assert {item["reason"] for item in record[12:]} == {"NO_DIRECT_ALIGNED_OBSERVATION"}
    assert len({item["source_frame_identity_sha256"] for item in record[:6]}) == 1
    assert np.load(tmp_path / "IEMOCAP_visual.npy", allow_pickle=False).shape == (len(CONDITIONS), 342)
    assert report["evidence"]["clean_feature_max_abs_error"] == 0
    assert visual.read_json(tmp_path / "IEMOCAP_visual.json") == report


def test_reject_frozen_track_identity_change():
    item = row(0)
    pixels = np.ones((1, 64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="peer identity"):
        visual.frame_valid(item, pixels, {**track(item), "speaker": "M"})
    with pytest.raises(ValueError, match="frame index"):
        visual.frame_valid(item, pixels, {**track(item), "frame_indices": [2]})


def test_meld_partition_matches_original_global_frame_batches(tmp_path, monkeypatch):
    from extractor_reconstruction_v2.full_generation.meld_visual import embeddings

    path = tmp_path / "frames.npy"
    frames = np.broadcast_to(np.arange(45, dtype=np.uint8)[:, None, None], (45, 64, 64))
    np.save(path, frames, allow_pickle=False)
    global_offsets = np.asarray([0, 21, 35, 45], dtype=np.int64)
    calls = []

    def checking_embed(model, chunk, offsets, gray):
        calls.append((list(chunk[:, 0, 0]), offsets.tolist()))
        return forward(chunk, offsets)

    monkeypatch.setattr(embeddings, "MODEL", object(), raising=False)
    monkeypatch.setattr(embeddings, "GRAY_CONFIG", {}, raising=False)
    monkeypatch.setattr(embeddings, "embed", checking_embed)
    alternate = visual.meld_forward_job((path, global_offsets, 1, 2))
    assert calls == [(list(range(16, 45)), [5, 19])]
    np.testing.assert_array_equal(alternate, forward(frames, global_offsets)[1:2])
