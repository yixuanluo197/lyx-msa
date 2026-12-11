"""Synthetic exact historical-crop and geometry provenance regression checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import geometry


def reference(tmp_path):
    path = tmp_path / "old.npz"
    gray = np.arange(5 * 4096, dtype=np.uint8).reshape(5, 64, 64)
    np.savez_compressed(path, gray=gray)
    return {"path": str(path), "sha256": geometry.file_sha(path), "start": 1, "stop": 3, "reason": ""}, gray[1:3]


def test_historical_gray_reader_streams_only_requested_rows_and_rejects_tampering(tmp_path):
    ref, wanted = reference(tmp_path)
    reader = geometry.CropReader()
    np.testing.assert_array_equal(reader.read(ref), wanted)
    np.testing.assert_array_equal(reader.read({**ref, "start": 3, "stop": 5}),
                                  np.arange(5 * 4096, dtype=np.uint8).reshape(5, 64, 64)[3:5])
    with pytest.raises(ValueError, match="offsets"):
        reader.read({**ref, "stop": 8})
    reader.close()
    with Path(ref["path"]).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        geometry.CropReader().read(ref)


def test_frozen_utilities_do_not_execute_unrelated_model_or_authorization_globals():
    source = Path(__file__).resolve().parents[1] / "extractor_reconstruction/visual/extract_visual.py"
    utils = geometry.replay_utilities(source)
    assert all(hasattr(utils, name) for name in ("decode", "video_frames", "align_face", "iou", "audio_envelope", "detect_faces", "speech_motion"))
    assert not hasattr(utils, "ort") and not hasattr(utils, "authorize_test") and not hasattr(utils, "read_rows")


def setup_case(tmp_path, monkeypatch, mismatch=False):
    ref, frozen = reference(tmp_path)
    faces = [SimpleNamespace(frame=i + 1, box=np.array([64., 36., 128., 72.]), gray=g.copy())
             for i, g in enumerate(frozen)]
    if mismatch:
        faces[0].gray[0, 0] ^= 1
    candidates = [{"shot": 0, "track": [SimpleNamespace(face=f) for f in faces]}]
    evidence = [{"track": 0, "decision": "ACCEPTED"}]
    monkeypatch.setattr(geometry.matcher, "evaluate", lambda *_: (faces, "ACCEPTED", evidence))
    context = SimpleNamespace(video={"width": 512, "height": 288, "fps": 8},
        protocol={"track_verification": {}}, observe_clip=lambda _: (5, [], candidates, None))
    row = {"dataset": "MELD", "split": "train", "dialogue_id": 1, "utterance_id": 2,
           "source_utterance_index": 2, "video_sha256": "a" * 64, "speaker": "anonymous"}
    return geometry.replay_case(row, ref, context, {}, {}, geometry.CropReader(), "frozen-signature")


def test_exact_pixels_and_reason_are_required_before_geometry_is_attributed(tmp_path, monkeypatch):
    result = setup_case(tmp_path, monkeypatch)
    assert result["historical_geometry_verified"] and result["gray_bytes_match"]
    assert result["historical_gray_sha256"] == result["replayed_gray_sha256"]
    assert result["selected_frames"][0]["box_normalized_xywh"] == [.125, .125, .25, .25]
    assert result["selected_frames"][0]["time_seconds"] == .125
    assert result["tracks"][0]["selected"]
    assert not result["denseface_or_asd_executed"]


def test_one_changed_pixel_is_not_silently_treated_as_historical_geometry(tmp_path, monkeypatch):
    result = setup_case(tmp_path, monkeypatch, mismatch=True)
    assert not result["historical_geometry_verified"] and not result["gray_bytes_match"]
    assert result["selected_frames"] == result["tracks"] == []
    assert result["unverified_replay_selected_count"] == 2
