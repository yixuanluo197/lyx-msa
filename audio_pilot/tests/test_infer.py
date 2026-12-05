import numpy as np
import pytest

from audio_pilot.infer import assert_same_prediction, private_path, read_dialogue_features
from extractor_reconstruction_v2.full_generation.store import sha256


def test_feature_archive_restores_original_graph_order(tmp_path):
    dialogue = {"dialogue_id": 42, "utterance_ids": [1, 2], "utterance_indices": [1, 0]}
    source = tmp_path / "audio.npz"
    features = np.stack((np.ones(300, dtype=np.float32), np.full(300, 2., dtype=np.float32)))
    np.savez(source, dialogue_id=[42, 42], utterance_id=[2, 1], source_utterance_index=[0, 1],
             clean=features, valid=[True, True], missing_reason=["", ""],
             case_id=["target"], variant_id=["pitch_p1"], edited=(features + 3)[None, ...])
    record = {"path": source.name, "sha256": sha256(source)}
    clean, variants = read_dialogue_features(tmp_path, "MELD", record, dialogue)
    np.testing.assert_array_equal(clean.values[:, 0], [2., 1.])
    np.testing.assert_array_equal(variants["target", "pitch_p1"].values[:, 0], [5., 4.])
    with pytest.raises(ValueError, match="changed"):
        read_dialogue_features(tmp_path, "MELD", {**record, "sha256": "0" * 64}, dialogue)


def test_predicted_class_must_match_at_tolerance_edge():
    a = np.array([[-0.69314, -0.69315]])
    b = np.array([[-0.69315, -0.69314]])
    with pytest.raises(ValueError, match="replay mismatch"):
        assert_same_prediction(a, b)
    assert assert_same_prediction(a, a) == (0., 0.)


def test_audio_shard_path_must_stay_private(tmp_path):
    with pytest.raises(ValueError, match="private pilot"):
        private_path(tmp_path, "../unexpected.npz")
