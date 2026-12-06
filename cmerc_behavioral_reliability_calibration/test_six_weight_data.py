import numpy as np
import pytest

from .six_weight_data import _condition_features, _key_digest, digest, read_original_clean


def test_original_cmerc_validation_c0_and_target_without_e1(tmp_path):
    path = tmp_path / "validation_predictions.npz"
    raw = np.array([[.8, .2], [.4, .6], [.6, .4]])
    logs = np.log(raw).astype(np.float32)
    keys = [("a", "x", 1), ("a", "y", 2), ("b", "x", 1)]
    labels = {keys[0]: 1, keys[1]: None, keys[2]: 0}
    np.savez(path, dialogue_id=["a", "a", "b"], utterance_id=["x", "y", "x"],
             source_utterance_index=[1, 2, 1], known=[True, False, True], log_probabilities=logs)
    source = {
        "validation_predictions_sha256": digest(path.read_bytes()),
        "validation_keys_sha256": _key_digest(keys),
        "validation_known_keys_sha256": _key_digest([keys[0], keys[2]]),
    }
    clean = read_original_clean(path, source, labels, 2)
    assert clean == {keys[0]: (np.exp(float(logs[0, 0])), 0),
                     keys[2]: (np.exp(float(logs[2, 0])), 1)}
    with pytest.raises(ValueError, match="roster"):
        read_original_clean(path, source, {keys[0]: 1, keys[1]: None}, 2)
    with pytest.raises(ValueError, match="SHA-256"):
        read_original_clean(path, {**source, "validation_predictions_sha256": "bad"}, labels, 2)


def test_condition_features_keep_true_k_and_signed_drop():
    row = {
        "dialogue_id": "d", "utterance_id": "u", "source_utterance_index": 0, "seed": 20261203,
        "condition": "mild", "role": "primary", "k": 2, "clean_confidence": .7,
        "confidence": .8, "drop": -.1, "js": .03, "flip": False,
    }
    rows = [{**row, "pair_id": "a"}, {**row, "pair_id": "b", "drop": -.06, "js": .01}]
    source = {20261203: {("d", "u", 0): (.7, 1)}}
    (score,), maximum = _condition_features(rows, source)
    assert maximum == 0
    assert score["k"] == 2 and score["r0"] == 1 and score["c0"] == .7
    assert score["js"] == pytest.approx(.02) and score["drop"] == pytest.approx(-.08)
    assert not any(key.startswith("e1") for key in score)
    with pytest.raises(ValueError, match="inconsistent K"):
        _condition_features([rows[0], rows[0]], source)
    with pytest.raises(ValueError, match="Clean replay"):
        _condition_features(rows, {20261203: {("d", "u", 0): (.72, 1)}})
