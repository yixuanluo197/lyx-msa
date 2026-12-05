import numpy as np
import pytest

from extractor_reconstruction_v2.full_generation.store import sha256
from visual_pilot.infer import PROTOCOL, read_features
from visual_pilot.verify import softmax


def make_features(tmp_path, tampered=False):
    p = tmp_path / "faces.npz"
    n = len(PROTOCOL["conditions"])
    order = PROTOCOL["conditions"][::-1]
    clean = np.stack([np.ones(342, dtype=np.float32), np.full(342, 2., dtype=np.float32)])
    alternate = np.repeat(clean[:, None, :], n, axis=1) + np.arange(n, dtype=np.float32)[None, :, None]
    if tampered:
        alternate[0, 0, 0] = np.nan
    np.savez(p, dialogue_id=[12, 15], utterance_id=[3, 4], source_utterance_index=[0, 1],
             clean=clean, edited=alternate, variant_ids=order)
    return {"archive": {"path": p.name, "sha256": sha256(p), "rows": len(clean), "variants": order},
            "targets": [{"dialogue_id": d, "utterance_id": u, "source_utterance_index": i}
                        for d, u, i in ((15, 4, 1), (12, 3, 0))]}


def test_feature_reader_rejoins_target_keys_and_condition_order(tmp_path):
    index = make_features(tmp_path)
    data = read_features(tmp_path, index)
    clean, candidates = data[(15, 4, 1)]
    assert clean[0] == 2.
    assert candidates["blur_sigma3"][0] == 2.
    assert candidates["occlusion_10"][0] == 7.
    with pytest.raises(ValueError, match="changed"):
        read_features(tmp_path, {**index, "archive": {**index["archive"], "sha256": "0" * 64}})


def test_bad_embedding_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        read_features(tmp_path, make_features(tmp_path, tampered=True))


def test_stable_logit_probability_replay():
    vector = np.array([1000., 998., 997.])
    assert np.isclose(softmax(vector).sum(), 1.)
    np.testing.assert_array_equal(softmax(vector), softmax(vector - 1000.))
