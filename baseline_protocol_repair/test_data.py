"""Small signed synthetic fixtures for reconstructed-only data routing."""

from pathlib import Path

import numpy as np
import pytest
import torch

from baseline_protocol_repair import data


def _fixture(tmp_path, monkeypatch):
    root = tmp_path / "source"
    metadata_path = root / "features_reconstructed_v2/hybrid_text_20261204/aligned/IEMOCAP/train.npz"
    metadata_path.parent.mkdir(parents=True)
    n = 4
    ids = np.array(["d0", "d0", "d1", "d1"])
    utterances = np.array(["u0", "u1", "u0", "u1"])
    published = np.array([0, 1, 0, 1])
    canonical = np.array([1, 0, 0, 1])
    metadata = {
        "dialogue_id": ids, "utterance_id": utterances, "source_utterance_index": published,
        "canonical_utterance_index": canonical,
        "timestamps": np.array([[3., 3.5], [2., 2.5], [0., .5], [1., 1.5]]),
        "speakers": np.eye(2, dtype=np.float32)[[0, 1, 0, 1]],
        "masked_labels": np.array([-1, 1, 2, -1], dtype=np.int64),
        "lyx_text_valid": np.ones(n, dtype=bool),
        "audio_valid": np.array([True, True, True, False]),
        "visual_valid": np.array([True, True, False, True]),
    }
    # Poison members prove that even a numeric-cache archive is accessed narrowly.
    poison = np.array([object()], dtype=object)
    np.savez_compressed(metadata_path, **metadata, audio=poison, visual=poison,
                        official_text=poison, cache_labels=np.zeros(n, dtype=np.int64))
    values, valid, records = {}, {}, {}
    source_order = np.array([3, 1, 0, 2])
    for name, shape in data.WIDTHS["IEMOCAP"].items():
        raw = np.empty((n, *shape), dtype=np.float32)
        for i in range(n):
            raw[i] = i + 1
        own_valid = np.array([True, False, True, True]) if name == "audio" else np.ones(n, bool)
        raw[~own_valid] = 0
        common = own_valid & metadata["lyx_text_valid" if name == "text" else f"{name}_valid"]
        effective = np.where(common.reshape((n,) + (1,) * len(shape)), raw, np.float32(0))
        path = root / f"own/IEMOCAP/{name}/train.npz"
        path.parent.mkdir(parents=True)
        index_name = "source_utterance_index" if name == "text" else "utterance_index"
        indices = published if name == "text" else canonical
        np.savez_compressed(path, dialogue_id=ids[source_order], utterance_id=utterances[source_order],
                            **{index_name: indices[source_order]}, features=raw[source_order], valid=own_valid[source_order])
        records[name] = {"path": str(data.HISTORICAL_ROOT / path.relative_to(root)),
                         "sha256": data.sha256_file(path),
                         "effective_values_sha256": data.array_sha256(effective)}
        values[name], valid[name] = effective, common
    recorded_meta = str(data.HISTORICAL_ROOT / metadata_path.relative_to(root))
    evidence = {"roles": {"IEMOCAP/train": {"rows": n, "known_raw_labels": 2, "modalities": records}},
                "sources": {recorded_meta: {"sha256": data.sha256_file(metadata_path)}}}
    monkeypatch.setattr(data, "_evidence", lambda: evidence)
    return root, metadata_path, metadata, values, valid


def test_unknown_targets_remain_real_context_and_published_order_is_preserved(tmp_path, monkeypatch):
    root, _, metadata, expected, masks = _fixture(tmp_path, monkeypatch)
    items, receipt = data.load_dataset(root, "IEMOCAP", "train")
    assert len(items) == 2 and receipt["rows"] == 4
    assert receipt["known_supervised_rows"] == 2 and receipt["unknown_context_rows"] == 2
    assert receipt["unknown_supervised_rows"] == 0
    labels = torch.cat([item["labels"] for item in items])
    supervised = torch.cat([item["label_mask"] for item in items])
    assert labels.tolist() == [-1, 1, 2, -1]
    assert supervised.tolist() == [False, True, True, False]
    assert np.array_equal(items[0]["utterance_time_seconds"], metadata["timestamps"][:2])
    assert items[0]["utterance_ids"] == ["u0", "u1"]
    for name in expected:
        actual = torch.cat([item["features"][name] for item in items]).numpy()
        assert np.array_equal(actual, expected[name])
        assert np.array_equal(torch.cat([item["valid"][name] for item in items]).numpy(), masks[name])
    # Unknown supervision does not erase valid text/audio context at its position.
    assert items[0]["features"]["text"][0].abs().sum() > 0
    assert items[0]["features"]["audio"][0].abs().sum() > 0


def test_mixed_container_only_decodes_explicit_metadata_members(tmp_path, monkeypatch):
    root, metadata_path, _, _, _ = _fixture(tmp_path, monkeypatch)
    real_load = data.np.load
    requested = []

    class ProjectionSpy:
        def __init__(self, archive):
            self.archive = archive

        @property
        def files(self):
            return self.archive.files

        def __enter__(self):
            self.archive.__enter__()
            return self

        def __exit__(self, *args):
            return self.archive.__exit__(*args)

        def __getitem__(self, name):
            requested.append(name)
            assert name not in data.FORBIDDEN_MEMBERS
            return self.archive[name]

    def load(path, *args, **kwargs):
        result = real_load(path, *args, **kwargs)
        return ProjectionSpy(result) if Path(path) == metadata_path else result

    monkeypatch.setattr(data.np, "load", load)
    data.load_dataset(root, "IEMOCAP", "train")
    assert set(requested) == set(data.METADATA_MEMBERS)


@pytest.mark.parametrize("dataset,role", [("IEMOCAP", "test"), ("MELD", "test"),
                                         ("IEMOCAP", "Train"), ("other", "train")])
def test_invalid_roles_fail_before_any_manifest_or_archive_access(monkeypatch, dataset, role):
    monkeypatch.setattr(data, "_evidence", lambda: pytest.fail("Must reject before reading files"))
    with pytest.raises(ValueError, match="Train and Validation"):
        data.load_dataset("/does/not/exist", dataset, role)


def test_changed_shard_signature_is_not_silently_used(tmp_path, monkeypatch):
    root, _, _, _, _ = _fixture(tmp_path, monkeypatch)
    with (root / "own/IEMOCAP/audio/train.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="signature"):
        data.load_dataset(root, "IEMOCAP", "train")


def test_source_path_rejects_escape_and_arbitrary_recorded_locations(tmp_path):
    with pytest.raises(ValueError):
        data._source_path(tmp_path, "/somewhere/else/train.npz")
    with pytest.raises(ValueError, match="escaped"):
        data._source_path(tmp_path, data.HISTORICAL_ROOT / "../escape/train.npz")


def test_metadata_projection_rejects_official_features_and_cache_targets(tmp_path):
    for name in data.FORBIDDEN_MEMBERS:
        with pytest.raises(ValueError, match="Official feature or cache-label"):
            data._members(tmp_path / "train.npz", (name,), "0" * 64, metadata=True)


def test_duplicate_rebuilt_key_is_rejected():
    metadata = {"dialogue_id": np.array(["d", "d"]), "utterance_id": np.array(["u", "v"]),
                "source_utterance_index": np.array([0, 1])}
    shard = {"dialogue_id": np.array(["d", "d"]), "utterance_id": np.array(["u", "u"]),
             "source_utterance_index": np.array([0, 0]), "features": np.zeros((2, 1)), "valid": np.ones(2, bool)}
    with pytest.raises(ValueError, match="bijectively"):
        data._join(metadata, shard)


def test_changed_phase1_evidence_is_rejected_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "FEATURE_EVIDENCE.json"
    path.write_text('{"roles": {}}\n')
    monkeypatch.setattr(data, "PHASE1_EVIDENCE", path)
    with pytest.raises(ValueError, match="Phase 1 input audit signature"):
        data._evidence()
