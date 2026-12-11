"""Asset projection, frozen metadata and lazy crop integrity tests."""

from hashlib import sha256
import json

import numpy as np
import pytest

from meld_visual_reconstruction_v3 import assets


def source_row(split="train", dialogue=1, utterance=0):
    return {"dataset": "MELD", "split": split, "dialogue_id": dialogue,
            "utterance_id": utterance, "source_utterance_index": utterance + 3,
            "utterance_index": utterance, "speaker": "Joey", "video_path": "",
            "video_sha256": "", "media_start_seconds": None, "media_end_seconds": None,
            "label": "DO_NOT_RETURN", "text": "DO_NOT_RETURN", "label_mask": True}


def canonical(rows):
    return {"datasets": {"MELD": {"splits": {
        split: {"utterance_count": len([r for r in rows if r["split"] == split]),
                "dialogue_ids": sorted({r["dialogue_id"] for r in rows if r["split"] == split})}
        for split in assets.SPLITS}}}}


def write_rows(tmp_path, rows):
    path = tmp_path / "roster.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_roster_projection_is_label_and_text_free_and_grouping_is_dialogue_only(tmp_path, monkeypatch):
    rows = [source_row(), source_row(utterance=1), source_row("validation", dialogue=2),
            source_row("validation", dialogue=2, utterance=1)]
    monkeypatch.setattr(assets, "COUNTS", {"train": 2, "validation": 2})
    projected = assets.project_rows(write_rows(tmp_path, rows), canonical(rows))
    assert all(set(r) == set(assets.ROW_FIELDS) for block in projected.values() for r in block)
    assert "DO_NOT_RETURN" not in json.dumps(projected)
    assert assets.dialogue_group("train", 1) == assets.dialogue_group("train", "1")
    expected = int(sha256(f"{assets.GROUP_SEED}/train/1".encode()).hexdigest(), 16) % 5
    assert assets.dialogue_group("train", 1) == ("development" if expected == 0 else "confirmation")
    with pytest.raises(ValueError, match="Train/Validation"):
        assets.dialogue_group("forbidden", 1)


def test_roster_rejects_forbidden_split_before_dataset_filter(tmp_path, monkeypatch):
    row = source_row(split="forbidden")
    row["dataset"] = "OTHER"
    with pytest.raises(ValueError, match="forbidden split"):
        assets.project_rows(write_rows(tmp_path, [row]), {})


def test_roster_rejects_overlap_duplicates_and_media_signature_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "COUNTS", {"train": 1, "validation": 1})
    rows = [source_row(), source_row("validation", dialogue=1)]
    with pytest.raises(ValueError, match="overlap"):
        assets.project_rows(write_rows(tmp_path, rows), canonical(rows))
    rows = [source_row(), source_row()]
    with pytest.raises(ValueError, match="Duplicate"):
        assets.project_rows(write_rows(tmp_path, rows), canonical(rows))
    row = source_row()
    row["video_path"] = "unbound.mp4"
    with pytest.raises(ValueError, match="co-occur"):
        assets.project_rows(write_rows(tmp_path, [row]), {})


def crop_fixture(tmp_path, offsets=None):
    rows = [source_row(), source_row(utterance=1)]
    root = tmp_path / "crop"
    (root / "v2").mkdir(parents=True)
    path = root / "v2/000000.npz"
    np.savez(path, dialogue_id=[1, 1], utterance_id=[0, 1], source_utterance_index=[3, 4],
             offsets=np.array([0, 2, 2] if offsets is None else offsets, np.int64),
             gray=np.zeros((2, 64, 64), np.uint8), reasons=np.array(["", "NO_FACE"]),
             input_sha256=np.array(["", ""]))
    chunk = {"begin": 0, "end": 2, "members": {"v2": {
        "sha256": assets.file_sha(path), "reasons": {"": 1, "NO_FACE": 1}}}}
    chunk_path = root / "000000.json"
    chunk_path.write_text(json.dumps(chunk))
    receipt = {"chunks": [{"file": "000000.json", "sha256": assets.file_sha(chunk_path)}],
               "policies": {"v2": {"missing_reasons": {"NO_FACE": 1}, "accepted": 1}}}

    def signed(p, expected):
        if assets.file_sha(p) != expected:
            raise ValueError("signature mismatch")
        return p

    return root, rows, receipt, signed


def test_crop_index_is_lazy_and_does_not_load_gray_pixels(tmp_path, monkeypatch):
    root, rows, receipt, signed = crop_fixture(tmp_path)
    original = np.load

    class Reader:
        def __init__(self, path, **kwargs):
            self.archive = original(path, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.archive.close()

        def __getitem__(self, name):
            assert name != "gray", "Loader must inspect header without decompressing crop pixels"
            return self.archive[name]

    monkeypatch.setattr(assets.np, "load", Reader)
    index = assets.read_crop_index(root, receipt, "v2", rows, signed)
    assert index[(1, 0, 3)]["start"] == 0 and index[(1, 0, 3)]["stop"] == 2
    assert index[(1, 1, 4)]["reason"] == "NO_FACE"
    assert all(not isinstance(value, np.ndarray) for record in index.values() for value in record.values())


def test_crop_index_rejects_offsets_and_source_tampering(tmp_path):
    root, rows, receipt, signed = crop_fixture(tmp_path, offsets=[0, 1, 2])
    with pytest.raises(ValueError, match="offsets/validity"):
        assets.read_crop_index(root, receipt, "v2", rows, signed)
    path = root / "v2/000000.npz"
    with path.open("ab") as stream:
        stream.write(b"tampering")
    with pytest.raises(ValueError, match="signature"):
        assets.read_crop_index(root, receipt, "v2", rows, signed)


def test_feature_archive_preserves_exact_vectors_and_reindexes_without_supervision(tmp_path):
    rows = [source_row(), source_row(utterance=1)]
    x = np.zeros((2, 342), np.float32)
    x[1] = np.linspace(-1, 1, 342, dtype=np.float32)
    path = tmp_path / "features.npz"
    np.savez(path, dialogue_id=[1, 1], utterance_id=[1, 0], utterance_index=[1, 0],
             features=x, valid=[False, True], missing_reason=["NO_FACE", ""], input_sha256=["", ""],
             labels=np.array([object(), object()], object))
    # Labels remain unopenable under allow_pickle=False and must never be accessed.
    current, valid, reasons = assets._visual_archive(path, rows)
    np.testing.assert_array_equal(current, x[::-1])
    assert valid.tolist() == [True, False] and reasons.tolist() == ["", "NO_FACE"]


def test_feature_archive_rejects_nonzero_invalid_placeholder(tmp_path):
    rows = [source_row()]
    path = tmp_path / "features.npz"
    np.savez(path, dialogue_id=[1], utterance_id=[0], utterance_index=[0],
             features=np.ones((1, 342), np.float32), valid=[False], missing_reason=["NO_FACE"], input_sha256=[""])
    with pytest.raises(ValueError, match="features, mask"):
        assets._visual_archive(path, rows)


def test_official_mask_ignores_unreadable_labels_and_other_modalities(tmp_path):
    rows = [source_row(), source_row(utterance=1)]
    path = tmp_path / "official.npz"
    np.savez(path, dialogue_id=[1, 1], utterance_id=[1, 0], source_utterance_index=[4, 3],
             visual_valid=[True, False], labels=np.array([object()], object), text=np.array([object()], object))
    assert assets._official_mask(path, rows).tolist() == [False, True]
