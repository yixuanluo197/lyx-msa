import hashlib
from pathlib import Path

import numpy as np
import pytest

from paired_inference.manifest import checked_file, validate_manifest
from paired_inference.pipeline import Features, eligibility, restrict_pair


def lane(points, mask):
    return Features(np.asarray(points, dtype=np.float32).reshape(-1, 1), np.array(mask, dtype=np.bool_),
                    np.where(mask, "", "missing_target"))


def fixture():
    clean = lane([1, 2, 0], [True, True, False])
    audio = lane([1, 2, 3], [True, True, True])
    text = lane([1, 2, 3], [True, True, True])
    return {"visual": clean, "audio": audio, "text": text}


def test_non_target_rejection_does_not_block_other_modality():
    clean = fixture()
    lanes = {mode: (value, value) for mode, value in clean.items()}
    lanes["visual"] = clean["visual"], lane([0, 2, 0], [False, True, False])
    lanes["text"] = clean["text"], lane([4, 2, 3], [True, True, True])
    first, changed, stats = restrict_pair(lanes, clean, 3, 0, ["text"], False)
    assert np.array_equal(changed["visual"].values, first["visual"].values)
    assert stats["text"]["changed_rows"] == [0]
    with pytest.raises(ValueError, match="changes availability"):
        restrict_pair(lanes, clean, 3, 0, ["visual"], False)


def test_context_dependency_only_allowed_for_meld_audio():
    clean = fixture()
    lanes = {mode: (value, value) for mode, value in clean.items()}
    lanes["audio"] = clean["audio"], lane([4, 5, 6], [True, True, True])
    _, _, stats = restrict_pair(lanes, clean, 3, 0, ["audio"], True)
    assert stats["audio"]["changed_rows"] == [0, 1, 2]
    with pytest.raises(ValueError, match="dependency range"):
        restrict_pair(lanes, clean, 3, 0, ["audio"], False)


@pytest.mark.parametrize("condition", [["visual"], ["text", "visual"], ["audio", "visual"], ["text", "audio", "visual"]])
def test_any_visual_condition_filters_to_both_observed(condition):
    pristine, corrupt = fixture(), fixture()
    corrupt["visual"] = lane([0, 2, 0], [False, True, False])
    mask = eligibility(condition, [True, True, True], pristine, corrupt)
    assert mask.tolist() == [False, True, False]


def test_relative_input_and_sha(tmp_path):
    path = tmp_path / "utterance.txt"
    path.write_bytes(b"a")
    digest = hashlib.sha256(b"a").hexdigest()
    assert checked_file(tmp_path, {"path": "utterance.txt", "sha256": digest}) == path
    for bad_path in ("../secret.txt", "/etc/passwd"):
        with pytest.raises(ValueError, match="portable path"):
            checked_file(tmp_path, {"path": bad_path, "sha256": digest})
    with pytest.raises(ValueError, match="SHA-256 changed"):
        checked_file(tmp_path, {"path": "utterance.txt", "sha256": "0" * 64})


def test_portable_manifest_example():
    import json

    path = Path(__file__).resolve().parents[1] / "example_manifest.json"
    value = json.loads(path.read_bytes())
    assert validate_manifest(value) == {0: 0}
    value["rows"][1]["corrupted"]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="untargeted input"):
        validate_manifest(value)
