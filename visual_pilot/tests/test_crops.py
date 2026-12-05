import json

import numpy as np
import pytest

from visual_pilot.crops import balance_roster, pack_crop_result


def test_balanced_roster_balances_labels_and_dialogues_deterministically():
    candidates = [
        {"dialogue_id": dialogue, "utterance_id": dialogue * 8 + label,
         "source_utterance_index": label, "label": label}
        for dialogue in range(16) for label in range(4)
    ]
    selected = balance_roster(candidates, "MELD")
    assert selected == balance_roster(list(reversed(candidates)), "MELD")
    assert len(selected) == 50
    assert len({row["utterance_id"] for row in selected}) == 50
    assert sorted(sum(row["label"] == label for row in selected) for label in range(4)) == [12, 12, 13, 13]
    assert len({row["dialogue_id"] for row in selected}) == 16


def _crop_fixture():
    requested = {"rows": [
        {"case_id": "synthetic-1", "dataset": "MELD", "role": "validation", "dialogue_id": 1,
         "utterance_id": 2, "source_utterance_index": 0, "speaker": "fixture",
         "video_sha256": "synthetic-fixture-digest", "media_start_seconds": None, "label": 1},
    ]}
    result = [(np.zeros((2, 64, 64), dtype=np.uint8),
               {"case_id": "synthetic-1", "speaker": "fixture", "missing_reason": "",
                "frame_indices": [1, 3], "sampled_frames": 4, "fps": 8,
                "video_sha256": "synthetic-fixture-digest"})]
    return requested, result


def test_crops_store_same_identity_and_whole_clip_relative_sample_times(tmp_path):
    request, result = _crop_fixture()
    output = tmp_path / "fixture.npz"
    pack_crop_result(request, result, {}, output)
    with np.load(output, allow_pickle=False) as stored:
        assert stored["frame_indices"].tolist() == [1, 3]
        assert stored["frame_times_s"].tolist() == [0.125, 0.375]
        assert stored["offsets"].tolist() == [0, 2]
    receipt = json.loads(output.with_suffix(".json").read_bytes())
    assert receipt["clean_crop_repeat_bitwise_equal"] and not receipt["test_inputs_opened"]


def test_crops_reject_mismatched_selected_speaker(tmp_path):
    request, result = _crop_fixture()
    result[0][1]["speaker"] = "some-other-role"
    with pytest.raises(ValueError, match="Clean Visual QC failed"):
        pack_crop_result(request, result, {}, tmp_path / "fixture.npz")
