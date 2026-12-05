"""Check exact joins, truthful K counts, and synthetic joint assembly semantics."""

import itertools

import numpy as np
import pytest

from paired_inference.pipeline import Features, restrict_pair
from reports.formal_perturbation_protocol.audit_readiness import key, k_row, match_ids, overlap_row


def test_identity_and_joint_coverage_do_not_count_as_k():
    first = {"dialogue_id": 9, "utterance_id": 2, "source_utterance_index": 1}
    matching = {"dialogue_id": "9", "utterance_id": "2", "source_utterance_index": 1}
    reordered = dict(matching, source_utterance_index=2)
    common = match_ids([{key(first)}, {key(matching), key(reordered)}, {key(matching)}])
    row = overlap_row("MELD", "test_fixture", "TAV", ("mild", "pitch_p1", "blur_sigma2"), 4, common)
    assert row["component_intersection_utterances"] == 1
    assert row["utterances_with_k_ge_1"] == row["k1_utterances"] == row["distinct_versions"] == ""
    assert match_ids([{key(first)}, {key(reordered)}]) == set()


def test_k_publishes_distinct_versions_not_number_of_model_runs():
    ks = {("dialogue", "utt1", 0): 2, ("dialogue", "utt2", 1): 1}
    row = k_row("MELD", "test_fixture", "T", "mild", 4, 4, ks, "fixture")
    assert (row["k0_utterances"], row["k1_utterances"], row["k2_utterances"]) == (2, 1, 1)
    assert row["distinct_versions"] == 3
    assert row["completed_double_review_versions"] == 0
    assert row["status"] == "PENDING_HUMAN_REVIEW"


def lane(data):
    return Features(np.asarray(data, dtype=np.float32).reshape(-1, 1),
                    np.ones(3, dtype=np.bool_), np.array(["", "", ""]))


@pytest.mark.parametrize("contextual_audio,combination",
                         itertools.product([False, True], ["TA", "TV", "AV", "TAV"]))
def test_synthetic_joint_inputs_only_change_registered_lanes(contextual_audio, combination):
    modalities = {"T": "text", "A": "audio", "V": "visual"}
    changed = {modalities[letter] for letter in combination}
    clean = {mode: lane([1, 2, 3]) for mode in modalities.values()}
    inputs = {}
    for mode, x in clean.items():
        new = [4, 6, 7] if mode == "audio" and contextual_audio else [1, 6, 3]
        inputs[mode] = (x, lane(new) if mode in changed else x)
    base, edited, proof = restrict_pair(inputs, clean, 3, 1, changed, contextual_audio)
    for mode in clean:
        allowed = [0, 1, 2] if mode == "audio" and contextual_audio else [1]
        assert proof[mode]["changed_rows"] == (allowed if mode in changed else [])
        assert np.array_equal(base[mode].valid, edited[mode].valid)


def test_synthetic_joint_visual_invalid_target_rejected():
    clean = {mode: lane([1, 2, 3]) for mode in ("text", "audio", "visual")}
    invalid_visual = Features(np.array([[1.], [0.], [3.]], dtype=np.float32),
                              np.array([True, False, True]), np.array(["", "target_missing", ""]))
    inputs = {"text": (clean["text"], lane([1, 6, 3])),
              "audio": (clean["audio"], lane([4, 6, 7])),
              "visual": (clean["visual"], invalid_visual)}
    with pytest.raises(ValueError, match="changes availability"):
        restrict_pair(inputs, clean, 3, 1, {"text", "audio", "visual"}, True)
