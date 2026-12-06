from formal_modality_interference.infer import SPEC, adjusted_anchor, sample_keys, sha_json, utterance_key


def test_joint_anchor_is_independent_of_seed_and_version_input_order():
    d = "IEMOCAP"
    keys = [("1", "4", 0), ("1", "7", 1), ("2", "3", 0)]
    versions = [{"edited_sha256": b * 64} for b in "ecf"]
    assert adjusted_anchor(d, "text", keys[0], versions) == adjusted_anchor(d, "text", keys[0], versions[::-1])
    assert sample_keys(d, set(keys), 2) == sample_keys(d, keys[::-1], 2)
    assert len(sample_keys(d, keys, 20)) == 3


def test_exact_identity_includes_source_index_and_numeric_namespace():
    assert utterance_key((1, "4", 0)) == utterance_key(("1", 4, 0))
    assert utterance_key((1, "4", 0)) != utterance_key((1, "4", 1))
    assert sha_json({"a": 1, "b": 2}) == sha_json({"b": 2, "a": 1})


def test_requested_conditions_are_only_validation_and_frozen_anchors():
    assert "pitch_p3" not in SPEC["single"]["audio"] and len(SPEC["single"]["audio"]) == 6
    assert set(SPEC["joint"]) == {"TA", "TV", "AV", "TAV"}
    assert all({m: SPEC["joint"]["TAV"][m] for m in a} == a for a in SPEC["joint"].values())
    assert SPEC["role"] == "validation" and not SPEC["test_assets_allowed"]


def test_joint_gate_requires_both_four_condition_smoke_receipts(monkeypatch, tmp_path):
    import pytest
    from formal_modality_interference import infer

    def receipt(prefix):
        if prefix.name.startswith("MELD") and prefix.name.endswith("_smoke"):
            return {"joint_selection_sha256": "locked", "condition_counts": {"TA": 20, "TV": 20, "TAV": 20}}
        return {"joint_selection_sha256": "locked", "condition_counts": dict.fromkeys(SPEC["joint"], 20)}

    monkeypatch.setattr(infer, "check_finished", receipt)
    monkeypatch.setattr(infer, "file_sha", lambda _: "locked")
    infer.gate(tmp_path, "smoke")
    with pytest.raises(ValueError, match="Four joint smoke arms"):
        infer.gate(tmp_path, "joint")
    monkeypatch.setattr(infer, "check_finished", lambda _: {
        "joint_selection_sha256": "locked", "condition_counts": dict.fromkeys(SPEC["joint"], 20)
    })
    infer.gate(tmp_path, "joint")


def test_recovery_keeps_signed_complete_prediction_lines(tmp_path):
    import json
    from formal_modality_interference.infer import recovery_rows

    path = tmp_path / "single.partial"
    row = {"dataset": "MELD", "split": "validation", "seed": 20261203,
           "pair_id": "one", "model": "cmerc"}
    path.write_text(json.dumps(row) + "\n" + '{"dataset":')
    assert recovery_rows(path, "MELD", 20261203) == {("cmerc", "one"): row}
