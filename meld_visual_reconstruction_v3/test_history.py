"""Synthetic history authentication, subset validity and public privacy tests."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from meld_visual_reconstruction_v3 import history


def example(tmp_path, monkeypatch):
    root = tmp_path / "source"
    directory = root / history.PRIVATE_ROOT
    directory.mkdir(parents=True)
    assets = {"rows": {"validation": [
        {"dialogue_id": 100 + i, "utterance_id": 0, "source_utterance_index": i,
         "speaker": "privateSpeaker" + str(i), "video_sha256": str(i) * 64} for i in range(2)]},
        "baseline": {"validation": {"v0_valid": np.array([False, True]), "v2_valid": np.array([True, True]),
                                     "v0_reasons": np.array(["NO_VERIFIED_SPEAKER_SHOT", ""]),
                                     "v2_reasons": np.array(["", ""])}}}
    old = []
    for i, row in enumerate(assets["rows"]["validation"]):
        arms = {}
        for name in ("v0", "v2"):
            accepted = i == 1 or name == "v2"
            track = {"track": 0, "shot": 0, "frames": 10, "expected_role": row["speaker"],
                     "nearest_role": row["speaker"], "target_cosine": .8, "target_margin": .3,
                     "identity_agreement": 1., "mouth_activity": 2., "av_sync": .12 if i == 0 else .3,
                     "av_sync_pairs": 9, "av_lag_frames": -1 if i == 0 else 0,
                     "decision": "ACCEPTED" if accepted else "INSUFFICIENT_AUDIOVISUAL_SYNC"}
            arms[name] = {"reason": "" if accepted else "NO_VERIFIED_SPEAKER_SHOT", "tracks": [track],
                          "selected": [{"frame": 0, "box": [0., 0., 10., 10.]}] if accepted else []}
        old.append({**{k: row[k] for k in history.KEY_FIELDS}, "video_sha256": row["video_sha256"],
                    "arms": arms, "counts": dict(zip(history.FRONTEND_FIELDS, [10, 10, 10, 10, 0, 1], strict=True))})
    details = b"".join((json.dumps(row) + "\n").encode() for row in old)
    details_sha = sha256(details).hexdigest()
    receipt = {"dataset": "MELD", "split": "validation", "test_accessed": False, "rows": 2,
               "details_sha256": details_sha, "new_v2_count": 1,
               "diagnostics": {"replayed_cases": 2, "replayed_newly_accepted": 1, "replayed_changed_incumbent": 0,
                               "track_decisions": {arm: dict(Counter(r["arms"][arm]["tracks"][0]["decision"] for r in old))
                                                   for arm in ("v0", "v2")}}}
    receipt_raw = json.dumps(receipt).encode()
    receipt_sha = sha256(receipt_raw).hexdigest()
    (directory / "receipt.json").write_bytes(receipt_raw)
    (directory / "diagnostics.jsonl").write_bytes(details)
    monkeypatch.setattr(history, "RECEIPT_SHA", receipt_sha)
    monkeypatch.setattr(history, "DETAILS_SHA", details_sha)
    monkeypatch.setattr(history, "EXPECTED_CASES", 2)
    monkeypatch.setattr(history, "EXPECTED_POPULATION", 2)
    public = json.dumps({"stage_receipts": {"matcher": {"sha256": receipt_sha}}}).encode()
    monkeypatch.setattr(history.subprocess, "check_output", lambda *_args, **_kwargs: public)
    records = {"train": [{"private_train": True}], "validation": [
        {**{k: row[k] for k in history.KEY_FIELDS}, "methods": {"combined": {"accepted": i == 0}}}
        for i, row in enumerate(assets["rows"]["validation"])]}
    return root, assets, old, records


def test_authenticate_project_attach_and_public_cross_tables(tmp_path, monkeypatch):
    root, assets, old, records = example(tmp_path, monkeypatch)
    original = deepcopy(records)
    copied, proof = history.annotate_history(assets, records, root, tmp_path)
    assert records == original
    assert copied["train"] == records["train"]
    assert copied["validation"][0]["historical_matcher_diagnostics"]["arms"]["v2"]["selected_frames_count"] == 1
    assert "selected" not in copied["validation"][0]["historical_matcher_diagnostics"]["arms"]["v2"]
    assert proof["historical_diagnostic_cases"] == 2 and proof["not_complete_population"]
    assert proof["selected_subset_original_failure_cases"] == proof["selected_subset_new_combined_recovered_from_v0"] == 1
    assert proof["selected_subset_new_combined_recovery_fraction"] == 1.
    sync_row = next(row for row in proof["historical_track_decision_sync_cross"]
                    if row["arm"] == "v0" and row["historical_track_decision"] == "INSUFFICIENT_AUDIOVISUAL_SYNC")
    assert sync_row["av_sync"]["median"] == .12
    assert sync_row["sync_bands"]["0_10_to_below_0_15"] == 1
    assert sync_row["av_lag_frame_counts"] == {"-1": 1}
    assert sync_row["new_combined_accepted"] is True
    assert proof["matching_accuracy"] is proof["population_recovery_estimate"] is None
    public = json.dumps(proof, allow_nan=False)
    assert "privateSpeaker" not in public and "dialogue_id" not in public and "video_sha256" not in public
    assert "not a random or complete" in proof["scope_limitation"]


@pytest.mark.parametrize("name", ["receipt.json", "diagnostics.jsonl"])
def test_broken_hash_chain_rejects_before_parsing_tampered_private_file(tmp_path, monkeypatch, name):
    root, assets, _, _ = example(tmp_path, monkeypatch)
    (root / history.PRIVATE_ROOT / name).write_bytes(b"not valid JSON")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        history.load_history(root, tmp_path, assets)


def test_public_manifest_must_authenticate_the_pinned_receipt(tmp_path, monkeypatch):
    root, assets, _, _ = example(tmp_path, monkeypatch)
    monkeypatch.setattr(history.subprocess, "check_output", lambda *_a, **_k: b'{"stage_receipts":{"matcher":{"sha256":"wrong"}}}')
    with pytest.raises(ValueError, match="public manifest"):
        history.load_history(root, tmp_path, assets)


@pytest.mark.parametrize("change,match", [("label", "unexpected fields or supervision"),
                                         ("media", "row/media signature"),
                                         ("foreign_key", "row/media signature"),
                                         ("track_text", "track fields or supervision"),
                                         ("target_role", "expected speaker"),
                                         ("nonfinite", "Nonfinite"),
                                         ("selected", "final acceptance")])
def test_projection_blocks_foreign_identities_supervision_and_invalid_diagnostics(tmp_path, monkeypatch, change, match):
    _, assets, old, _ = example(tmp_path, monkeypatch)
    row = deepcopy(old[0])
    if change == "label":
        row["label"] = 4
    elif change == "media":
        row["video_sha256"] = "changed"
    elif change == "foreign_key":
        row["dialogue_id"] = 999999
    elif change == "track_text":
        row["arms"]["v0"]["tracks"][0]["text"] = "sensitive text"
    elif change == "target_role":
        row["arms"]["v0"]["tracks"][0]["expected_role"] = "other"
    elif change == "nonfinite":
        row["arms"]["v0"]["tracks"][0]["av_sync"] = np.nan
    else:
        row["arms"]["v0"]["selected"] = [{"frame": 0, "box": [0., 0., 1., 1.]}]
    known = {history.row_key(r): r for r in assets["rows"]["validation"]}
    with pytest.raises(ValueError, match=match):
        history._project(row, known)


def test_current_frozen_mask_drift_or_missing_current_case_is_rejected(tmp_path, monkeypatch):
    root, assets, _, records = example(tmp_path, monkeypatch)
    verified = history.load_history(root, tmp_path, assets)
    assets["baseline"]["validation"]["v0_valid"][0] = True
    with pytest.raises(ValueError, match="authenticated V0/V2 masks"):
        history.load_history(root, tmp_path, assets)
    records["validation"].pop()
    with pytest.raises(ValueError, match="omit selected historical cases"):
        history.attach_history(records, verified)


def test_attach_and_summary_reject_other_splits(tmp_path, monkeypatch):
    root, assets, _, records = example(tmp_path, monkeypatch)
    verified = history.load_history(root, tmp_path, assets)
    records["forbidden"] = []
    with pytest.raises(ValueError, match="explicit Train/Validation"):
        history.attach_history(records, verified)
    with pytest.raises(ValueError, match="explicit Train/Validation"):
        history.summarize_history(verified, assets, records)
