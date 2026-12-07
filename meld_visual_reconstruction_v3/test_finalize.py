"""Synthetic completeness, immutable export, and independent donor checks."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from . import finalize
from .assets import SPLITS


RULES = {"donor_minimum_mean_logit": 1., "donor_minimum_active_fraction": .75,
         "minimum_distinct_other_utterances": 2, "minimum_cosine": .62,
         "minimum_other_speaker_margin": .1, "minimum_either_model_active_fraction": .3,
         "same_utterance_donors_forbidden": True}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def full_fixture(tmp_path):
    from .run import signature

    assets = {"rows": {}, "baseline": {}, "features": {}}
    records, membership = {}, {i: 0 for i in range(4)}
    protocol_sha, code_sha = "protocol-fixture", {name + ".py": "code-fixture" for name in finalize.CORE}
    upstream = {"talknet": {"checkpoint_sha256": "t" * 64}, "light_asd": {"weights": {"sha256": "l" * 64}}}
    for split in SPLITS:
        rows = [{"dataset": "MELD", "split": split, "dialogue_id": i + (0 if split == "train" else 20),
                 "utterance_id": i, "source_utterance_index": i, "utterance_index": i,
                 "speaker": "synthetic-speaker", "video_sha256": "f" * 64,
                 "video_path": "synthetic.mp4", "media_start_seconds": 0., "media_end_seconds": 1.}
                for i in range(4)]
        assets["rows"][split] = rows
        assets["baseline"][split] = {"v0_valid": np.array([True, False, False, False]),
                                      "official_valid": np.array([False, True, False, True])}
        features = np.zeros((4, 342), np.float32)
        features[0] = np.arange(342, dtype=np.float32) + .125
        assets["features"][split] = features
        records[split] = []
        for i, row in enumerate(rows):
            accepted = {"talknet": i == 1, "light_asd": i == 1, "combined": i in (0, 2)}
            case = {name: row[name] for name in ("split", "dialogue_id", "utterance_id", "source_utterance_index", "speaker", "video_sha256")}
            case.update(original_valid=i == 0, input_sha256=signature(row, protocol_sha, code_sha, upstream),
                        methods={name: {"accepted": valid, "reason": "ASD_CONSENSUS" if valid else "NO_STABLE_TRACK",
                                        "route": "legacy_retained" if name == "combined" and i == 0 else "standard"}
                                 for name, valid in accepted.items()}, tracks=[], selected={"combined": []})
            path = finalize._case_path(tmp_path, row)
            path.parent.mkdir(parents=True, exist_ok=True)
            values = {name: np.full(342, 2. + i, np.float32) if valid and i else np.zeros(342, np.float32)
                      for name, valid in accepted.items()}
            np.savez_compressed(path, **values)
            case["feature_archive_sha256"] = finalize.file_sha(path)
            write_json(path.with_suffix(".json"), case)
            records[split].append(case)
            shard = int(sha256(f"{split}/{finalize.row_key(row)}".encode()).hexdigest(), 16) % 4
            membership[shard] += 1
    for shard in range(4):
        write_json(tmp_path / f"full_receipt_shard{shard}.json", {
            "phase": "full", "limit": None, "shard_index": shard, "num_shards": 4,
            "completed": membership[shard], "code_sha256": code_sha, "protocol_sha256": protocol_sha})
    return assets, records, tmp_path, protocol_sha, code_sha, upstream


def collect(fixture):
    assets, _, private, protocol, code, upstream = fixture
    return finalize.collect_records(assets, private, protocol, code, upstream, expected_total=8)


def test_full_receipts_and_all_canonical_cache_signatures_are_required(full_fixture):
    records, proof = collect(full_fixture)
    assert proof["canonical_cases"] == 8 and proof["every_canonical_case_verified"]
    assert [finalize.row_key(r) for r in records["train"]] == [(i, i, i) for i in range(4)]
    (full_fixture[2] / "full_receipt_shard3.json").unlink()
    with pytest.raises(ValueError, match="Full run incomplete"):
        collect(full_fixture)


@pytest.mark.parametrize("change", ["limit", "completed", "protocol_sha256", "code_sha256"])
def test_bounded_incomplete_or_different_protocol_receipt_fails(full_fixture, change):
    path = full_fixture[2] / "full_receipt_shard0.json"
    data = json.loads(path.read_bytes())
    data[change] = 1 if change == "limit" else data["completed"] + 1 if change == "completed" else "different"
    write_json(path, data)
    with pytest.raises(ValueError):
        collect(full_fixture)


def test_shard_total_is_not_enough_if_membership_counts_differ(full_fixture):
    private = full_fixture[2]
    paths = [private / f"full_receipt_shard{i}.json" for i in range(4)]
    receipts = [json.loads(path.read_bytes()) for path in paths]
    donor = next(i for i, r in enumerate(receipts) if r["completed"] > 0)
    receiver = (donor + 1) % 4
    receipts[donor]["completed"] -= 1
    receipts[receiver]["completed"] += 1
    for path, value in zip(paths, receipts, strict=True):
        write_json(path, value)
    with pytest.raises(ValueError, match="actual deterministic shard membership"):
        collect(full_fixture)


@pytest.mark.parametrize("change", ["missing", "input", "archive", "method", "identity", "order"])
def test_missing_rows_are_never_silently_exported_as_rejections(full_fixture, change):
    assets, records, private, *_ = full_fixture
    row = assets["rows"]["train"][0]
    path = finalize._case_path(private, row)
    case = deepcopy(records["train"][0])
    if change == "missing":
        path.unlink()
    elif change == "archive":
        with path.open("ab") as stream:
            stream.write(b"unexpected mutation")
    elif change == "order":
        assets["rows"]["train"].reverse()
    else:
        if change == "input":
            case["input_sha256"] = "different"
        elif change == "method":
            del case["methods"]["talknet"]
        else:
            case["speaker"] = "different"
        write_json(path.with_suffix(".json"), case)
    with pytest.raises(ValueError):
        collect(full_fixture)


def track(identity, mean=2., active=.9, conflict=False):
    return {"identity": list(identity), "identity_conflict": conflict,
            "scores": {name: {"mean": mean, "active_fraction": active} for name in ("talknet", "light_asd")}}


def case(utterance, identity=(1., 0.), *, accepted=True, speaker="synthetic", tracks=None):
    return {"split": "train", "dialogue_id": 42, "utterance_id": utterance, "speaker": speaker,
            "tracks": tracks if tracks is not None else [track(identity)],
            "selected": {"combined": [0] if accepted else []},
            "methods": {"combined": {"accepted": accepted, "reason": "ASD_CONSENSUS" if accepted else "NO_CONSENSUS"}}}


def test_donors_are_other_utterances_and_do_not_recursively_bootstrap():
    first = case(0)
    # One different source utterance is insufficient, even if the donor array
    # also contains the target itself.
    donor = {name: first[name] for name in ("split", "dialogue_id", "utterance_id", "speaker")} | {"identity": [1., 0.]}
    other = {**donor, "utterance_id": 1}
    assert finalize.anonymous_rescue(first, [donor, other], RULES)[0] is None
    angle = lambda degrees: (np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees)))
    records = {"train": [case(0), case(1), case(2, angle(50), accepted=False), case(3, angle(65), accepted=False)], "validation": []}
    original = deepcopy(records)
    result, proof = finalize.apply_anonymous_links(records, {"anonymous_dialogue_link": RULES})
    assert records == original
    assert result["train"][2]["methods"]["combined"]["route"] == "anonymous_dialogue"
    assert not result["train"][3]["methods"]["combined"]["accepted"]
    assert proof["donor_counts"] == {"train": 2} and proof["rescued"] == {"train": 1}


def test_one_normalized_multitrack_donor_per_utterance_and_conflict_rejection(monkeypatch):
    selected = case(0, tracks=[track([1., 0.]), track([.8, .6])])
    selected["selected"]["combined"] = [0, 1]
    incompatible = case(1, tracks=[track([1., 0.]), track([0., 1.])])
    incompatible["selected"]["combined"] = [0, 1]
    observed = []

    def rescue(_case, donors, _rules):
        observed.extend(deepcopy(donors))
        return None, "TOY_NO_RESCUE"

    monkeypatch.setattr(finalize, "anonymous_rescue", rescue)
    _, proof = finalize.apply_anonymous_links({"train": [selected, incompatible, case(2, accepted=False)], "validation": []},
                                              {"anonymous_dialogue_link": RULES})
    assert len(observed) == 1
    np.testing.assert_allclose(observed[0]["identity"], np.array([.9, .3]) / np.linalg.norm([.9, .3]))
    assert proof["incompatible_donor_utterances"] == {"train": 1}


def test_other_speaker_margin_and_model_activity_are_enforced():
    weak = case(4, accepted=False, tracks=[track([1., 0.], active=.29)])
    ambiguous = case(5, accepted=False)
    records = {"train": [case(0), case(1), case(2, speaker="different"), weak, ambiguous], "validation": []}
    result, proof = finalize.apply_anonymous_links(records, {"anonymous_dialogue_link": RULES})
    assert not result["train"][-1]["methods"]["combined"]["accepted"]
    assert not result["train"][-2]["methods"]["combined"]["accepted"]
    assert proof["rescued"] == {}


@pytest.mark.parametrize("change", ["dialogue", "split", "speaker"])
def test_anonymous_donors_cannot_cross_dialogue_split_or_canonical_speaker(change):
    first, second, target = case(0), case(1), case(2, accepted=False)
    records = {"train": [first, second, target], "validation": []}
    if change == "dialogue":
        second["dialogue_id"] += 1
    elif change == "split":
        records["train"].remove(second)
        second["split"] = "validation"
        records["validation"].append(second)
    else:
        second["speaker"] = "different"
    updated, proof = finalize.apply_anonymous_links(records, {"anonymous_dialogue_link": RULES})
    assert not updated["train"][-1]["methods"]["combined"]["accepted"]
    assert proof["rescued"] == {}


def test_rejected_pass_reason_is_normalized_without_changing_acceptance():
    record = case(0, accepted=False)
    record["methods"]["combined"].update(reason="ASD_ACTIVE_TRACK", decisions=[
        {"model": "talknet", "reason": "NO_CONFIDENT_ACTIVE_SPEAKER"},
        {"model": "light_asd", "reason": "ASD_ACTIVE_TRACK"}])
    result, proof = finalize.normalize_diagnostics({"train": [record], "validation": []})
    corrected = result["train"][0]["methods"]["combined"]
    assert not corrected["accepted"] and corrected["reason"] == "INCOMPLETE_MODEL_CONSENSUS"
    assert corrected["worker_reported_reason"] == "ASD_ACTIVE_TRACK"
    assert record["methods"]["combined"]["reason"] == "ASD_ACTIVE_TRACK"
    assert proof["preserved_decision_failure_reasons"] == {"NO_CONFIDENT_ACTIVE_SPEAKER": 1}


def test_shot_annotation_includes_empty_shots_and_preserves_all_selection():
    item = case(1)
    item["selected"] = {"talknet": [0], "light_asd": [0], "combined": [0]}
    item["features"] = {"combined": np.arange(342, dtype=np.float32)}
    item["frontends"] = {"standard": {"decoded_frames_25fps": 20, "cut_frames": [5, 12], "shots": 3,
        "track_diagnostics": [
            {"raw_track": 0, "shot": 0, "start": 0, "stop": 5, "usable_track": 0, "reason": "ASD_CANDIDATE_TRACK"},
            {"raw_track": 1, "shot": 1, "start": 5, "stop": 7, "reason": "SHORT_OR_FRAGMENTED_TRACK"},
            {"raw_track": 2, "shot": 1, "start": 8, "stop": 10, "reason": "CROP_OR_IDENTITY_ALIGNMENT_FAILED"}]}}
    item["methods"]["combined"]["decisions"] = [{"shot": 0, "reason": "ASD_ACTIVE_TRACK", "track": 0}]
    result = finalize.annotate_shots({"train": [item], "validation": []})["train"][0]
    shots = result["per_frontend_shot_diagnostics"]["standard"]["shots"]
    assert [(s["start"], s["stop"]) for s in shots] == [(0, 5), (5, 12), (12, 20)]
    assert shots[1]["short_tracks"] == shots[1]["alignment_failed_tracks"] == 1
    assert shots[2]["raw_tracks"] == shots[2]["usable_tracks"] == 0
    assert shots[2]["reason"] == "NO_ALIGNED_TRACK_OBSERVED"
    assert shots[0]["asd_selection_diagnostics"]["combined"]["status"] == "RECORDED"
    assert result["methods"] == item["methods"] and result["selected"] == item["selected"]
    np.testing.assert_array_equal(result["features"]["combined"], item["features"]["combined"])
    assert "per_frontend_shot_diagnostics" not in item


def test_missing_standard_combined_decisions_are_explicit_and_no_frontend_is_not_fabricated():
    item = case(0, accepted=False)
    stats = {"decoded_frames_25fps": 5, "cut_frames": [], "shots": 1, "track_diagnostics": []}
    item["frontends"] = {"standard": deepcopy(stats), "improved": deepcopy(stats)}
    output = finalize.annotate_shots({"train": [item, case(1)], "validation": []})["train"]
    standard = output[0]["per_frontend_shot_diagnostics"]["standard"]["shots"][0]
    assert standard["asd_selection_diagnostics"]["combined"]["status"] == "UNRECORDED_STANDARD_COMBINED_DECISIONS"
    assert output[1]["per_frontend_shot_diagnostics"] == {}


def test_invalid_cut_or_cross_shot_track_metadata_fails_closed():
    item = case(0)
    item["frontends"] = {"standard": {"decoded_frames_25fps": 10, "cut_frames": [5], "shots": 2,
        "track_diagnostics": [{"raw_track": 0, "shot": 0, "start": 2, "stop": 6,
                               "reason": "SHORT_OR_FRAGMENTED_TRACK"}]}}
    with pytest.raises(ValueError, match="crosses"):
        finalize.annotate_shots({"train": [item], "validation": []})
    item["frontends"]["standard"]["cut_frames"] = [5, 5]
    with pytest.raises(ValueError, match="boundaries"):
        finalize.annotate_shots({"train": [item], "validation": []})


def test_export_preserves_original_bits_independent_masks_and_all_pending(full_fixture):
    assets, records, private, *_ = full_fixture
    original_json = {str(p): p.read_bytes() for p in (private / "cases").rglob("*.json")}
    inventory = finalize.export_features(assets, records, private)
    assert len(inventory) == 6
    diagnostic = inventory["features/combined/train.npz"]["feature_diagnostics"]
    assert diagnostic["nonfinite_values"] == 0 and diagnostic["all_invalid_rows_zero"]
    assert diagnostic["newly_accepted"] == diagnostic["retained_original"] == 1
    assert diagnostic["groups"]["newly_accepted"]["vector_mean"]["p50"] == 4.
    assert diagnostic["groups"]["newly_accepted"]["vector_std"]["max"] == 0.
    with np.load(private / "features/combined/train.npz", allow_pickle=False) as data:
        assert data["features"][0].tobytes() == assets["features"]["train"][0].tobytes()
        assert data["valid"].tolist() == [True, False, True, False]
        assert data["original_common_valid"].tolist() == [False, False, False, False]
        assert data["features"].dtype == np.float32
        assert np.all(data["features"][~data["valid"]] == 0)
        assert not data["human_approved"].any() and data["candidate"].all()
        assert set(data["human_review_status"]) == {finalize.PENDING}
        assert set(data["status"]) == {"candidate"}
        assert data["missing_reason"][0] == "" and data["missing_reason"][1] == "NO_STABLE_TRACK"
    assert finalize.export_features(assets, records, private) == inventory
    assert original_json == {str(p): p.read_bytes() for p in (private / "cases").rglob("*.json")}


def test_anonymous_export_uses_chosen_cached_track_not_rejected_pool(full_fixture):
    assets, records, private, *_ = full_fixture
    row, item = assets["rows"]["train"][1], records["train"][1]
    path = finalize._case_path(private, row)
    with np.load(path, allow_pickle=False) as old:
        values = {name: old[name] for name in old.files}
    values["combined"] = np.zeros(342, np.float32)
    values["track_features"] = np.stack([np.full(342, 7., np.float32), np.full(342, 11., np.float32)])
    np.savez_compressed(path, **values)
    item["feature_archive_sha256"] = finalize.file_sha(path)
    item["methods"]["combined"].update(accepted=True, route="anonymous_dialogue", reason="ANONYMOUS_DIALOGUE_ASD_LINK")
    item["selected"]["combined"], item["tracks"] = [1], [track([1., 0.]), track([1., 0.])]
    finalize.export_features(assets, records, private)
    with np.load(private / "features/combined/train.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["features"][1], np.full(342, 11., np.float32))
        assert data["feature_source"][1] == "cached_anonymous_track"


def test_existing_candidate_is_verified_and_never_overwritten(full_fixture):
    assets, records, private, *_ = full_fixture
    finalize.export_features(assets, records, private)
    path = private / "features/combined/train.npz"
    with np.load(path, allow_pickle=False) as current:
        arrays = {name: current[name] for name in current.files}
    arrays["features"][0, 0] += 1.
    np.savez_compressed(path, **arrays)
    changed_sha = finalize.file_sha(path)
    with pytest.raises(ValueError, match="refusing overwrite"):
        finalize.export_features(assets, records, private)
    assert finalize.file_sha(path) == changed_sha


@pytest.mark.parametrize("failure", ["missing_record", "zero", "nonfinite", "lost_original", "missing_rejected_pool"])
def test_bad_new_features_or_incomplete_masks_stop_before_any_export(full_fixture, failure):
    assets, records, private, *_ = full_fixture
    if failure == "missing_record":
        records["train"].pop()
    elif failure == "lost_original":
        records["train"][0]["methods"]["combined"]["accepted"] = False
    else:
        path = finalize._case_path(private, assets["rows"]["train"][1])
        with np.load(path, allow_pickle=False) as current:
            arrays = {name: current[name] for name in current.files}
        if failure == "missing_rejected_pool":
            del arrays["combined"]  # This method is rejected, but its output must still exist.
        else:
            arrays["talknet"][:] = 0. if failure == "zero" else np.nan
        np.savez_compressed(path, **arrays)
        records["train"][1]["feature_archive_sha256"] = finalize.file_sha(path)
    with pytest.raises(ValueError):
        finalize.export_features(assets, records, private)
    assert not (private / "features").exists()


def test_empty_feature_diagnostics_have_no_fabricated_quantiles():
    values = finalize._feature_diagnostics(np.zeros((2, 342), np.float32),
                                          np.zeros(2, dtype=bool), np.ones(2, dtype=bool))
    assert values["groups"]["accepted"]["n_vectors"] == 0
    assert all(v is None for v in values["groups"]["accepted"]["l2_norm"].values())
    assert values["lost_original"] == 2


def test_synthetic_cli_connects_authenticated_export_history_review_and_seven_reports(full_fixture, monkeypatch):
    from . import history, review, run
    from .assets import GROUP_SEED
    from .report import PUBLIC

    assets, _, private, protocol_sha, code_sha, upstream = full_fixture
    assets["manifest"] = {"source_sha256": {}, "coverage": {}, "media_availability": {}}
    for split in SPLITS:
        base = assets["baseline"][split]
        base["v0_reasons"] = np.where(base["v0_valid"], "", "NO_STABLE_FACE")
        base["v2_valid"] = base["v0_valid"].copy()
        base["v2_reasons"] = base["v0_reasons"].copy()
    protocol = {"anonymous_dialogue_link": RULES, "group_seed": GROUP_SEED,
                "targets": {"train": 4, "validation": 4}, "fps": 25, "sample_rate": 16000}
    write_json(private / "LOCKED_PROTOCOL.json", protocol)
    actual_collect, actual_file_sha = finalize.collect_records, finalize.file_sha
    monkeypatch.setattr(finalize, "collect_records", lambda *args: actual_collect(*args, expected_total=8))
    monkeypatch.setattr(finalize, "file_sha", lambda p: protocol_sha if Path(p).name == "PROTOCOL.json" else actual_file_sha(p))
    monkeypatch.setattr(finalize, "COUNTS", {"train": 4, "validation": 4})
    monkeypatch.setattr(finalize, "load_assets", lambda *_: assets)
    monkeypatch.setattr(finalize, "core_signatures", lambda *_: code_sha)
    monkeypatch.setattr(finalize, "_execution_metadata", lambda *_: {"code_snapshot_sha256": code_sha})
    monkeypatch.setattr(finalize, "_upstream_provenance", lambda *_: {"talknet": {}, "light_asd": {}})
    monkeypatch.setattr(run, "load_protocol", lambda *_: protocol)
    monkeypatch.setattr(run, "upstream_receipts", lambda *_: upstream)
    monkeypatch.setattr(history, "annotate_history", lambda _assets, rows, *_: (deepcopy(rows), {"selected_subset_only": True}))
    reviewed = []

    def prepare(_assets, rows, _protocol, destination):
        assert destination == private
        reviewed.append(rows)
        return {"annotations_received": 0, "reviewers_completed": 0, "manual_status": "not_estimable",
                "manual_estimate": {"n": 0, "estimate": None, "confidence_interval": None}}

    monkeypatch.setattr(review, "prepare_review", prepare)
    output = private / "public"
    monkeypatch.setattr(sys, "argv", ["finalize", "--source-root", str(private), "--private", str(private), "--output", str(output)])
    finalize.main()
    assert reviewed and all((output / name).is_file() for name in PUBLIC)
    saved = json.loads((private / "postprocess/SUMMARY_CHECKPOINT.json").read_bytes())
    assert len(saved["manifest"]["private_feature_archives"]) == 6
    assert saved["manifest"]["new_visual_feature_extraction_this_round"] is True
    assert saved["manifest"]["finalization_additional_denseface_extraction"] == 0
    assert saved["quality"]["manual_estimate"]["estimate"] is None
    assert saved["quality"]["technical_diagnostics"]["historical_matcher_diagnostics"]["selected_subset_only"]
    assert "FINAL_TEST_ONLY.json" in json.dumps(saved["manifest"]["access_incident"])
    assert "test_accessed" not in saved["manifest"]
    assert len((private / "postprocess/rows.jsonl").read_text().splitlines()) == 8
