"""Synthetic checks that V3-only has no legacy vector/acceptance fallback."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from . import independent as audit


REPO = Path(__file__).resolve().parents[1]


def track(value=3., mean=2.):
    return {"shot": 0, "start": 1, "stop": 4, "observed_frames": 2, "feature_frames": 2,
            "identity": [1., 0.], "identity_conflict": False,
            "frame_boxes": [[1, 0., 0., 10., 10.], [3, 0., 0., 10., 10.]],
            "scores": {name: {"mean": mean, "active_fraction": .9 if mean > 0 else .1}
                       for name in ("talknet", "light_asd")}}


def write_cache(path, record, value=3.):
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.full((len(record["tracks"]), 342), value, np.float32)
    items = [{**t, "feature": matrix[i]} for i, t in enumerate(record["tracks"])]
    np.savez_compressed(path, track_features=matrix, combined=audit.base.pool(items, record["selected"]["combined"]))
    record["feature_archive_sha256"] = audit.file_sha(path)
    path.with_suffix(".json").write_text(json.dumps(record))
    return matrix


@pytest.fixture
def planned(tmp_path, monkeypatch):
    protocol = audit.base.load_protocol(REPO)
    original, private = tmp_path / "original", tmp_path / "audit"
    original.mkdir()
    (original / "LOCKED_PROTOCOL.json").write_text(json.dumps(protocol))
    code = audit.core_signatures(REPO)
    protocol_sha = audit.file_sha(REPO / "meld_visual_reconstruction_v3/PROTOCOL.json")
    reference = {"core_code_sha256": code, "protocol_sha256": protocol_sha, "canonical_cases": 3,
                 "ordered_worker_artifact_digest": "fixture", "full_run_receipt_sha256": {},
                 "upstream_models": {name: {"checkpoint_sha256": name} for name in ("talknet", "light_asd")}}
    upstream = {"talknet": {"checkpoint_sha256": "talknet"}, "light_asd": {"weights": {"sha256": "light_asd"}}}

    class ForbiddenV0Features:
        def __getitem__(self, _):
            raise AssertionError("Independent builder tried to read V0 features")

    assets = {"rows": {}, "baseline": {}, "features": ForbiddenV0Features()}
    records = {}
    for split, numbers in (("train", [0, 1]), ("validation", [2])):
        assets["rows"][split], records[split] = [], []
        assets["baseline"][split] = {"v0_valid": np.array([i in (0, 2) for i in numbers])}
        for i in numbers:
            row = {"dataset": "MELD", "split": split, "dialogue_id": 42 if split == "train" else 44,
                   "utterance_id": i, "source_utterance_index": i, "utterance_index": i,
                   "speaker": "synthetic", "video_path": "synthetic.mp4", "video_sha256": str(i) * 64,
                   "media_start_seconds": 0., "media_end_seconds": 1.}
            selected = [] if i == 0 else [0]
            item = {**{k: row[k] for k in ("split", "dialogue_id", "utterance_id", "source_utterance_index", "speaker", "video_sha256")},
                    "original_valid": i in (0, 2), "input_sha256": "original-worker-signature",
                    "tracks": [track(mean=-2. if i == 0 else 2.)], "selected": {"combined": selected},
                    "methods": {"combined": {"accepted": True, "reason": "RETAIN_ORIGINAL_FROZEN_FEATURE",
                                                "route": "legacy_retained"}}, "frontends": {"standard": {}}}
            item["standard_tracks"] = deepcopy(item["tracks"])
            write_cache(audit.base.cache_path(original, row), item, value=i + 3.)
            assets["rows"][split].append(row)
            records[split].append(item)
    proof = {"ordered_worker_artifact_digest": "fixture", "full_run_receipt_sha256": {}}
    monkeypatch.setattr(audit, "_reference", lambda _: (reference, "reference-sha"))
    monkeypatch.setattr(audit.base, "upstream_receipts", lambda _: upstream)
    monkeypatch.setattr(audit, "collect_records", lambda *_args, **_kw: (deepcopy(records), deepcopy(proof)))
    plan = audit.plan_reconstruction(assets, original, private, REPO)
    return plan, assets, records


def complete_fixture(plan, mean=-2., value=42.):
    job = plan.jobs[0]
    record = {name: job.row[name] for name in ("split", "dialogue_id", "utterance_id", "source_utterance_index", "speaker", "video_sha256")}
    tracks = [track(mean=mean)]
    chosen, reason, decisions = audit._chosen(tracks, plan.protocol)
    record.update(input_sha256=job.input_sha256, tracks=tracks, frontends={"improved": {}},
                  selected={"combined": chosen}, methods={"combined": {"accepted": bool(chosen), "reason": reason,
                                                                           "route": "completed_improved", "decisions": decisions}})
    write_cache(Path(job.path), record, value)
    return record


def test_only_legacy_gated_standard_rejections_need_new_improved(planned):
    plan, _, raw = planned
    assert len(plan.jobs) == 1 and plan.jobs[0].row["utterance_id"] == 0
    assert plan.records["train"][0]["methods"]["combined"]["accepted"] is None
    assert "original_valid" not in plan.records["train"][0]
    assert raw["train"][0]["methods"]["combined"]["accepted"] is True
    assert plan.proof["historical_final_combined_feature_archives_opened"] == 0


def test_missing_completion_cannot_be_rejected_or_filled_from_v0(planned):
    plan, *_ = planned
    with pytest.raises(ValueError, match="completion missing"):
        audit.assemble_independent(plan)
    assert not (plan.private / "v3_only").exists()


def test_independent_rejection_survives_original_valid_and_never_uses_v0(planned):
    plan, *_ = planned
    complete_fixture(plan)
    result = audit.assemble_independent(plan)
    assert result["valid"]["train"].tolist() == [False, True]
    assert np.all(result["features"]["train"][0] == 0)
    np.testing.assert_array_equal(result["features"]["train"][1], np.full(342, 4., np.float32))
    assert result["manifest"]["independent_anonymous_links"]["donor_counts"] == {"train": 1, "validation": 1}


def test_new_improved_vector_and_exact_observed_frames_are_used(planned):
    plan, *_ = planned
    complete_fixture(plan, mean=2.)
    result = audit.assemble_independent(plan)
    np.testing.assert_array_equal(result["features"]["train"][0], np.full(342, 42., np.float32))
    row = result["records"]["train"][0]
    assert row["independent_source"] == "new_improved_completion"
    assert row["selected_denseface_frames"] == [{"track": 0, "frames": [1, 3], "times_seconds": [.04, .12]}]
    assert not np.load(plan.private / "v3_only/train.npz", allow_pickle=False)["human_approved"].any()


def test_raw_combined_must_match_independent_repool_not_a_retained_vector(tmp_path):
    item = {"tracks": [track()], "selected": {"combined": [0]}}
    path = tmp_path / "raw.npz"
    write_cache(path, item, 3.)
    matrix = audit._validate_pool(path, item, [0])
    np.savez_compressed(path, track_features=matrix, combined=np.full(342, 999., np.float32))
    with pytest.raises(ValueError, match="recomputed independent"):
        audit._validate_pool(path, item, [0])


def test_job_mutation_is_detected_before_inference(planned):
    plan, *_ = planned
    job = plan.jobs[0]
    altered = audit.CompletionJob({**job.row, "video_sha256": "changed"}, job.path, job.context, job.input_sha256)
    with pytest.raises(ValueError, match="input/code signature"):
        audit.complete_job(altered)


def test_completion_worker_runs_only_improved_and_frozen_score_helper(planned, monkeypatch):
    plan, *_ = planned
    calls = []

    class Frontend:
        def decode(self, row):
            calls.append("decode")
            return np.zeros((4, 4, 4, 3), np.uint8), np.zeros(2560, np.int16), None

        def tracks(self, frames, speaker, mode):
            calls.append(mode)
            return [track()], {}

    def score(tracks, audio):
        calls.append("frozen_score_tracks")
        tracks[0]["feature"] = np.full(342, 7., np.float32)

    monkeypatch.setattr(audit.base, "FRONTEND", Frontend(), raising=False)
    monkeypatch.setattr(audit.base, "PROTOCOL", plan.protocol, raising=False)
    monkeypatch.setattr(audit.base, "score_tracks", score)
    audit.complete_job(plan.jobs[0])
    assert calls == ["decode", "improved", "frozen_score_tracks"]
    item, vectors = audit._completion(plan.jobs[0])
    assert item["selected"]["combined"] == [0] and vectors[0, 0] == 7.


def test_completed_relaunch_preserves_first_receipt_timestamp(planned, monkeypatch):
    plan, *_ = planned
    complete_fixture(plan)

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs["initializer"] is audit.base.init_worker

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(audit, "ProcessPoolExecutor", Pool)
    first = audit.run_completions(plan, {}, REPO)
    path = plan.private / "completion_receipt_shard0.json"
    content = path.read_bytes()
    assert audit.run_completions(plan, {}, REPO) == first
    assert path.read_bytes() == content


def test_historical_cache_changes_fail_before_output(planned):
    plan, *_ = planned
    path = next(Path(p) for p in plan.source_cache_sha256 if p.endswith(".npz"))
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Historical raw cache changed"):
        audit.assemble_independent(plan)
