"""Aggregate composition and no per-case source membership publication checks."""

import json

import numpy as np
import pytest

from .run import LOCKED_FILES, _coverage, build_feature_tables, freeze_policy, public_independent_proof


def fixture():
    old = np.array([True, True, False, False])
    new = np.array([True, False, True, False])
    bundle = {"assets": {"baseline": {s: {"v0_valid": old} for s in ("train", "validation")}},
              "labels": {s: np.array([0, 0, 1, 1]) for s in ("train", "validation")}}
    return bundle, {"valid": {s: new for s in ("train", "validation")}}


def test_uniform_coverage_reports_losses_without_inheriting_v0_acceptance():
    rows = _coverage(*fixture())
    common = [r for r in rows if r["record_type"] == "uniform_coverage"]
    assert all((r["accepted"], r["new_vs_v0"], r["lost_vs_v0"], r["reused_v0_rows"]) == (2, 1, 1, 0) for r in common)
    emotions = [r for r in rows if r["record_type"] == "uniform_missingness_by_emotion" and r["split"] == "train"]
    assert sum(r["total"] for r in emotions) == 4 and sum(r["accepted"] for r in emotions) == 2
    assert all(r["coverage"] is None for r in emotions if r["total"] == 0)


def test_public_proof_preserves_digest_without_individual_cache_membership(tmp_path):
    (tmp_path / "v3_only").mkdir()
    (tmp_path / "v3_only/manifest.json").write_text("{}")
    original = {"independent_completion_npz_sha256": {"completions/train/1_2_3.npz": "sha"}, "accepted": 2}
    out = public_independent_proof(original, tmp_path)
    assert "independent_completion_npz_sha256" in original
    assert "1_2_3" not in json.dumps(out)
    assert out["completion_artifact_hash_summary"]["files"] == 1 and out["accepted"] == 2


def _complete_toy():
    rng = np.random.default_rng(113)
    bundle = {"assets": {"rows": {}, "features": {}, "baseline": {}}, "official": {}, "labels": {}}
    independent = {"features": {}, "valid": {}, "records": {}}
    for split, n, offset in (("train", 14, 0), ("validation", 7, 100)):
        rows = [{"split": split, "dialogue_id": offset + i, "utterance_id": 0,
                 "source_utterance_index": 0} for i in range(n)]
        old_mask, new_mask, official_mask = (np.ones(n, bool) for _ in range(3))
        old_mask[-2] = False
        new_mask[0] = False
        official_mask[-1] = False
        x = rng.uniform(0., 1., (n, 342)).astype(np.float32)
        new = x + rng.uniform(0., .01, x.shape).astype(np.float32)
        official = x.astype(np.float64) * 2.
        x[~old_mask], new[~new_mask], official[~official_mask] = 0., 0., 0.
        bundle["assets"]["rows"][split] = rows
        bundle["assets"]["features"][split] = x
        bundle["assets"]["baseline"][split] = {"v0_valid": old_mask}
        bundle["official"][split] = {"features": official, "valid": official_mask}
        bundle["labels"][split] = np.arange(n) % 7
        independent["features"][split] = new
        independent["valid"][split] = new_mask
        independent["records"][split] = [dict(row) for row in rows]
    return bundle, independent


def test_real_composition_keeps_B_feature_and_linear_cohorts_identical(tmp_path):
    from .report import PUBLIC, publish
    bundle, independent = _complete_toy()
    tables, linear = build_feature_tables(bundle, independent)
    paired = next(r for r in tables["OFFICIAL_V3_FEATURE_COMPARISON"]
                  if r["record_type"] == "paired_summary" and r["split"] == "train"
                  and r["cohort"] == "all_joint_valid" and r["right"] == "v3")
    probes = [r for r in linear if r["comparison"] == "B_official_v3"]
    assert all(r["train_n"] == paired["n_rows"] == 12 and r["validation_n"] == 5 for r in probes)
    assert all(r["status"] == "completed" for r in linear)
    publish(tmp_path, tables, {"run_status": "synthetic_fixture"})
    assert {p.name for p in tmp_path.iterdir()} == set(PUBLIC)
    assert not any(r.get("record_type") == "dimension_pair" and r["n_rows"] == 0
                   for r in tables["V0_V3_FEATURE_COMPARISON"])


def test_composition_rejects_independent_row_permutation_before_any_fit():
    bundle, independent = _complete_toy()
    independent["records"]["train"][:2] = independent["records"]["train"][1::-1]
    with pytest.raises(ValueError, match="identities/order"):
        build_feature_tables(bundle, independent)


def test_freeze_is_idempotent_and_refuses_changed_numeric_definitions(tmp_path):
    package, private = tmp_path / "package", tmp_path / "private"
    package.mkdir()
    for name in LOCKED_FILES:
        (package / name).write_text(name)
    first = freeze_policy(private, package)
    assert freeze_policy(private, package) == first
    (package / "statistics.py").write_text("changed after observing results")
    with pytest.raises(ValueError, match="frozen"):
        freeze_policy(private, package)
    assert (private / "audit_code_snapshot/statistics.py").read_text() == "statistics.py"
