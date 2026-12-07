"""Synthetic source-binding and E1 separation regressions; no real held-out data."""

import json

import numpy as np
import pytest

from cmerc_availability_aware_exploratory import data
from cmerc_availability_aware_indicator_screening.core import build_availability


KEYS = (("d1", "u0", 0), ("d2", "u1", 1), ("d3", "unknown", 2))


def row(seed=1, key=KEYS[0], condition="mild", c0=0.8, r0=1):
    return {"seed": seed, "dialogue_id": key[0], "utterance_id": key[1],
            "source_utterance_index": key[2], "condition": condition,
            "role": "primary", "k": 1, "c0": c0, "r0": r0,
            "js": 0.02, "drop": 0.1, "mu": 0.0, "delta": -0.03}


def cached(tmp_path, seed, rows):
    x, observed, _ = build_availability(rows, KEYS, seed)
    np.savez(tmp_path / f"MELD_{seed}_descriptive_indicators.npz", values=x, observed=observed)
    return x, observed


def test_job_retains_known_rows_and_observed_zero_without_imputing(tmp_path):
    rows = [row(), row(key=KEYS[1], condition="pitch_p1", c0=0.6, r0=0)]
    cached(tmp_path, 1, rows)
    original = {KEYS[0]: (0.8, 1), KEYS[1]: (0.6, 0)}
    job, x, observed, metadata, known = data._job("MELD", 1, rows, original, KEYS, tmp_path)
    assert job["keys"] == KEYS[:2]
    assert job["c0"].tolist() == [0.8, 0.6]
    assert job["r0"].tolist() == [1, 0]
    assert known.tolist() == [True, True, False]
    assert x[0, 2] == 0 and observed[0, 2]
    assert np.isnan(x[0, 5:]).all() and not observed[0, 5:].any()
    assert np.isnan(x[-1]).all() and not observed[-1].any()
    assert not any("e1" in name.lower() for name in job)


def test_canonical_availability_counts_unknown_without_a_fake_target(tmp_path):
    rows = [row()]
    x, observed = cached(tmp_path, 1, rows)
    _, _, _, metadata, known = data._job("MELD", 1, rows, {KEYS[0]: (0.8, 1)}, KEYS, tmp_path)
    public, private = data._availability("MELD", 1, KEYS, observed, metadata, known)
    none = next(r for r in public if r["type"] == "exclusive_pattern" and r["pattern"] == "NONE")
    assert none["n_utterances"] == 2 and none["n_known_label"] == 0
    assert none["canonical_denominator"] == 3 and none["unknown_label_rows"] == 2
    assert private[-1]["known_label"] is False
    assert all(not r["formally_approved"] and r["human_review_status"] == "PENDING_HUMAN_REVIEW" for r in private)
    assert all(r["status"] == data.STATUS for r in public)


def test_job_rejects_corrupted_or_changed_supervision(tmp_path):
    rows = [row(r0=0)]
    cached(tmp_path, 1, rows)
    with pytest.raises(ValueError, match="original Clean"):
        data._job("MELD", 1, rows, {KEYS[0]: (0.8, 1)}, KEYS, tmp_path)


def test_job_rejects_e1_carried_by_behavior_rows(tmp_path):
    rows = [{**row(), "e1": 0.7}]
    with pytest.raises(ValueError, match="E1 is forbidden"):
        data._job("MELD", 1, rows, {KEYS[0]: (0.8, 1)}, KEYS, tmp_path)


def test_changed_matrix_or_mask_cannot_override_signed_conditions(tmp_path):
    x, mask = cached(tmp_path, 1, [row()])
    x[0, 0] += 1
    path = tmp_path / "MELD_1_descriptive_indicators.npz"
    with pytest.raises(ValueError, match="differs"):
        data._cached_matrix(path, x, mask)
    x[0, 0] -= 1
    mask[0, 0] = False
    with pytest.raises(ValueError, match="differs"):
        data._cached_matrix(path, x, mask)


def frozen_fixture(tmp_path, monkeypatch):
    private = tmp_path / "formal_modality_interference/local/cmerc_availability_aware_indicator_screening"
    private.mkdir(parents=True)
    (private / "DESCRIPTIVE_CHECKPOINT.json").write_text("{}\n")
    (private / "asset.npz").write_bytes(b"signed fixture")
    protocol_raw = b'{"e2_training_allowed":false,"supervision":"PENDING_HUMAN_REVIEW"}\n'
    protocol = tmp_path / data.FORMAL_PROTOCOL
    protocol.write_bytes(protocol_raw)
    manifest = {"visual_version": "V0", "allowed_data_split": "validation",
                "human_review_status": "PENDING_HUMAN_REVIEW", "human_approved_versions": 0,
                "seeds": list(data.SEEDS), "test_data_accessed": False,
                "descriptive_checkpoint_sha256": data.sha((private / "DESCRIPTIVE_CHECKPOINT.json").read_bytes()),
                "private_output_sha256": {"asset.npz": data.sha(b"signed fixture")}}
    raw = json.dumps(manifest).encode()
    manifest_path = f"{data.OLD_REPORT}/DATA_SOURCE_MANIFEST.json"
    files = {manifest_path: raw, data.FORMAL_PROTOCOL: protocol_raw,
             f"{data.OLD_REPORT}/SHA256_MANIFEST.json": json.dumps({"files": {manifest_path: data.sha(raw)}}).encode()}
    monkeypatch.setattr(data, "_git", lambda repo, path: files[path])
    return private, files


def test_frozen_private_source_hashes_are_checked(tmp_path, monkeypatch):
    private, files = frozen_fixture(tmp_path, monkeypatch)
    manifest, location, signatures = data._frozen_archive(tmp_path, tmp_path)
    assert location == private and manifest["visual_version"] == "V0"
    (private / "asset.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset changed"):
        data._frozen_archive(tmp_path, tmp_path)


def test_working_formal_protocol_cannot_be_promoted(tmp_path, monkeypatch):
    frozen_fixture(tmp_path, monkeypatch)
    (tmp_path / data.FORMAL_PROTOCOL).write_text('{"e2_training_allowed":true}')
    with pytest.raises(ValueError, match="Working-tree formal protocol"):
        data._frozen_archive(tmp_path, tmp_path)


def test_published_source_manifest_mutation_is_rejected(tmp_path, monkeypatch):
    _, files = frozen_fixture(tmp_path, monkeypatch)
    files[f"{data.OLD_REPORT}/DATA_SOURCE_MANIFEST.json"] += b" "
    with pytest.raises(ValueError, match="source manifest SHA"):
        data._frozen_archive(tmp_path, tmp_path)


def input_fixture(tmp_path, monkeypatch, second_condition="pitch_p1"):
    monkeypatch.setattr(data, "DATASETS", ("MELD",))
    monkeypatch.setattr(data, "SEEDS", (1, 2))
    rows = [row(1), row(2), row(1, KEYS[1], "pitch_p1", 0.6, 0),
            row(2, KEYS[1], second_condition, 0.6, 0)]
    for seed in (1, 2):
        cached(tmp_path, seed, rows)
    signed = {"source_commit": "formal", "private_artifact_sha256": {"input": "signed"},
              "original_clean_inputs": {"target": "Clean correctness"}}
    monkeypatch.setattr(data, "_frozen_archive", lambda *_: ({"source": signed, "private_output_sha256": {}}, tmp_path, {}))
    monkeypatch.setattr(data, "load_behavior", lambda *_args, **_kw: ({"MELD": rows}, signed))
    endpoints = {key: value for key, value in zip(KEYS[:2], [(0.8, 1), (0.6, 0)])}
    monkeypatch.setattr(data, "full_original", lambda *_: ({"MELD": {1: endpoints, 2: endpoints}}, {"MELD": KEYS}))
    return signed


def test_load_inputs_has_no_e1_call_and_preserves_private_manifest(tmp_path, monkeypatch):
    input_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(data, "load_e1", lambda *_a, **_k: pytest.fail("E1 opened during input loading"))
    jobs, provenance, availability = data.load_inputs(tmp_path, tmp_path, tmp_path / "new")
    assert len(jobs) == 2 and len(availability) == 22
    assert provenance["e1_opened_during_behavior_loading"] is False
    assert provenance["formal_protocol_unchanged"] is True
    private_rows = [json.loads(line) for line in (tmp_path / "new/UTTERANCE_AVAILABILITY.jsonl").read_text().splitlines()]
    assert len(private_rows) == 6
    assert not any({"label", "r0", "c0", "e1"} & r.keys() for r in private_rows)


def test_cross_seed_condition_change_is_rejected_even_if_masks_equal(tmp_path, monkeypatch):
    input_fixture(tmp_path, monkeypatch, second_condition="pitch_m1")
    with pytest.raises(ValueError, match="changed across"):
        data.load_inputs(tmp_path, tmp_path, tmp_path / "new")


def test_separate_comparator_aligns_keys_and_verifies_clean_endpoints(tmp_path, monkeypatch):
    input_fixture(tmp_path, monkeypatch)
    jobs, provenance, _ = data.load_inputs(tmp_path, tmp_path, tmp_path / "new")
    def comparator(*args, **kwargs):
        expected = kwargs["expected_behavior"]
        assert len(expected["MELD"]) == 4
        assert {r["r0"] for r in expected["MELD"]} == {0, 1}
        return {"MELD": {seed: {KEYS[1]: 0.2, KEYS[0]: 0.9} for seed in (1, 2)}}, {"source": "signed E1"}
    monkeypatch.setattr(data, "load_e1", comparator)
    arrays, receipt = data.load_comparator(tmp_path, tmp_path, provenance, jobs)
    assert arrays["MELD"][1].tolist() == [0.9, 0.2]
    assert receipt["not_an_e2_input"] is True
    assert all("e1" not in job for job in jobs)


def test_comparator_cannot_score_an_unaligned_roster(tmp_path, monkeypatch):
    input_fixture(tmp_path, monkeypatch)
    jobs, provenance, _ = data.load_inputs(tmp_path, tmp_path, tmp_path / "new")
    monkeypatch.setattr(data, "load_e1", lambda *_a, **_k: ({"MELD": {1: {KEYS[0]: 0.9}, 2: {}}}, {}))
    with pytest.raises(ValueError, match="roster differs"):
        data.load_comparator(tmp_path, tmp_path, provenance, jobs)
