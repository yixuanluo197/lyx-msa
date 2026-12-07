"""Regression checks for the stopped workflow and aggregate publication."""

import json

import numpy as np
import pytest

from . import run


def test_review_receipt_cannot_silently_change(tmp_path):
    source = tmp_path / "review.csv"
    source.write_text("decision\n\n")
    record = {"committed_evidence_tip": run.BASE, "visual_version": "V0",
              "allowed_splits": ["validation"], "human_approved_versions_found": 0,
              "review_files": [{"path": source.name, "sha256": run.sha(source.read_bytes()),
                                "both_approved": 0, "both_decisions_filled": 0}],
              "formal_asset_indices": []}
    receipt = tmp_path / "receipt.json"
    run.dump(receipt, record)
    assert run.verify_precheck(receipt, tmp_path)[0] == record
    source.write_text("decision\nyes\n")
    with pytest.raises(ValueError, match="source changed"):
        run.verify_precheck(receipt, tmp_path)


@pytest.mark.parametrize("field,value", [("visual_version", "V3"),
                                          ("allowed_splits", ["train", "validation"]),
                                          ("human_approved_versions_found", 1)])
def test_stopped_workflow_requires_matching_precheck(tmp_path, field, value):
    record = {"committed_evidence_tip": run.BASE, "visual_version": "V0",
              "allowed_splits": ["validation"], "human_approved_versions_found": 0}
    record[field] = value
    path = tmp_path / "receipt.json"
    run.dump(path, record)
    with pytest.raises(ValueError, match="zero-approval V0"):
        run.verify_precheck(path, tmp_path)


def test_e1_metrics_do_not_change_behavior_or_clean_endpoint():
    keys = [("d", str(i), i) for i in range(4)]
    endpoints = dict(zip(keys, [(0.9, 1), (0.8, 0), (0.7, 1), (0.6, 0)]))
    before = endpoints.copy()
    a = run.baseline_scores("MELD", 1, endpoints, dict.fromkeys(keys, 0.1), {"full": set(keys)})
    b = run.baseline_scores("MELD", 1, endpoints, dict.fromkeys(keys, 0.9), {"full": set(keys)})
    assert endpoints == before
    assert a[0] == b[0]
    assert a[1]["nll"] != b[1]["nll"]


def test_sample_std_across_five_seeds():
    rows = [{"dataset": "MELD", "scope": "full", "model": "E0", "n_evaluable": 4,
             **dict.fromkeys(("brier", "nll", "ece15", "auroc", "auprc"), value)}
            for value in [1, 2, 3, 4, 5]]
    result, = run.aggregate_scores(rows)
    assert result["n_seeds"] == 5
    assert result["brier_mean"] == 3
    assert result["brier_std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))


def test_full_is_not_invented_before_screening():
    records = {name: (family, features) for name, family, features in run.schemes()}
    assert len(records) == 24
    assert len([name for name in records if name.startswith("single:")]) == 12
    assert records["Full_E2"][1] is None
    assert records["combination:screened"][1] is None


def test_csv_blocked_values_are_blank_instead_of_zero(tmp_path):
    target = tmp_path / "stopped.csv"
    run.write_csv(target, [{"model": "E2", "status": run.BLOCKED, "brier": None}])
    assert target.read_text().splitlines()[1].endswith(run.BLOCKED + ",")


def test_csv_uses_git_clean_lf_line_endings(tmp_path):
    target = tmp_path / "summary.csv"
    run.write_csv(target, [{"status": run.BLOCKED, "score": None}])
    assert b"\r" not in target.read_bytes()


def test_json_cannot_publish_nonfinite_values(tmp_path):
    with pytest.raises(ValueError):
        run.dump(tmp_path / "nonfinite.json", {"value": float("nan")})


def test_relative_output_publication_hashes_exact_bytes(tmp_path, monkeypatch):
    package = tmp_path / "cmerc_availability_aware_indicator_screening"
    package.mkdir()
    for name in ("README.md", "PROTOCOL.json", "run.py"):
        (package / name).write_text("fixture\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "render_report", lambda *_: "Blocked audit\n")
    checkpoint = {"manifest": {"status": run.BLOCKED},
                  "tables": {"MODALITY_AVAILABILITY.csv": [{"n": 0}],
                             "MODEL_COMPARISON.csv": [{"brier": None}]}}
    run.publish(run.Path("reports/audit"), checkpoint, tmp_path)
    inventory = json.loads((tmp_path / "reports/audit/SHA256_MANIFEST.json").read_text())["files"]
    for name, digest in inventory.items():
        assert run.sha((tmp_path / name).read_bytes()) == digest


def test_private_conditions_retain_strengths_without_copying_labels(tmp_path):
    row = {"seed": 1, "dialogue_id": "d", "utterance_id": "u", "source_utterance_index": 0,
           "condition": "strong", "role": "auxiliary", "k": 2, "c0": 0.8,
           "js": 0.1, "drop": 0.2, "mu": 0, "delta": -0.1, "r0": 1, "e1": 0.9}
    rows = {"IEMOCAP": [row], "MELD": [{**row, "condition": "TAV"}]}
    path = run.save_conditions(rows, tmp_path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1 and records[0]["condition"] == "strong"
    assert records[0]["delta_absolute"] == 0.1
    assert not {"label", "r0", "e1"} & records[0].keys()
