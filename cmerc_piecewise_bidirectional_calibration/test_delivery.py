"""Synthetic publication gates; opaque prediction bytes are never decoded."""

from copy import deepcopy
import hashlib
import json

import pytest

from . import delivery
from .protocol import STATUS, FORMAL, DATASETS, SEEDS


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+"\n")


def stage_fixture(path):
    path.mkdir()
    params={"status":STATUS,"fit_split":"validation","human_review_status":FORMAL,"beta":1,
            "test_assets_opened_before_freeze":False,"datasets":{}}
    write(path/"FROZEN_E2_PARAMETERS.json",params);parameter_sha=delivery.sha(path/"FROZEN_E2_PARAMETERS.json")
    write(path/"VALIDATION_EXECUTION_LOCK.json",{"code_sha256":{},"status":STATUS})
    freeze={"status":STATUS,"fit_split":"validation","parameters_sha256":parameter_sha,
            "test_assets_opened_before_freeze":False,"sealed_at_utc":"2026-12-08T00:00:00+00:00",
            "validation_execution_lock_sha256":delivery.sha(path/"VALIDATION_EXECUTION_LOCK.json")}
    write(path/"FREEZE_LOCK.json",freeze)
    predictions={}
    for dataset in DATASETS:
        for seed in SEEDS:
            key=f"{dataset}/{seed}";p=path/f"{dataset}_{seed}.npz"
            p.write_bytes(b"opaque sealed prediction payload "+key.encode())
            predictions[key]={"path":str(p),"sha256":delivery.sha(p),"n_rows":2,"available_rows":1,"row_keys_sha256":"a"*64}
    seal={"status":STATUS,"parameters_sha256":parameter_sha,"freeze_lock_sha256":delivery.sha(path/"FREEZE_LOCK.json"),
          "predictions":predictions,"labels_read_before_seal":False,"sealed_at_utc":"2026-12-08T00:01:00+00:00"}
    write(path/"PREDICTION_SEAL.json",seal);seal_sha=delivery.sha(path/"PREDICTION_SEAL.json")
    evaluation={"status":STATUS,"parameters_sha256":parameter_sha,"prediction_seal_sha256":seal_sha,
        "first_label_read_at_utc":"2026-12-08T00:02:00+00:00","prediction_sealed_at_utc":seal["sealed_at_utc"],
        "freeze_sealed_at_utc":freeze["sealed_at_utc"],"parameter_refits_on_test":0,"new_feature_selection_on_test":False}
    write(path/"TEST_EVALUATION_LOCK.json",evaluation)
    write(path/"TEST_LABEL_ACCESS_AUDIT.json",{k:v for k,v in evaluation.items() if k in {
        "status","parameters_sha256","prediction_seal_sha256","first_label_read_at_utc"}})
    availability=[{"status":STATUS,"dataset":"IEMOCAP","pattern":"NONE","n_utterances":1}]
    source={"status":STATUS,"labels_read":False,"synthetic":True}
    blind={"status":STATUS,"parameters_sha256":parameter_sha,"labels_opened":False,"source":source,"availability":availability}
    write(path/"BLIND_TEST_FEATURE_MANIFEST.json",blind)
    write(path/"BLIND_HANDOFF_LOCK.json",{"status":STATUS,"parameters_sha256":parameter_sha,"prediction_seal_sha256":seal_sha,
        "feature_manifest_sha256":delivery.sha(path/"BLIND_TEST_FEATURE_MANIFEST.json"),"labels_opened":False})
    validation={"status":STATUS,"per_seed":[],"summary":[],"source":{"synthetic":True},"reuse":{},
                "availability":[],"frozen_parameters":params,"freeze_lock":freeze,
                "private_fold_sha256":{},"test_assets_opened":False,"test_labels_opened":False}
    test={"status":STATUS,"per_seed":[],"summary":[],"reliability_bins":[],"source":source,"availability":availability,
          "evaluation":evaluation}
    write(path/"VALIDATION_AGGREGATE.json",validation);write(path/"TEST_AGGREGATE.json",test)
    return validation,test


def test_evaluation_gate_precedes_any_test_aggregate_read(tmp_path,monkeypatch):
    accessed=[]
    monkeypatch.setattr(delivery,"read",lambda path:accessed.append(str(path)))
    with pytest.raises(ValueError,match="evaluation lock"):
        delivery.load_sealed_stages(tmp_path)
    assert accessed==[]


def test_sealed_metadata_can_verify_opaque_predictions_without_decoding(tmp_path,monkeypatch):
    private=tmp_path/"private";stage_fixture(private)
    import numpy as np
    monkeypatch.setattr(np,"load",lambda *a,**k:pytest.fail("publication decoded Test probabilities"))
    stages=delivery.load_sealed_stages(private)
    assert stages[3]["first_label_read_at_utc"]=="2026-12-08T00:02:00+00:00"
    assert stages[5]["status"]==STATUS


@pytest.mark.parametrize("kind",["params","prediction","handoff","early_labels","refit","aggregate"])
def test_mutated_seal_or_stage_cannot_publish(tmp_path,kind):
    private=tmp_path/"private";stage_fixture(private)
    if kind=="params":
        (private/"FROZEN_E2_PARAMETERS.json").write_text("{}")
    elif kind=="prediction":
        next(private.glob("*.npz")).write_bytes(b"changed")
    elif kind=="handoff":
        row=delivery.read(private/"BLIND_HANDOFF_LOCK.json");row["feature_manifest_sha256"]="0"*64
        write(private/"BLIND_HANDOFF_LOCK.json",row)
    elif kind=="early_labels":
        for name in ("TEST_EVALUATION_LOCK.json","TEST_LABEL_ACCESS_AUDIT.json"):
            row=delivery.read(private/name);row["first_label_read_at_utc"]="2026-12-07T23:59:00+00:00";write(private/name,row)
    elif kind=="refit":
        row=delivery.read(private/"TEST_EVALUATION_LOCK.json");row["parameter_refits_on_test"]=1
        write(private/"TEST_EVALUATION_LOCK.json",row)
    else:
        row=delivery.read(private/"TEST_AGGREGATE.json");row["summary"]=[{"brier_mean":0}]
        write(private/"TEST_AGGREGATE.json",row)
    with pytest.raises(ValueError):delivery.load_sealed_stages(private)


def test_publisher_assembles_only_aggregate_tables_and_binds_notes(tmp_path,monkeypatch):
    private=tmp_path/"private";stage_fixture(private)
    formal=tmp_path/"formal_modality_interference/protocol.json";formal.parent.mkdir();formal.write_text("unchanged formal gate\n")
    monkeypatch.setattr(delivery.subprocess,"check_output",lambda *a,**k:formal.read_bytes())
    monkeypatch.setattr(delivery,"_coefficients",lambda *a:([{"status":STATUS,"feature":"alpha","mean":.1}],{}))
    (private/"RESEARCH_INTERPRETATION.md").write_text("Sealed aggregate scientific judgment.\n")
    captured={}
    monkeypatch.setattr(delivery,"publish",lambda *args:captured.update(args=args))
    manifest=delivery.publish_run(tmp_path,tmp_path,private)
    output,tables,frozen,published,bins,repo=captured["args"]
    assert output==tmp_path/"reports/cmerc_piecewise_bidirectional_calibration"
    assert "RELIABILITY_BINS.csv" in tables and "COEFFICIENT_STABILITY.csv" in tables
    assert frozen==(private/"FROZEN_E2_PARAMETERS.json").read_bytes()
    assert manifest["verification"]["publication_raw_test_labels_opened"] is False
    assert manifest["verification"]["publication_fit_calls"]==0
    assert "Sealed aggregate scientific judgment." in manifest["research_interpretation_markdown"]
    assert manifest["private_stage_sha256"]["RESEARCH_INTERPRETATION.md"]==delivery.sha(private/"RESEARCH_INTERPRETATION.md")
    assert all("path" not in row for row in manifest["sealed_prediction_hashes"].values())


def test_xml_handles_suite_root_and_reports_real_failures(tmp_path):
    path=tmp_path/"tests.xml";path.write_text('<testsuite tests="7" failures="1" errors="0" skipped="2"/>')
    assert delivery._xml(path)=={"tests":7,"failures":1,"errors":0,"skipped":2}


def test_naive_timeline_is_rejected():
    with pytest.raises(ValueError,match="timezone"):delivery._time("2026-12-08T00:00:00")


def test_tuple_column_provenance_matches_exact_json_semantics():
    assert delivery.same_json({"columns":(1,6,11)},{"columns":[1,6,11]})
    assert not delivery.same_json({"columns":(1,6,11)},{"columns":[1,6,12]})
