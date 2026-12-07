"""Paired comparisons and exploratory publication regressions."""

import csv
import json

import numpy as np
import pytest

from . import analysis, protocol, report


def test_models_are_predeclared_and_full_excludes_redundant_absolute():
    specs = protocol.specs()
    assert len(specs) == 27
    assert sum(not s["sensitivity"] for s in specs.values()) == 23
    assert sum(s["family"] == "single" for s in specs.values()) == 12
    assert len(specs["Full_E2"]["columns"]) == 12
    assert not set(specs["Full_E2"]["columns"]) & {4,9,14}
    assert protocol.route_name(specs["Text_JS"]["columns"]) == "Text"
    assert protocol.route_name(specs["JS+mu"]["columns"]) == "Any"


def fake_job():
    x=np.full((8,15),np.nan);mask=np.zeros(x.shape,dtype=bool)
    x[:4,:5]=0.;mask[:4,:5]=True
    x[4:,5:10]=0.;mask[4:,5:10]=True
    c0=np.array([.6,.6,.7,.7,.6,.6,.7,.7]);y=np.array([1,0,1,0,1,0,1,0])
    return {"dataset":"MELD","seed":1,"c0":c0,"r0":y,"features":x,"observed":mask}


def test_single_feature_uses_same_route_bias_and_fallback():
    job=fake_job();c0=job["c0"]
    p=c0.copy();p[:4]=.5
    bias=c0.copy();bias[:4]=.55
    predictions={name:c0.copy() for name in ["Bias_only","Bias_only_Text","Bias_only_Audio","Bias_only_Visual"]}
    predictions["Bias_only_Text"]=bias;predictions["Text_JS"]=p
    rows,_,_=analysis.evaluate(job,predictions,{},c0)
    own=next(r for r in rows if r["model"]=="Text_JS" and r["scope"]=="active_subset")
    assert own["matched_bias"]=="Bias_only_Text" and own["n_evaluable"]==4
    expected=analysis.score(job["r0"][:4],p[:4])["brier"]-analysis.score(job["r0"][:4],bias[:4])["brier"]
    assert own["delta_brier_vs_matched_bias"]==pytest.approx(expected)
    predictions["Text_JS"][4]=.1
    with pytest.raises(ValueError,match="falling back"):
        analysis.evaluate(job,predictions,{},c0)


def test_baseline_available_even_if_bias_not_estimable():
    job=fake_job()
    rows,_,_=analysis.evaluate(job,{"Bias_only":None},{},job["c0"])
    own=next(r for r in rows if r["model"]=="E0" and r["scope"]=="full_validation")
    assert own["execution_status"]=="OK"
    assert own["brier"] is not None and own["delta_brier_vs_matched_bias"] is None


def test_gain_requires_both_means_and_four_of_five():
    rows=[]
    for seed in range(5):
        row={"dataset":"MELD","seed":seed,"model":"Text_JS","scope":"full_validation",
             "family":"single","route":"Text","matched_bias":"Bias_only_Text",
             "n_evaluable":20,"n_active":10,"n_fallback":10,"execution_status":"OK",
             **dict.fromkeys(protocol.METRICS,.3)}
        row.update({f"delta_{m}_vs_matched_bias":-.01 for m in protocol.METRICS})
        rows.append(row)
    result,=analysis.summarize_models(rows)
    assert result["descriptive_gain"] and result["brier_improved_seeds"]==5
    rows[0]["delta_nll_vs_matched_bias"]=.1
    result,=analysis.summarize_models(rows)
    assert not result["descriptive_gain"] and result["nll_improved_seeds"]==4
    rows[1]["delta_nll_vs_matched_bias"]=.01
    result,=analysis.summarize_models(rows)
    assert not result["descriptive_gain"]


def test_coefficient_seed_means_are_not_pooled_as_iid_observations():
    fits=[("MELD",seed,"Text_JS",(0,),[{"intercept":0.,"coefficients":[float(seed)]},
                                      {"intercept":0.,"coefficients":[float(seed)+2]}]) for seed in range(5)]
    rows=analysis.coefficient_summary(fits)
    row=next(r for r in rows if r["record_type"]=="across_seed_fold_means" and r["feature"]=="Text_JS")
    assert row["n_seeds"]==5
    assert row["mean"]==3
    assert row["std"]==pytest.approx(np.std([1,2,3,4,5],ddof=1))


def test_csv_lf_blank_unestimable_and_status(tmp_path):
    path=tmp_path/"aggregate.csv"
    report.write_csv(path,[{"status":protocol.STATUS,"brier":None}])
    assert b"\r" not in path.read_bytes()
    row,=list(csv.DictReader(path.open()))
    assert row["brier"]=="" and row["status"]==protocol.STATUS


def test_complete_publication_preserves_unreviewed_status_and_hashes(tmp_path,monkeypatch):
    package=tmp_path/"cmerc_availability_aware_exploratory";package.mkdir()
    for name in ("README.md","PROTOCOL.json","__init__.py"):
        (package/name).write_text("fixture\n")
    per_seed=[];availability=[]
    for dataset in protocol.DATASETS:
        for seed in protocol.SEEDS:
            for model,spec in protocol.specs().items():
                for scope in ("full_validation","active_subset"):
                    per_seed.append({"dataset":dataset,"seed":seed,"model":model,"scope":scope,
                        "family":spec["family"],"route":protocol.route_name(spec["columns"]),
                        "matched_bias":protocol.bias_name(protocol.route_name(spec["columns"])),
                        "n_evaluable":20,"n_active":10,"n_fallback":10,"execution_status":"OK",
                        "status":protocol.STATUS,**dict.fromkeys(protocol.METRICS,.3),
                        **{f"delta_{m}_vs_matched_bias":-.01 for m in protocol.METRICS}})
            availability.extend([{"dataset":dataset,"seed":seed,"type":"modality_union","pattern":mode,
                                  "n_utterances":10,"canonical_denominator":20} for mode in ("text","audio","visual")])
            availability.append({"dataset":dataset,"seed":seed,"type":"exclusive_pattern","pattern":"NONE",
                                 "n_utterances":5,"canonical_denominator":20})
    summary=analysis.summarize_models(per_seed)
    tables={"PER_SEED_METRICS.csv":per_seed,"MODEL_COMPARISON.csv":summary,
            "FEATURE_ABLATIONS.csv":summary,"MODALITY_AVAILABILITY.csv":availability,
            "COEFFICIENT_STABILITY.csv":[{"status":protocol.STATUS}],"COMBINATION_COMPARISON.csv":[]}
    checkpoint={"tables":tables,"manifest":{"verification":{"fixture":True},
                "research_interpretation_markdown":"Supplemental judgment.\n"},"fold_designs":{}}
    monkeypatch.chdir(tmp_path)
    report.publish(protocol_path:=report.Path("reports/audit"),checkpoint,tmp_path)
    required={"FINAL_REPORT.md","FEATURE_ABLATIONS.csv","MODEL_COMPARISON.csv","PER_SEED_METRICS.csv",
              "COEFFICIENT_STABILITY.csv","MODALITY_AVAILABILITY.csv","EXPLORATORY_STATUS.json",
              "DATA_SOURCE_MANIFEST.json","SHA256_MANIFEST.json"}
    assert required <= {p.name for p in protocol_path.iterdir()}
    state=json.loads((protocol_path/"EXPLORATORY_STATUS.json").read_text())
    assert state["formal_human_review_status"]==protocol.FORMAL
    assert not state["final_claim_allowed"] and not state["test_accessed"]
    assert protocol.STATUS in (protocol_path/"FINAL_REPORT.md").read_text()
    assert not (protocol_path/"FINAL_REPORT.md").read_bytes().endswith(b"\n\n")
    inventory=json.loads((protocol_path/"SHA256_MANIFEST.json").read_text())["files"]
    for name,digest in inventory.items():
        assert report.sha((tmp_path/name).read_bytes())==digest
