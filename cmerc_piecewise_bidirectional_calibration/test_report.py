"""Synthetic aggregate publication only; no original Test assets or labels."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from . import report
from .protocol import STATUS, FORMAL, DATASETS, SEEDS


def bins_fixture():
    rows=[]
    for dataset in DATASETS:
        for seed in SEEDS:
            for method_index, model in enumerate(report.TEST_MODELS):
                for index in range(15):
                    n=0 if index in {2,13} else 2
                    center=(index+.5)/15
                    confidence=n*center
                    correct=min(n,max(0,round(n*center+.03*method_index)))
                    rows.append({"dataset":dataset,"seed":seed,"model":model,"bin":index,
                                 "n":n,"sum_confidence":confidence,"sum_correct":correct,"status":STATUS})
    return rows


def fixture(repo):
    package=repo/"cmerc_piecewise_bidirectional_calibration";package.mkdir()
    for name in ("__init__.py","README.md","PROTOCOL.json"):
        (package/name).write_text("fixture\n")
    frozen={"status":STATUS,"fit_split":"validation","beta":1,"human_review_status":FORMAL,
            "test_assets_opened_before_freeze":False,"datasets":{}}
    validation=[];per_seed=[];test=[]
    for dataset in DATASETS:
        frozen["datasets"][dataset]={"selected_method":"D_mu",
            "selection":{"validated_incremental_method":False,"reason":"no_method_passed; prespecified_exploratory_fallback"},
            "seeds":{str(seed):{"piecewise":{"l2_penalty":.03,"alpha":.1,"coefficients":[.1]*6}} for seed in SEEDS}}
        for model_index, model in enumerate(("Piecewise_Bias","Piecewise_D_only","Piecewise_mu_only","Piecewise_D_mu",
                                             "Logit_Bias","Logit_D_only","Logit_mu_only","Logit_D_mu")):
            for scope in ("full_validation","active_subset"):
                validation.append({"dataset":dataset,"model":model,"scope":scope,"status":STATUS,"n_evaluable":20,
                    "brier_mean":.2+.001*model_index,"brier_std":.01,"nll_mean":.6+.002*model_index,"nll_std":.02,
                    "delta_brier_vs_bias_mean":.001*model_index,"delta_nll_vs_bias_mean":.002*model_index,
                    "delta_brier_vs_logit_mean":-.001,"delta_nll_vs_logit_mean":-.002,
                    "brier_improved_seeds_vs_bias":2,"nll_improved_seeds_vs_bias":2,
                    "brier_improved_seeds_vs_logit":3,"nll_improved_seeds_vs_logit":3,
                    "gain_vs_bias":False,"gain_vs_logit":False,"descriptive_gain":False})
                for seed in SEEDS:
                    per_seed.append({"dataset":dataset,"seed":seed,"model":model,"scope":scope,"status":STATUS,
                                     "brier":.2+.001*model_index,"nll":.6+.002*model_index})
        for model_index, model in enumerate(report.TEST_MODELS):
            for scope in ("full_test","active_subset"):
                row={"dataset":dataset,"model":model,"scope":scope,"status":STATUS,"n_seeds":5,
                     "n_canonical":30,"n_evaluable":26 if scope=="full_test" else 22,
                     "n_active_canonical":24,"n_unknown_labels":4}
                for name in ("brier","nll","ece15","auroc","auprc"):
                    row[name+"_mean"]=.2+.01*model_index
                    row[name+"_std"]=.01
                for reference in ("E0","E1","Piecewise_Bias","Logit_E2"):
                    for name in ("brier","nll"):
                        row[f"delta_{name}_vs_{reference}_mean"]=-.001
                        row[f"{name}_improved_seeds_vs_{reference}"]=3
                row.update(up_fraction_full_canonical_mean=.3,down_fraction_full_canonical_mean=.4,
                           unchanged_fraction_full_canonical_mean=.3)
                test.append(row)
    frozen_bytes=json.dumps(frozen,ensure_ascii=False,indent=3).encode()+b"\n"
    tables={"VALIDATION_COMPARISON.csv":validation,"PER_SEED_VALIDATION.csv":per_seed,
            "TEST_COMPARISON.csv":test,"PER_SEED_TEST.csv":[{"status":STATUS,"seed":SEEDS[0]}],
            "COEFFICIENT_STABILITY.csv":[{"status":STATUS,"feature":"alpha","mean":.1}],
            "MODALITY_AVAILABILITY.csv":[{"status":STATUS,"type":"exclusive_pattern","pattern":"TAV","n_utterances":24}]}
    manifest={"status":STATUS,"frozen_parameters_sha256":report.sha(frozen_bytes),
              "verification":{"synthetic_fixture":True,"predictions_sealed_before_test_labels":True},
              "research_interpretation_markdown":"Synthetic publication regression.\n"}
    return tables,frozen_bytes,manifest,bins_fixture()


def test_full_publication_freeze_status_hashes_and_valid_svg(tmp_path):
    tables,frozen,manifest,bins=fixture(tmp_path)
    output=tmp_path/"reports/publication"
    report.publish(output,tables,frozen,manifest,bins,tmp_path)
    required={"FINAL_REPORT.md","VALIDATION_COMPARISON.csv","PER_SEED_VALIDATION.csv","COEFFICIENT_STABILITY.csv",
              "FROZEN_E2_PARAMETERS.json","TEST_COMPARISON.csv","PER_SEED_TEST.csv","MODALITY_AVAILABILITY.csv",
              "RELIABILITY_DIAGRAM.svg","DATA_SOURCE_MANIFEST.json","SHA256_MANIFEST.json"}
    assert {p.name for p in output.iterdir()}==required
    assert (output/"FROZEN_E2_PARAMETERS.json").read_bytes()==frozen
    for path in output.glob("*.csv"):
        assert b"\r" not in path.read_bytes()
        rows=list(csv.DictReader(path.open()))
        assert all(row["status"]==STATUS for row in rows)
    text=(output/"FINAL_REPORT.md").read_text()
    assert STATUS in text and FORMAL in text and "不是" in text
    assert "预先约定保留的 D+μ 探索性候选" in text
    assert "Synthetic publication regression." in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    svg=ET.parse(output/"RELIABILITY_DIAGRAM.svg").getroot()
    assert svg.tag.endswith("svg") and svg.get("viewBox")
    assert all(line==line.rstrip() for line in (output/"RELIABILITY_DIAGRAM.svg").read_text().splitlines())
    visible=" ".join(svg.itertext())
    assert STATUS in visible and "Mean Clean confidence" in visible and "Clean Top-1 accuracy" in visible
    assert all(label in visible for label in report.MODEL_LABELS.values())
    assert "seed-observations" in visible
    inventory=json.loads((output/"SHA256_MANIFEST.json").read_text())
    assert inventory["status"]==STATUS
    assert "reports/publication/SHA256_MANIFEST.json" not in inventory["files"]
    for relative,digest in inventory["files"].items():
        assert report.sha((tmp_path/relative).read_bytes())==digest
    assert json.loads((output/"DATA_SOURCE_MANIFEST.json").read_text())["frozen_parameters_sha256"]==report.sha(frozen)


def test_frozen_hash_mismatch_stops_before_writing(tmp_path):
    tables,frozen,manifest,bins=fixture(tmp_path)
    manifest["frozen_parameters_sha256"]="0"*64
    with pytest.raises(ValueError,match="declared seal"):
        report.publish(tmp_path/"out",tables,frozen,manifest,bins,tmp_path)
    assert not (tmp_path/"out").exists()


def test_formal_promotion_or_wrong_freeze_is_rejected(tmp_path):
    tables,frozen,manifest,bins=fixture(tmp_path)
    raw=json.loads(frozen);raw["test_assets_opened_before_freeze"]=True
    with pytest.raises(ValueError,match="Validation-only"):
        report.publish(tmp_path/"out",tables,json.dumps(raw).encode(),manifest,bins,tmp_path)
    manifest["status"]="APPROVED"
    with pytest.raises(ValueError,match="promote"):
        report.publish(tmp_path/"out",tables,frozen,manifest,bins,tmp_path)


def test_public_csv_rejects_private_sample_data_and_missing_status(tmp_path):
    with pytest.raises(ValueError,match="per-utterance"):
        report.write_csv(tmp_path/"bad.csv",[{"status":STATUS,"label":1}])
    with pytest.raises(ValueError,match="Every public"):
        report.write_csv(tmp_path/"bad.csv",[{"brier_mean":.2}])


def test_pooling_uses_counts_not_unweighted_bin_means():
    bins=bins_fixture()
    first=next(row for row in bins if row["dataset"]=="IEMOCAP" and row["model"]=="E0" and row["bin"]==0)
    first.update(n=4,sum_confidence=.2,sum_correct=1)
    # Preserve equal full-roster denominators across methods.
    for model in report.TEST_MODELS[1:]:
        row=next(row for row in bins if row["dataset"]=="IEMOCAP" and row["model"]==model and row["bin"]==0)
        row.update(n=4,sum_confidence=.2,sum_correct=1)
    grouped,totals=report.pooled_bins(bins)
    n,confidence,correct=grouped["IEMOCAP","E0",0]
    assert n==12 and confidence==pytest.approx(.2+4*(2*.5/15)) and correct==1
    assert totals["IEMOCAP"]["E0"]==132


@pytest.mark.parametrize("kind",["duplicate","missing_seed","wrong_count","raw_probabilities","invalid_bin"])
def test_invalid_reliability_aggregates_are_rejected(kind):
    bins=bins_fixture()
    if kind=="duplicate":bins.append(deepcopy(bins[0]))
    elif kind=="missing_seed":bins=[row for row in bins if row["seed"]!=SEEDS[-1]]
    elif kind=="wrong_count":bins[0]["n"]+=1
    elif kind=="raw_probabilities":bins[0]["clean_probs"]=[.2,.8]
    else:bins[0]["bin"]=15
    with pytest.raises(ValueError):report.pooled_bins(bins)


def test_reliability_roster_must_match_reported_full_test_counts(tmp_path):
    tables,frozen,manifest,bins=fixture(tmp_path)
    tables["TEST_COMPARISON.csv"][0]["n_evaluable"]=25
    with pytest.raises(ValueError,match="complete scored Test roster"):
        report.publish(tmp_path/"out",tables,frozen,manifest,bins,tmp_path)


def test_table_filename_cannot_escape_public_directory(tmp_path):
    tables,frozen,manifest,bins=fixture(tmp_path)
    tables["../unsafe.csv"]=[{"status":STATUS}]
    with pytest.raises(ValueError,match="safe CSV"):
        report.publish(tmp_path/"out",tables,frozen,manifest,bins,tmp_path)
