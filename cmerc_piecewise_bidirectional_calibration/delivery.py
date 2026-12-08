"""Rebuild public reports from sealed aggregates, never refit or open Test labels."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from cmerc_availability_aware_exploratory.run import input_digest
from . import data
from .analysis import coefficient_stability, summarize_test
from .heldout import validate_frozen_lock, verify_prediction_seal, PREDICTION_KEYS
from .protocol import BASE, STATUS, FORMAL, DATASETS, SEEDS, COLUMNS
from .report import publish
from .validation import summarize as summarize_validation


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def same_json(left,right):
    """Compare JSON semantics, including tuple columns serialized as lists."""
    return json.dumps(left,sort_keys=True,allow_nan=False)==json.dumps(right,sort_keys=True,allow_nan=False)


def _time(value):
    result=datetime.fromisoformat(value)
    if result.tzinfo is None:raise ValueError("Seal times must include a timezone")
    return result


def load_sealed_stages(private):
    """Check the evaluation gate before reading any Test aggregate."""
    private=Path(private)
    if not (private/"TEST_EVALUATION_LOCK.json").is_file():
        raise ValueError("Publish only after the one-shot Test evaluation lock exists")
    params_path=private/"FROZEN_E2_PARAMETERS.json";freeze_path=private/"FREEZE_LOCK.json"
    parameters,freeze=validate_frozen_lock(params_path,freeze_path)
    seal_path=private/"PREDICTION_SEAL.json"
    # Verifies opaque prediction-file hashes; does not deserialize probabilities.
    seal=verify_prediction_seal(seal_path,parameters_path=params_path,freeze_lock_path=freeze_path)
    evaluation=read(private/"TEST_EVALUATION_LOCK.json")
    access=read(private/"TEST_LABEL_ACCESS_AUDIT.json")
    handoff=read(private/"BLIND_HANDOFF_LOCK.json")
    for record in (freeze,seal,evaluation,access,handoff):
        if record.get("status")!=STATUS:raise ValueError("A stage lost the exploratory status")
    expected=sha(params_path);seal_sha=sha(seal_path)
    if (any(r.get("parameters_sha256")!=expected for r in (freeze,seal,evaluation,access,handoff))
            or any(r.get("prediction_seal_sha256")!=seal_sha for r in (evaluation,access,handoff))
            or evaluation.get("parameter_refits_on_test")!=0
            or evaluation.get("new_feature_selection_on_test") is not False
            or handoff.get("labels_opened") is not False):
        raise ValueError("Evaluation/handoff does not bind the original frozen predictions")
    if (evaluation["first_label_read_at_utc"]!=access["first_label_read_at_utc"]
            or evaluation["prediction_sealed_at_utc"]!=seal["sealed_at_utc"]
            or evaluation["freeze_sealed_at_utc"]!=freeze["sealed_at_utc"]
            or not _time(freeze["sealed_at_utc"])<=_time(seal["sealed_at_utc"])<=_time(access["first_label_read_at_utc"])):
        raise ValueError("Freeze/prediction/first-label timeline is inconsistent")
    blind_path=private/"BLIND_TEST_FEATURE_MANIFEST.json"
    if handoff["feature_manifest_sha256"]!=sha(blind_path):raise ValueError("Blind feature handoff changed")
    blind=read(blind_path)
    if blind.get("labels_opened") is not False or blind.get("parameters_sha256")!=expected:
        raise ValueError("Blind Test construction crossed the label boundary")
    validation=read(private/"VALIDATION_AGGREGATE.json")
    test=read(private/"TEST_AGGREGATE.json")
    if (validation.get("status")!=STATUS or test.get("status")!=STATUS
            or validation["freeze_lock"]!=freeze or validation["frozen_parameters"]!=parameters
            or validation.get("test_assets_opened") is not False or validation.get("test_labels_opened") is not False
            or test["evaluation"]!=evaluation or test["source"]!=blind["source"]
            or test["availability"]!=blind["availability"]):
        raise ValueError("Aggregates do not match their immutable stage handoffs")
    if validation["summary"]!=summarize_validation(validation["per_seed"]):
        raise ValueError("Validation summary differs from its sealed per-Seed aggregate")
    if test["summary"]!=summarize_test(test["per_seed"]):
        raise ValueError("Test summary differs from its post-seal per-Seed aggregate")
    return parameters,freeze,seal,evaluation,validation,test


def _coefficients(source_root,repo,private,validation):
    jobs,source,availability=data.load_validation(source_root,repo,private)
    if not same_json(source,validation["source"]) or not same_json(availability,validation["availability"]):
        raise ValueError("Reloaded Validation source differs from the frozen run")
    _,reuse,old=data.load_old_logit(source_root,repo,jobs)
    if not same_json(reuse,validation["reuse"]):raise ValueError("Historical Logit reuse changed")
    expected={f"{dataset}_{seed}_validation_folds.json" for dataset in DATASETS for seed in SEEDS}
    if set(validation["private_fold_sha256"])!=expected:raise ValueError("Incomplete private Validation fold ledger")
    fits=[];lock_sha=sha(private/"VALIDATION_EXECUTION_LOCK.json")
    for job in jobs:
        dataset,seed=job["dataset"],job["seed"]
        name=f"{dataset}_{seed}_validation_folds.json";path=private/name
        if sha(path)!=validation["private_fold_sha256"][name]:raise ValueError("Private Validation fold parameters changed")
        record=read(path)
        if (record["target"]!="clean_top1_correct" or record["test_assets_opened"]
                or record["input_sha256"]!=input_digest(job) or record["execution_lock_sha256"]!=lock_sha
                or record["oof_sha256"]!=sha(private/f"{dataset}_{seed}_validation_oof.npz")):
            raise ValueError("Validation fold/source binding changed")
        for model,folds in record["folds"].items():
            suffix=model.removeprefix("Piecewise_").removeprefix("Logit_")
            fits.append((dataset,seed,model,() if suffix=="Bias" else COLUMNS[suffix],folds))
        for original,model,columns in (("D_pred_only","Logit_D_only",COLUMNS["D_only"]),
                                       ("mu_only","Logit_mu_only",COLUMNS["mu_only"]),
                                       ("Bias_only","Logit_Bias",())):
            fits.append((dataset,seed,model,columns,old[dataset,seed][original]))
    return coefficient_stability(fits),reuse


def _xml(path):
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=="testsuite" else root.findall(".//testsuite")
    return {name:sum(int(s.get(name,"0")) for s in suites) for name in ("tests","failures","errors","skipped")}


def _nn_receipts(private,freeze):
    path=private/"NN_FULL_RECEIPTS.json"
    if not path.exists():return {"supplemental_jobs":0,"supplemental_behavior_pairs":0},{}
    ledger=read(path)
    if set(ledger)!=PREDICTION_KEYS:raise ValueError("Missing a supplemental frozen-CMERC inference receipt")
    hashes={};pairs=0;job_rows=[]
    for key,value in sorted(ledger.items()):
        receipt_path=Path(value);record=read(receipt_path)
        if (record["status"]!=STATUS or record["phase"]!="full_missing" or not record["complete_missing_set"]
                or record["parameters_sha256"]!=freeze["parameters_sha256"]
                or record["freeze_lock_sha256"]!=sha(private/"FREEZE_LOCK.json")
                or record["nn_execution_lock_sha256"]!=sha(private/"NN_EXECUTION_LOCK.json")
                or f"{record['dataset']}/{record['seed']}"!=key or record["split"]!="test" or record["model"]!="cmerc"
                or record["labels_accessed"] or record["supervision_accessed"] or record["e1_used"]
                or not record["no_new_perturbations_or_features"]
                or record["records_sha256"]!=sha(record["records_path"])):
            raise ValueError("Supplemental NN receipt violates frozen label-blind inference")
        pairs+=record["record_count"];hashes[key]=sha(receipt_path)
        job_rows.append({name:record[name] for name in ("dataset","seed","record_count","clean_rows_replayed",
            "clean_original_top1_exact","clean_probability_max_abs_error","clean_log_probability_max_abs_error",
            "all_original_input_fingerprints_unchanged","runtime")})
    return {"supplemental_jobs":len(ledger),"supplemental_behavior_pairs":pairs,"jobs":job_rows},hashes


def publish_run(source_root,repo,private,output="reports/cmerc_piecewise_bidirectional_calibration"):
    """No fitting, no Test-label loader, and no Test-probability deserialization."""
    source_root,repo,private=map(Path,(source_root,repo,private))
    parameters,freeze,seal,evaluation,validation,test=load_sealed_stages(private)
    if freeze["validation_execution_lock_sha256"]!=sha(private/"VALIDATION_EXECUTION_LOCK.json"):
        raise ValueError("Frozen Validation execution lock changed")
    formal="formal_modality_interference/protocol.json"
    frozen_formal=subprocess.check_output(["git","show",f"{BASE}:{formal}"],cwd=repo)
    if (repo/formal).read_bytes()!=frozen_formal:raise ValueError("Formal human-review protocol was modified")
    coefficients,reuse=_coefficients(source_root,repo,private,validation)
    nn,nn_hashes=_nn_receipts(private,freeze)
    tables={"VALIDATION_COMPARISON.csv":validation["summary"],"PER_SEED_VALIDATION.csv":validation["per_seed"],
        "COEFFICIENT_STABILITY.csv":coefficients,"TEST_COMPARISON.csv":test["summary"],
        "PER_SEED_TEST.csv":test["per_seed"],"MODALITY_AVAILABILITY.csv":[*validation["availability"],*test["availability"]],
        "RELIABILITY_BINS.csv":test["reliability_bins"]}
    names=("VALIDATION_AGGREGATE.json","TEST_AGGREGATE.json","FREEZE_LOCK.json","PREDICTION_SEAL.json",
        "BLIND_HANDOFF_LOCK.json","TEST_LABEL_ACCESS_AUDIT.json","TEST_EVALUATION_LOCK.json",
        "BLIND_TEST_FEATURE_MANIFEST.json","VALIDATION_EXECUTION_LOCK.json","NN_EXECUTION_LOCK.json",
        "NN_FULL_RECEIPTS.json","NN_LAUNCH_STATE.json","SIGNED_TEST_ASSET_AUDIT.json",
        "NN_SMOKE_AUDIT.json","NN_CONCURRENCY_BENCHMARK.json","ALL_CASE_INPUT_PREFLIGHT.json",
        "EVALUATION_ALIGNMENT_RECOVERY.json","INDEPENDENT_VALIDATION_VERIFICATION.json",
        "INDEPENDENT_TEST_VERIFICATION.json","VISUAL_QA.json","ENVIRONMENT.json")
    hashes={name:sha(private/name) for name in names if (private/name).is_file()}
    verification={"freeze_then_prediction_seal_then_first_label_read":True,"frozen_parameter_bytes_unchanged":True,
        "test_parameter_refits":0,"test_feature_selection":False,"formal_protocol_unchanged":True,
        "aggregate_summaries_recomputed_from_per_seed":True,"private_validation_and_reused_logit_folds_authenticated":True,
        "publication_fit_calls":0,"publication_raw_test_labels_opened":False,"publication_test_probability_arrays_decoded":False}
    for name in ("INDEPENDENT_VALIDATION_VERIFICATION.json","INDEPENDENT_TEST_VERIFICATION.json","VISUAL_QA.json"):
        if (private/name).exists():
            record=read(private/name)
            if name.startswith("INDEPENDENT") and record.get("all_checks_passed") is not True:
                raise ValueError("Independent verification did not pass")
            verification[name.removesuffix(".json")]=record
    test_runs={name:{"sha256":sha(private/name),**_xml(private/name)} for name in (
        "UNIT_TEST_RESULTS.xml","UNIT_TEST_RESULTS_ALL_REPOSITORY.xml") if (private/name).exists()}
    verification["unit_tests"]=test_runs
    recovery=read(private/"EVALUATION_ALIGNMENT_RECOVERY.json") if (private/"EVALUATION_ALIGNMENT_RECOVERY.json").exists() else None
    if recovery and (recovery["prediction_archives_changed"] or recovery["parameters_refitted"]
                     or recovery["new_test_candidates"] or recovery["first_label_read_preserved"]["first_label_read_at_utc"]!=evaluation["first_label_read_at_utc"]):
        raise ValueError("Post-seal evaluation recovery changed the sealed experiment")
    manifest={"base_commit":BASE,"status":STATUS,"human_review_status":FORMAL,"formal_approved_versions":0,
        "visual":"V0","target":"clean_top1_correct","frozen_parameters_sha256":freeze["parameters_sha256"],
        "validation_source":validation["source"],"test_source":test["source"],"historical_logit_reuse":reuse,
        "freeze_lock":freeze,"prediction_seal":{k:v for k,v in seal.items() if k!="predictions"},
        "sealed_prediction_hashes":{k:{name:row[name] for name in ("sha256","n_rows","available_rows","row_keys_sha256")} for k,row in seal["predictions"].items()},
        "test_evaluation":evaluation,"post_seal_alignment_recovery":recovery,"private_stage_sha256":hashes,
        "validation_private_fold_sha256":validation["private_fold_sha256"],"supplemental_nn":nn,
        "supplemental_nn_receipt_sha256":nn_hashes,"verification":verification,
        "validation_execution_lock":read(private/"VALIDATION_EXECUTION_LOCK.json"),
        "nn_execution_lock":read(private/"NN_EXECUTION_LOCK.json") if (private/"NN_EXECUTION_LOCK.json").exists() else None,
        "environment":read(private/"ENVIRONMENT.json") if (private/"ENVIRONMENT.json").exists() else None,
        "calibration_formula_refits_after_test":0,"new_model_training":False,"new_perturbations_or_features":False,
        "publication_code_sha256":{str(p.relative_to(repo)):sha(p) for p in (repo/"cmerc_piecewise_bidirectional_calibration").glob("*.py")}}
    research=private/"RESEARCH_INTERPRETATION.md"
    if research.exists():
        manifest["research_interpretation_markdown"]=research.read_text()
        manifest["private_stage_sha256"][research.name]=sha(research)
    output=Path(output);output=output if output.is_absolute() else repo/output
    publish(output,tables,(private/"FROZEN_E2_PARAMETERS.json").read_bytes(),manifest,test["reliability_bins"],repo)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,required=True);parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("reports/cmerc_piecewise_bidirectional_calibration"))
    args=parser.parse_args();publish_run(args.source_root,Path(__file__).resolve().parents[1],args.private,args.output)


if __name__=="__main__":main()
