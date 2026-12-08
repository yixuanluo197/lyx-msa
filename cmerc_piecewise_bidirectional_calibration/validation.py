"""Validation fitting, exact historical reuse and immutable parameter freeze.

No Test archive, label file, prior Test result or Test loader is opened here.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import csv
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from cmerc_availability_aware_exploratory import fit as logit_fit
from cmerc_availability_aware_exploratory.run import input_digest
from cmerc_availability_aware_exploratory.analysis import score
from cmerc_behavior_indicator_screening.cv import split_groups, digest_groups
from .data import load_validation, load_old_logit
from . import fit as piecewise
from .protocol import BASE, STATUS, FORMAL, SEEDS, DATASETS, COLUMNS, PENALTIES, METRICS, FEATURES, PRIMARY, choose


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def _git(repo, commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=repo)


def fit_job(job, private):
    private = Path(private);stem=f"{job['dataset']}_{job['seed']}"
    path=private/f"{stem}_validation_folds.json"
    code_lock=sha((private/"VALIDATION_EXECUTION_LOCK.json").read_bytes())
    if path.exists():
        record=json.loads(path.read_text())
        if (record.get("input_sha256")!=input_digest(job) or record.get("execution_lock_sha256")!=code_lock
                or record["oof_sha256"]!=sha((private/f"{stem}_validation_oof.npz").read_bytes())):
            raise ValueError("Existing Validation result has changed inputs, code or predictions")
        with np.load(private/f"{stem}_validation_oof.npz",allow_pickle=False) as f:
            return {k:f[k] for k in f.files},record
    c0,y,groups=job["c0"],job["r0"],job["groups"]
    x,m=job["features"],job["observed"]
    route=m[:,COLUMNS["D_mu"]].any(axis=1)
    plan=piecewise.prepare_folds(c0,y,groups)
    old_plan=logit_fit.prepare_folds(c0,y,groups)
    if plan.receipt()!=old_plan.receipt():
        raise ValueError("Old and new formulas must use identical Dialogue folds")
    out,folds={},{}
    for name,columns in [("Bias",()),*COLUMNS.items()]:
        before=time.monotonic()
        if columns and not np.array_equal(route,m[:,columns].any(axis=1)):
            raise ValueError("D and mu should have the same authenticated availability route")
        p,records=piecewise.nested_oof(c0,y,x[:,columns],m[:,columns],groups,
            (0.,) if not columns else PENALTIES[job["dataset"]],plan=plan,route=route)
        out[f"Piecewise_{name}"],folds[f"Piecewise_{name}"]=p,records
        print(f"{stem} Piecewise_{name}: {time.monotonic()-before:.2f}s",flush=True)
    before=time.monotonic();cols=COLUMNS["D_mu"]
    out["Logit_D_mu"],folds["Logit_D_mu"]=logit_fit.nested_oof(c0,y,x[:,cols],m[:,cols],groups,
        PENALTIES[job["dataset"]],plan=old_plan,route=route)
    print(f"{stem} Logit_D_mu: {time.monotonic()-before:.2f}s",flush=True)
    np.savez_compressed(private/f"{stem}_validation_oof.npz",**out)
    record={"dataset":job["dataset"],"seed":job["seed"],"status":STATUS,"target":"clean_top1_correct",
            "fold_plan":plan.receipt(),"folds":folds,"test_assets_opened":False,
            "input_sha256":input_digest(job),"execution_lock_sha256":code_lock,
            "oof_sha256":sha((private/f"{stem}_validation_oof.npz").read_bytes())}
    dump(path,record)
    return out,record


def evaluate_validation(jobs, results, old):
    rows=[]
    for job in jobs:
        key=job["dataset"],job["seed"]
        new=results[key][0]
        predictions={"E0":job["c0"],**new,"Logit_D_only":old[key]["D_pred_only"],
                     "Logit_mu_only":old[key]["mu_only"],"Logit_Bias":old[key]["Bias_only"]}
        active=job["observed"][:,COLUMNS["D_mu"]].any(axis=1)
        for name,p in predictions.items():
            for scope,take in (("full_validation",np.ones(len(p),dtype=bool)),("active_subset",active)):
                own=score(job["r0"][take],p[take])
                bias="Logit_Bias" if name.startswith("Logit") else "Piecewise_Bias"
                control=score(job["r0"][take],predictions[bias][take])
                row={"dataset":key[0],"seed":key[1],"model":name,"scope":scope,"status":STATUS,
                     "n_evaluable":int(take.sum()),"n_active":int(active.sum()),"matched_bias":bias,**own,
                     **{f"delta_{metric}_vs_bias":own[metric]-control[metric] if own[metric] is not None and control[metric] is not None else None for metric in METRICS}}
                peer="Logit_"+name.removeprefix("Piecewise_") if name.startswith("Piecewise_") else None
                if peer:
                    other=score(job["r0"][take],predictions[peer][take])
                    row.update({f"delta_{metric}_vs_logit":own[metric]-other[metric] if own[metric] is not None and other[metric] is not None else None for metric in METRICS})
                rows.append(row)
    return rows


def summarize(rows):
    grouped=defaultdict(list)
    for row in rows:grouped[row["dataset"],row["model"],row["scope"]].append(row)
    out=[]
    for (dataset,model,scope),group in sorted(grouped.items()):
        row={"dataset":dataset,"model":model,"scope":scope,"status":STATUS,"n_seeds":len(group),
             "n_evaluable":group[0]["n_evaluable"],"n_active":group[0]["n_active"],"matched_bias":group[0]["matched_bias"]}
        fields=[*METRICS,*[f"delta_{m}_vs_bias" for m in METRICS],*[f"delta_{m}_vs_logit" for m in METRICS]]
        for field in fields:
            values=[r[field] for r in group if r.get(field) is not None]
            row[field+"_mean"]=float(np.mean(values)) if values else None
            row[field+"_std"]=float(np.std(values,ddof=1)) if len(values)>1 else None
        for relation in ("bias","logit"):
            for metric in ("brier","nll"):
                row[f"{metric}_improved_seeds_vs_{relation}"]=sum(r.get(f"delta_{metric}_vs_{relation}") is not None and r[f"delta_{metric}_vs_{relation}"]<0 for r in group)
            row[f"gain_vs_{relation}"]=(len(group)==5 and all(row.get(f"delta_{m}_vs_{relation}_mean") is not None and row[f"delta_{m}_vs_{relation}_mean"]<0 and row[f"{m}_improved_seeds_vs_{relation}"]>=4 for m in ("brier","nll")))
        row["descriptive_gain"]=row["gain_vs_bias"]
        out.append(row)
    return out


def _logit_full_penalty(job, columns):
    c0,y,groups,x,m=(job[k] for k in ("c0","r0","groups","features","observed"))
    route=m[:,columns].any(axis=1)
    mapping=split_groups(Counter(groups.tolist()),3);fold=np.array([mapping[g] for g in groups])
    scores={}
    for penalty in PENALTIES[job["dataset"]]:
        q=np.full(len(y),np.nan)
        for i in range(3):
            held=fold==i;train=~held
            model=logit_fit.fit(c0[train],y[train],x[train][:,columns],m[train][:,columns],penalty,route=route[train])
            q[held]=model.predict(c0[held],x[held][:,columns],m[held][:,columns],route=route[held])
        scores[penalty]=float(np.mean((q[route]-y[route])**2))
    best=min(scores,key=lambda p:(scores[p],-p))
    return best,{"selection":"3_fold_dialogue_full_validation","inner_brier":{str(p):v for p,v in scores.items()},"selected_l2":best}


def freeze(jobs, summary, source, repo, private):
    """Fit every final parameter on Validation and seal before any Test access."""
    selected={};decisions={}
    for dataset in DATASETS:
        selected[dataset],decisions[dataset]=choose([r for r in summary if r["dataset"]==dataset])
    previous=json.loads(_git(repo,BASE,"reports/cmerc_availability_aware_exploratory/DATA_SOURCE_MANIFEST.json"))
    e1_path="confidence_calibration/clean_e1/E1_PARAMETERS.json"
    e1_raw=_git(repo,"9eec3c17906459dc623189dde2042afef4fba46e",e1_path)
    if sha(e1_raw)!=previous["e1_comparator"]["source_file_sha256"][e1_path]:
        raise ValueError("Frozen E1 Validation-only parameters changed")
    e1_parameters=json.loads(e1_raw)
    parameters={"status":STATUS,"fit_split":"validation","base_commit":BASE,"beta":1,
        "formula":"s=sigmoid(sum(mask*w*z)-alpha); s<=0.5:2*s*C0; else:C0+(1-C0)*(2*s-1)",
        "no_logit_of_C0_for_piecewise":True,"visual":"V0","primary_conditions":PRIMARY,
        "direction_reporting_tolerance":1e-12,
        "condition_aggregation":"equal physical variants within condition, then equal available primary conditions within modality",
        "availability":"actual valid selected metrics only; NaN+mask; no normalized modality denominator",
        "fallback":"all selected metrics invalid: exact original C0 without sigmoid or alpha",
        "human_review_status":FORMAL,"formal_approved_versions":0,"datasets":{},"e1_parameters_sha256":sha(e1_raw),
        "frozen_validation_protocol_sha256":sha(_git(repo,BASE,"formal_modality_interference/protocol.json")),
        "test_assets_opened_before_freeze":False}
    condition_csv=_git(repo,BASE,"reports/formal_perturbation_protocol/PERTURBATION_PARAMETERS.csv")
    selected_conditions={name for names in PRIMARY.values() for name in names}
    parameters["perturbation_parameter_csv_sha256"]=sha(condition_csv)
    parameters["frozen_condition_parameters"]=[row for row in csv.DictReader(io.StringIO(condition_csv.decode()))
                                                if row["condition"] in selected_conditions]
    if {row["condition"] for row in parameters["frozen_condition_parameters"]}!=selected_conditions:
        raise ValueError("Missing frozen perturbation condition specification")
    for dataset in DATASETS:
        method=selected[dataset];parameters["datasets"][dataset]={"selected_method":method,"selection":decisions[dataset],"features":[FEATURES[i] for i in COLUMNS[method]],"columns":COLUMNS[method],"seeds":{}}
    for job in jobs:
        dataset,seed=job["dataset"],job["seed"];columns=COLUMNS[selected[dataset]]
        c0,y,x,m,g=(job[k] for k in ("c0","r0","features","observed","groups"));route=m[:,columns].any(axis=1)
        penalty,cv=piecewise.select_full_penalty(c0,y,x[:,columns],m[:,columns],g,PENALTIES[dataset],route=route)
        model=piecewise.fit(c0,y,x[:,columns],m[:,columns],penalty,route=route)
        bias=piecewise.fit(c0,y,x[:,()],m[:,()],0.,route=route)
        old_penalty,old_cv=_logit_full_penalty(job,columns)
        old=logit_fit.fit(c0,y,x[:,columns],m[:,columns],old_penalty,route=route)
        e1=e1_parameters["calibrators"][f"{dataset}/cmerc/{seed}"]
        checkpoint=source["signed_behavior_source"]["source_checkpoint_records"][dataset][str(seed)]["checkpoint_sha256"]
        if e1["checkpoint_sha256"]!=checkpoint or e1["fit_status"]!="success":raise ValueError("E1 checkpoint mismatch")
        parameters["datasets"][dataset]["seeds"][str(seed)]={"piecewise":model.receipt(),"piecewise_bias":bias.receipt(),
            "piecewise_l2_selection":cv,"logit":old.receipt(),"logit_l2_selection":old_cv,
            "e1":{"a":e1["a"],"b":e1["b"],"checkpoint_sha256":checkpoint,"fit_split":"validation",
                  "dataset":dataset,"model":"cmerc","seed":seed,"fit_status":"success"},
            "checkpoint_sha256":checkpoint}
    dump(private/"FROZEN_E2_PARAMETERS.json",parameters)
    lock={"status":STATUS,"fit_split":"validation","parameters_sha256":sha((private/"FROZEN_E2_PARAMETERS.json").read_bytes()),
          "test_assets_opened_before_freeze":False,"sealed_at_utc":datetime.now(timezone.utc).isoformat(),
          "selection_uses_validation_only":True,"selected_methods":selected,"beta":1,
          "validation_execution_lock_sha256":sha((private/"VALIDATION_EXECUTION_LOCK.json").read_bytes())}
    dump(private/"FREEZE_LOCK.json",lock)
    return parameters,lock


def validation_e1(jobs, repo, source_root):
    """Read only existing signed Validation OOF arrays, not Test audit helpers."""
    previous=json.loads(_git(repo,BASE,"reports/cmerc_availability_aware_exploratory/DATA_SOURCE_MANIFEST.json"))
    result={}
    for job in jobs:
        dataset,seed=job["dataset"],job["seed"]
        expected=previous["e1_comparator"]["dataset_coverage"][dataset][str(seed)]["archive_sha256"]
        path=source_root/"confidence_calibration/clean_e1/local/validation"/dataset/"cmerc"/f"{seed}.npz"
        raw=path.read_bytes()
        if sha(raw)!=expected:raise ValueError("E1 Validation OOF checksum mismatch")
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            keys=list(zip(*(a[name].tolist() for name in ("dialogue_id","utterance_id","source_utterance_index")),strict=True))
            table={(str(d),str(u),int(i)):(float(c),int(r),float(q)) for (d,u,i),c,r,q in zip(keys,a["confidence"],a["correct"],a["calibrated"],strict=True)}
        if set(table)!=set(job["keys"]):raise ValueError("E1 Validation roster mismatch")
        for k,c,r in zip(job["keys"],job["c0"],job["r0"],strict=True):
            if table[k][:2]!=(c,r):raise ValueError("E1 cannot alter original Clean C0 or target")
        result[dataset,seed]=np.array([table[k][2] for k in job["keys"]])
    return result


def run(source_root, repo, private, workers=4):
    source_root,repo,private=map(Path,(source_root,repo,private));private.mkdir(parents=True,exist_ok=True)
    if (private/"FREEZE_LOCK.json").exists():raise ValueError("Frozen experiment already exists; do not refit after Test")
    start=time.monotonic()
    jobs,source,availability=load_validation(source_root,repo,private)
    old,reuse,old_folds=load_old_logit(source_root,repo,jobs)
    paths=[repo/"cmerc_piecewise_bidirectional_calibration"/name for name in ("data.py","fit.py","protocol.py","validation.py")]
    for directory in ("cmerc_availability_aware_exploratory","cmerc_availability_aware_indicator_screening",
                      "cmerc_behavior_indicator_screening","cmerc_behavioral_reliability_calibration"):
        paths.extend((repo/directory).glob("*.py"))
    hashes={str(p.relative_to(repo)):sha(p.read_bytes()) for p in sorted(paths)}
    snapshot=private/"validation_execution_source"
    execution={"base_commit":BASE,"status":STATUS,"code_sha256":hashes,"workers":workers,"device":"CPU","test_assets_opened":False,
               "input_sha256":{f"{j['dataset']}_{j['seed']}":input_digest(j) for j in jobs}}
    lock_path=private/"VALIDATION_EXECUTION_LOCK.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text())!=execution:raise ValueError("Changed Validation execution lock")
    else:
        for name in hashes:
            target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/name,target)
        dump(lock_path,execution)
    results={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(fit_job,job,private):(job["dataset"],job["seed"]) for job in jobs}
        for future in as_completed(tasks):results[tasks[future]]=future.result()
    rows=evaluate_validation(jobs,results,old);summary=summarize(rows)
    frozen,lock=freeze(jobs,summary,source,repo,private)
    e1=validation_e1(jobs,repo,source_root)
    for job in jobs:
        active=job["observed"][:,COLUMNS["D_mu"]].any(axis=1)
        for scope,take in (("full_validation",np.ones(len(active),dtype=bool)),("active_subset",active)):
            own=score(job["r0"][take],e1[job["dataset"],job["seed"]][take]);control=score(job["r0"][take],results[job["dataset"],job["seed"]][0]["Piecewise_Bias"][take])
            rows.append({"dataset":job["dataset"],"seed":job["seed"],"model":"E1_existing_OOF","scope":scope,"status":STATUS,
                "n_evaluable":int(take.sum()),"n_active":int(active.sum()),"matched_bias":"Piecewise_Bias",**own,
                **{f"delta_{m}_vs_bias":own[m]-control[m] for m in METRICS}})
    summary=summarize(rows)
    if not all(sha((repo/name).read_bytes())==digest for name,digest in hashes.items()):
        raise ValueError("Validation code changed during execution")
    aggregate={"per_seed":rows,"summary":summary,"availability":availability,"source":source,"reuse":reuse,
        "frozen_parameters":frozen,"freeze_lock":lock,"elapsed_seconds":time.monotonic()-start,
        "private_fold_sha256":{p.name:sha(p.read_bytes()) for p in sorted(private.glob("*_validation_folds.json"))},
        "test_assets_opened":False,"test_labels_opened":False,"status":STATUS}
    dump(private/"VALIDATION_AGGREGATE.json",aggregate)
    print("VALIDATION_FROZEN "+lock["parameters_sha256"],flush=True)
    return aggregate
