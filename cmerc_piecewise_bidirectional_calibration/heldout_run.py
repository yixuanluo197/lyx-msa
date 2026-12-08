"""Frozen blind predictions first, sealed labels and evaluation second."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from .fit import PiecewiseFit
from .heldout import (validate_frozen_lock, create_prediction_seal, verify_prediction_seal,
                       read_test_labels_after_seal, read_npz_members, sha256_file)
from .analysis import test_scores as evaluate_scores, summarize_test
from .protocol import STATUS, BASE, DATASETS, SEEDS
from .test_inputs import label_sources_after_prediction_seal


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def verify_canonical_keys(predicted, original, expected_raw_sha256):
    """Bind original typed IDs before comparing their canonical string form."""
    if sha(json.dumps(original,separators=(",",":"),ensure_ascii=False).encode())!=expected_raw_sha256:
        raise ValueError("Original Test canonical roster signature differs")
    canonical=[(str(d),str(u),int(i)) for d,u,i in original]
    if predicted!=canonical or len(set(canonical))!=len(canonical):
        raise ValueError("Labels and full frozen Test canonical order differ")


def frozen_logit(c0,x,observed,record,route):
    """Apply the separate old Logit control; never fit it on Test."""
    coefficients=np.asarray(record["coefficients"],dtype=float)
    if x.shape!=observed.shape or x.shape[1]!=len(coefficients):raise ValueError("Frozen Logit column mismatch")
    correction=np.full(len(c0),float(record["intercept"]))
    for j,w in enumerate(coefficients):
        if record["active_features"][j] and not record["constant_features"][j]:
            use=observed[:,j]
            correction[use]+=w*(x[use,j]-record["feature_mean"][j])/record["feature_scale"][j]
    result=c0.copy();clipped=np.clip(c0[route],1e-15,1-1e-15)
    result[route]=expit(np.log(clipped)-np.log1p(-clipped)+correction[route])
    return result


def apply_parameters(job,parameters):
    dataset,seed=job["dataset"],job["seed"]
    selected=parameters["datasets"][dataset]
    record=selected["seeds"][str(seed)]
    if job["checkpoint_sha256"]!=record["checkpoint_sha256"]:raise ValueError("Frozen Test checkpoint mismatch")
    c0=np.asarray(job["c0"],dtype=np.float64)
    columns=tuple(selected["columns"])
    x,m=job["features"][:,columns],job["observed"][:,columns]
    if m.dtype!=np.bool_ or not np.isfinite(x[m]).all() or not np.isnan(x[~m]).all():raise ValueError("Invalid Test NaN/mask")
    route=m.any(axis=1)
    piecewise=PiecewiseFit.from_receipt(record["piecewise"])
    bias=PiecewiseFit.from_receipt(record["piecewise_bias"])
    q=piecewise.predict(c0,x,m,route=route)
    b=bias.predict(c0,x[:,()],m[:,()],route=route)
    old=frozen_logit(c0,x,m,record["logit"],route)
    e1=record["e1"]
    if e1["fit_split"]!="validation" or e1["checkpoint_sha256"]!=record["checkpoint_sha256"]:
        raise ValueError("E1 must remain an independent frozen Validation map")
    comparator=expit(float(e1["a"])+float(e1["b"])*c0)
    scores=np.full(len(c0),np.nan);s=np.full(len(c0),np.nan)
    scores[route]=0.
    for j,w in enumerate(piecewise.coefficients):
        if piecewise.standardization["active_features"][j] and not piecewise.standardization["constant_features"][j]:
            use=route&m[:,j]
            scores[use]+=w*(x[use,j]-piecewise.standardization["mean"][j])/piecewise.standardization["scale"][j]
    s[route]=expit(scores[route]-piecewise.alpha)
    reference=c0.copy()
    lower=route&(s<=.5);upper=route&~lower
    reference[lower]=2*s[lower]*c0[lower]
    reference[upper]=c0[upper]+(1-c0[upper])*(2*s[upper]-1)
    if not np.allclose(reference,q,rtol=0,atol=2e-15):raise ValueError("Frozen piecewise formula replay failed")
    if any(not np.array_equal(values[~route],c0[~route]) for values in (q,b,old)):
        raise ValueError("Unavailable predictions changed original C0")
    keys=job["keys"]
    return {"dialogue_id":np.asarray([str(k[0]) for k in keys]),"utterance_id":np.asarray([str(k[1]) for k in keys]),
        "source_utterance_index":np.asarray([int(k[2]) for k in keys],dtype=np.int64),
        "clean_top1":np.asarray(job["clean_top1"],dtype=np.int64),"c0":c0,"e1":comparator,
        "piecewise_bias":b,"logit_e2":old,"piecewise_e2":q,"available":route,"lambda":scores,"s":s}


def predict(jobs,source,availability,private):
    private=Path(private);params_path=private/"FROZEN_E2_PARAMETERS.json";lock_path=private/"FREEZE_LOCK.json"
    parameters,freeze=validate_frozen_lock(params_path,lock_path)
    expected={(dataset,seed) for dataset in DATASETS for seed in SEEDS}
    if {(j["dataset"],j["seed"]) for j in jobs}!=expected or len(jobs)!=10:
        raise ValueError("Predict all ten complete Canonical Test jobs before label access")
    if (private/"PREDICTION_SEAL.json").exists():raise FileExistsError("Preserve the one-shot prediction seal")
    files={}
    for job in jobs:
        arrays=apply_parameters(job,parameters)
        key=f"{job['dataset']}/{job['seed']}"
        path=private/f"{job['dataset']}_{job['seed']}_test_predictions.npz"
        if path.exists():raise FileExistsError("Refuse to overwrite Test predictions")
        np.savez_compressed(path,**arrays);files[key]=path
    feature_manifest={"status":STATUS,"parameters_sha256":freeze["parameters_sha256"],"source":source,
        "availability":availability,"labels_opened":False,"written_at_utc":datetime.now(timezone.utc).isoformat()}
    dump(private/"BLIND_TEST_FEATURE_MANIFEST.json",feature_manifest)
    seal=create_prediction_seal(files,private/"PREDICTION_SEAL.json",parameters_path=params_path,freeze_lock_path=lock_path)
    dump(private/"BLIND_HANDOFF_LOCK.json",{"status":STATUS,"prediction_seal_sha256":sha((private/"PREDICTION_SEAL.json").read_bytes()),
         "feature_manifest_sha256":sha((private/"BLIND_TEST_FEATURE_MANIFEST.json").read_bytes()),
         "parameters_sha256":freeze["parameters_sha256"],"labels_opened":False,
         "sealed_at_utc":datetime.now(timezone.utc).isoformat()})
    return seal


def evaluate(source_root,repo,private):
    """This is the sole real-label evaluation path; it requires ten sealed files."""
    source_root,repo,private=map(Path,(source_root,repo,private))
    params_path=private/"FROZEN_E2_PARAMETERS.json";lock_path=private/"FREEZE_LOCK.json";seal_path=private/"PREDICTION_SEAL.json"
    parameters,freeze=validate_frozen_lock(params_path,lock_path)
    seal=verify_prediction_seal(seal_path,parameters_path=params_path,freeze_lock_path=lock_path)
    handoff=json.loads((private/"BLIND_HANDOFF_LOCK.json").read_text())
    if (handoff["prediction_seal_sha256"]!=sha(seal_path.read_bytes()) or handoff["feature_manifest_sha256"]!=sha((private/"BLIND_TEST_FEATURE_MANIFEST.json").read_bytes())):
        raise ValueError("Blind Test source/mask/prediction handoff changed")
    if (private/"TEST_EVALUATION_LOCK.json").exists():raise FileExistsError("One-shot Test evaluation already recorded")
    # Only after the seal, retrieve the original label-file descriptor metadata.
    registry_path="cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
    raw=subprocess.check_output(["git","show",f"{BASE}:{registry_path}"],cwd=repo)
    registry=json.loads(raw);recorded=Path(registry["canonical"]["path"]).parent.parent
    groups={group["dataset"]:group for group in registry["datasets"].values()}
    label_sources=label_sources_after_prediction_seal(source_root,repo,private,seal_path)
    arrays_by_job={}
    for dataset in DATASETS:
        for seed in SEEDS:
            path=Path(seal["predictions"][f"{dataset}/{seed}"]["path"])
            with np.load(path,allow_pickle=False) as archive:arrays={name:archive[name] for name in archive.files}
            fields=("dialogue_id","utterance_id","source_utterance_index")
            keys=list(zip(*(arrays[n].tolist() for n in fields),strict=True))
            record=groups[dataset]["seeds"][str(seed)]["cmerc"]["test_predictions"]
            original_path=source_root/Path(record["path"]).relative_to(recorded)
            if sha256_file(original_path)!=record["sha256"]:raise ValueError("Original Test archive changed")
            original=read_npz_members(original_path,fields)
            raw_keys=list(zip(*(original[n].tolist() for n in fields),strict=True))
            verify_canonical_keys(keys,raw_keys,groups[dataset]["test_keys_sha256"])
            arrays_by_job[dataset,seed]=arrays
    access_path=private/"TEST_LABEL_ACCESS_AUDIT.json"
    if access_path.exists():
        access=json.loads(access_path.read_text())
        if access["prediction_seal_sha256"]!=sha(seal_path.read_bytes()):raise ValueError("Labels cannot follow different predictions")
    else:
        access={"status":STATUS,"first_label_read_at_utc":datetime.now(timezone.utc).isoformat(),
                "prediction_seal_sha256":sha(seal_path.read_bytes()),"parameters_sha256":freeze["parameters_sha256"]}
        dump(access_path,access)
    first_label_read=access["first_label_read_at_utc"];labels={};label_hashes={}
    for dataset in DATASETS:
        record=label_sources[dataset]
        labels[dataset]=read_test_labels_after_seal(record["path"],record["sha256"],dataset=dataset,
            label_schema=record["label_schema"],seal_path=seal_path,parameters_path=params_path,freeze_lock_path=lock_path)
        label_hashes[dataset]=record["sha256"]
    rows=[];bins=[]
    for dataset in DATASETS:
        for seed in SEEDS:
            arrays=arrays_by_job[dataset,seed]
            scored,curve=evaluate_scores(dataset,seed,arrays,labels[dataset],parameters["direction_reporting_tolerance"])
            rows.extend(scored);bins.extend(curve)
    if sha(params_path.read_bytes())!=freeze["parameters_sha256"]:raise ValueError("Parameters changed during evaluation")
    source=json.loads((private/"BLIND_TEST_FEATURE_MANIFEST.json").read_text())
    evaluation={"status":STATUS,"prediction_seal_sha256":sha(seal_path.read_bytes()),
        "parameters_sha256":freeze["parameters_sha256"],"first_label_read_at_utc":first_label_read,
        "prediction_sealed_at_utc":seal["sealed_at_utc"],"freeze_sealed_at_utc":freeze["sealed_at_utc"],
        "label_source_sha256":label_hashes,"parameter_refits_on_test":0,"new_feature_selection_on_test":False}
    aggregate={"per_seed":rows,"summary":summarize_test(rows),"reliability_bins":bins,
        "source":source["source"],"availability":source["availability"],"evaluation":evaluation,"status":STATUS}
    dump(private/"TEST_AGGREGATE.json",aggregate)
    dump(private/"TEST_EVALUATION_LOCK.json",evaluation)
    return aggregate
