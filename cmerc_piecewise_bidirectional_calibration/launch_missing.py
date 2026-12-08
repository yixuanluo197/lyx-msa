"""Persistently schedule missing independent Test pairs, two workers per GPU."""

from datetime import datetime,timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .heldout import validate_frozen_lock
from .protocol import STATUS,SEEDS,DATASETS,BASE

GPUS=("GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248","GPU-eed2f34f-b4c0-7b7a-498e-71a026e30c5a",
      "GPU-d17e4326-9d3b-2025-fbf8-c9b0d16623a0","GPU-e53c5e2b-cabd-d4e7-ab11-b12f94557456")


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,index,memory.used,memory.total","--format=csv,noheader,nounits"],text=True)
    rows={}
    for line in raw.splitlines():
        uuid,index,used,total=(value.strip() for value in line.split(","))
        rows[uuid]={"index":int(index),"used_mib":int(used),"total_mib":int(total)}
    if not set(GPUS)<=rows.keys():raise ValueError("Local healthy GPU whitelist changed")
    return rows


def source_lock(repo,private):
    _,freeze=validate_frozen_lock(private/"FROZEN_E2_PARAMETERS.json",private/"FREEZE_LOCK.json")
    paths=[repo/"cmerc_piecewise_bidirectional_calibration"/name for name in
           ("test_infer.py","test_inputs.py","heldout.py","protocol.py","inference_cli.py","launch_missing.py")]
    paths+=list(repo.glob("*.py"))
    for directory in ("paired_inference","audio_visual_reconstruction","downstream_v2","hybrid_feature_reproduction",
                      "official_iemocap_reproduction","iemocap_denseface_reproduction","extractor_reconstruction_v2","scripts"):
        paths.extend((repo/directory).rglob("*.py"))
    signatures={str(path.relative_to(repo)):sha(path) for path in sorted(set(paths)) if path.is_file()}
    lock={"status":STATUS,"base_commit":BASE,"parameters_sha256":freeze["parameters_sha256"],
          "source_code_sha256":signatures,"gpu_uuids":GPUS,"workers_per_gpu":2,
          "no_model_training":True,"no_new_perturbations_or_features":True,"test_labels_opened":False,
          "frozen_original_batches_preserved":True}
    path=private/"NN_EXECUTION_LOCK.json"
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(lock)):raise ValueError("Changed NN execution lock")
    else:
        snapshot=private/"nn_execution_source"
        for name in signatures:
            target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/name,target)
        path.write_text(json.dumps(lock,indent=2)+"\n")
    return lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,required=True);parser.add_argument("--private",type=Path,required=True)
    args=parser.parse_args();repo=Path(__file__).resolve().parents[1];private=args.private
    source_lock(repo,private)
    jobs=[(dataset,seed) for dataset in DATASETS for seed in SEEDS]
    receipts={};pending=[]
    for dataset,seed in jobs:
        receipt=private/"full_missing"/f"{dataset}_{seed}.json"
        if receipt.exists():
            record=json.loads(receipt.read_text())
            if (record["phase"]!="full_missing" or not record["complete_missing_set"]
                    or record["records_sha256"]!=sha(record["records_path"])):raise ValueError("Changed completed NN job")
            receipts[f"{dataset}/{seed}"]=str(receipt)
        else:pending.append((dataset,seed))
    slots=list(GPUS)*2;running={};failed=[];logs=private/"nn_logs";logs.mkdir(exist_ok=True)
    start=time.monotonic();initial_resources=resources();launches=[]
    while pending or running:
        for slot,uuid in enumerate(slots):
            if slot in running or not pending or failed:continue
            memory=resources()[uuid]
            if memory["total_mib"]-memory["used_mib"]<2048:continue
            dataset,seed=pending.pop(0);log_path=logs/f"{dataset}_{seed}.log";log=log_path.open("a")
            env={**os.environ,"CUDA_VISIBLE_DEVICES":uuid,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
            command=[sys.executable,"-u","-B","-m","cmerc_piecewise_bidirectional_calibration.inference_cli",
                     "--source-root",str(args.source_root),"--private",str(private),"--dataset",dataset,"--seed",str(seed)]
            process=subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
            record={"dataset":dataset,"seed":seed,"gpu_uuid":uuid,"host_gpu":memory["index"],"pid":process.pid,
                    "log":str(log_path),"command":command,"launched_at_utc":datetime.now(timezone.utc).isoformat()}
            launches.append(record);running[slot]=(process,log,record)
            print(f"LAUNCH {dataset}/{seed} hostGPU{memory['index']} pid{process.pid}",flush=True)
        for slot,(process,log,record) in list(running.items()):
            status=process.poll()
            if status is None:continue
            log.close();record["exit_code"]=status;record["finished_at_utc"]=datetime.now(timezone.utc).isoformat()
            key=f"{record['dataset']}/{record['seed']}"
            if status:failed.append(record)
            else:receipts[key]=str(private/"full_missing"/f"{record['dataset']}_{record['seed']}.json")
            del running[slot];print(f"FINISH {key} exit{status}",flush=True)
        state={"status":STATUS,"launches":launches,"receipts":receipts,"failed":failed,
               "pending":pending,"running":len(running),"elapsed_seconds":time.monotonic()-start,
               "initial_gpu_resources":initial_resources,"labels_opened":False}
        (private/"NN_LAUNCH_STATE.json").write_text(json.dumps(state,indent=2)+"\n")
        if failed and not running:break
        if pending or running:time.sleep(1)
    if failed:raise RuntimeError("Supplementary frozen inference failed; inspect owned job logs before retry")
    if len(receipts)!=10:raise RuntimeError("Missing complete dataset/seed inference receipts")
    (private/"NN_FULL_RECEIPTS.json").write_text(json.dumps(receipts,indent=2)+"\n")
    print(f"ALL_MISSING_COMPLETE {len(receipts)} jobs in {time.monotonic()-start:.2f}s",flush=True)


if __name__=="__main__":main()
