"""Run each durable experiment stage using the healthy biggpu device pool."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

ROOT=Path.home()/"lyx_v2_downstream_20261203"
LAUNCH=Path(__file__).resolve().with_name("launch_biggpu.sh")
GPUS=(1,2,3,7)
DATASETS=("MELD","IEMOCAP")
SEEDS=(20261203,20261204,20261205)
SMOKE_SEED=SEEDS[0]


def fmt(stage,model,dataset,seed):
    return f"{stage}_{model}_{dataset}_{seed}"


def jobs(phase):
    if phase=="smoke":
        return [(phase,model,dataset,SMOKE_SEED) for model in ("m3net","cmerc") for dataset in DATASETS]
    if phase in ("m3net","cmerc"):
        return [("train",phase,dataset,seed) for seed in SEEDS for dataset in DATASETS]
    if phase=="difficulty":
        return [(phase,"m3net",dataset,seed) for seed in SEEDS for dataset in DATASETS]
    return [(phase,model,dataset,seed) for seed in SEEDS for dataset in DATASETS for model in ("m3net","cmerc")]


def terminal(job):
    path=ROOT/"logs"/(fmt(*job)+".exit")
    return int(path.read_text().strip()) if path.is_file() else None


def ready(phase):
    for other in {"m3net":("smoke",),"difficulty":("m3net",),"cmerc":("difficulty",),
                  "evaluate":("m3net","cmerc")}.get(phase,()):
        if any(terminal(job)!=0 for job in jobs(other)):
            raise RuntimeError(f"Previous stage {other} did not complete")
    if phase=="m3net":
        evidence=LAUNCH.parent/"MELD_MASK_SMOKE_RECEIPT.json"
        if not evidence.is_file():
            raise RuntimeError("MELD required CPU behavior receipt is unavailable")
        for _,model,dataset,seed in jobs("smoke"):
            actual=ROOT/"smoke"/f"{model}_{dataset}_{seed}"/"smoke_receipt.json"
            if not json.loads(actual.read_bytes())["finite_backward"]:
                raise RuntimeError(f"Smoke evidence fails for {model}/{dataset}")


def live(name):
    return subprocess.run(["tmux","has-session","-t",f"lyx_down_{name}"],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0


def run(phase):
    ready(phase)
    planned=jobs(phase)
    while True:
        assigned={gpu:[] for gpu in GPUS}
        pending,completed=[],[]
        for item in planned:
            name=fmt(*item)
            code=terminal(item)
            if code is not None:
                if code!=0:
                    raise RuntimeError(f"Run {name} exited {code}")
                completed.append(name)
            elif live(name):
                log=ROOT/"logs"/(name+".command")
                gpu=int(re.match(r"^(\d+) GPU-",log.read_text())[1])
                assigned[gpu].append(item)
            elif (ROOT/"logs"/(name+".log")).exists():
                raise RuntimeError(f"No completion receipt after {name} exited")
            else:
                pending.append(item)
        if len(completed)==len(planned):
            print(phase,"complete",completed,flush=True)
            return
        for gpu,active in assigned.items():
            if not pending or len(active)>=2:
                continue
            if active:
                # A real epoch gives capacity evidence before co-location.
                if phase not in ("m3net","cmerc"):
                    continue
                _,model,dataset,seed=active[0]
                log=ROOT/"runs"/f"{model}_{dataset}_{seed}"/"epochs.jsonl"
                if not log.is_file() or not log.stat().st_size:
                    continue
                last=json.loads(log.read_text().splitlines()[-1])
                if last["peak_gpu_bytes"]>10*1024**3:
                    continue
            stage,model,dataset,seed=pending[0]
            call=subprocess.run(["bash",str(LAUNCH),stage,model,dataset,str(seed),str(gpu),
                                 "shared" if active else "empty"],text=True,capture_output=True)
            if call.returncode:
                if " occupied " in call.stderr:
                    continue
                raise RuntimeError(f"Cannot launch {pending[0]}: {call.stderr}")
            pending.pop(0)
            print("started",fmt(stage,model,dataset,seed),"GPU",gpu,flush=True)
        time.sleep(12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("smoke","m3net","difficulty","cmerc","evaluate"))
    run(parser.parse_args().phase)
