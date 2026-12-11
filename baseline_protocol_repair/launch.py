"""Persistent, bounded local-GPU scheduling for the eight predeclared pilots."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .protocol import DATASETS, OBJECTIVES, jobs
from .provenance import verify_source


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    pending.replace(path)


def resources():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,index,memory.used,memory.total,name",
                                   "--format=csv,noheader,nounits"], text=True)
    result = {}
    for line in raw.splitlines():
        uuid, index, used, total, name = [v.strip() for v in line.split(",")]
        result[uuid] = {"index": int(index), "used_mib": int(used), "total_mib": int(total), "name": name}
    return result


def case(private, dataset, objective):
    return private/"cases"/dataset/objective


def receipt_path(private, phase, dataset, objective, model):
    root = case(private, dataset, objective)
    if phase == "smoke":
        return root/"smoke"/model/"smoke_receipt.json"
    if phase == "difficulty":
        return root/"difficulty.json"
    return root/"runs"/model/"selection.json"


def tasks_for_stage(stage):
    if stage == "smoke":
        return [("smoke", d, o, m) for d, o, m in jobs()]
    if stage == "pilot":
        return [(p, d, o, m) for d in DATASETS for o in OBJECTIVES[d]
                for p, m in (("train", "m3net"), ("difficulty", "m3net"), ("train", "cmerc"))]
    raise ValueError("Only smoke or the predeclared single-Seed pilot stage is scheduled")


def dependencies(task):
    phase, dataset, objective, model = task
    if phase == "difficulty":
        return [("train", dataset, objective, "m3net")]
    if phase == "train" and model == "cmerc":
        return [("difficulty", dataset, objective, "m3net")]
    return []


def run(args):
    snapshot, private = args.snapshot.resolve(), args.private.resolve()
    lock = verify_source(snapshot)
    if Path(lock["snapshot"]).resolve() != Path(__file__).resolve().parents[1]:
        raise ValueError("Run the scheduler from its immutable source snapshot")
    environment = json.loads((snapshot/"FROZEN_ENVIRONMENT.json").read_bytes())
    recorded = environment["hardware"]["gpu_inventory_at_probe"]
    uuids = [row["uuid"] for row in recorded if row.get("health_whitelisted")]
    current = resources()
    uuids = [u for u in uuids if u in current and current[u]["index"] in (0, 1, 2, 3)]
    if len(uuids) != 4 or any(current[u]["name"] != "NVIDIA TITAN Xp" for u in uuids):
        raise ValueError("Historical local four-GPU healthy inventory changed")
    if args.workers_per_gpu not in (1, 2):
        raise ValueError("Only measured one/two-worker local configurations are allowed")
    tasks = tasks_for_stage(args.stage)
    if args.stage == "pilot":
        for d, o, m in jobs():
            path = receipt_path(private, "smoke", d, o, m)
            if not path.exists():
                raise ValueError("Complete all eight real Train/Validation smokes before any pilot")
        if args.workers_per_gpu == 2 and not (private/"CONCURRENCY_BENCHMARK.json").exists():
            raise ValueError("Record actual one/two-worker benchmark before enabling concurrency")
    pending, finished, launches, failed = [], set(), [], []
    for task in tasks:
        if receipt_path(private, *task).exists():
            # Worker validates full receipt/weight/source lineage before reuse.
            finished.add(task)
        else:
            pending.append(task)
    slots = uuids * args.workers_per_gpu
    active = {}
    log_dir = private/"logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = private/f"{args.stage.upper()}_LAUNCH_STATE.json"
    started = time.monotonic()
    while pending or active:
        for slot, uuid in enumerate(slots):
            if slot in active or failed:
                continue
            eligible = next((t for t in pending if all(d in finished for d in dependencies(t))), None)
            if eligible is None:
                continue
            available = resources()[uuid]
            if available["total_mib"] - available["used_mib"] < 3072:
                continue
            pending.remove(eligible)
            phase, dataset, objective, model = eligible
            name = f"{phase}_{dataset}_{objective}_{model}"
            log_path = log_dir/(name+".log")
            log = log_path.open("a")
            command = [sys.executable, "-u", "-B", "-m", "baseline_protocol_repair.runner",
                       "--phase", phase, "--source-root", str(args.source_root), "--private", str(private),
                       "--dataset", dataset, "--objective", objective, "--model", model, "--gpu-uuid", uuid]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "PYTHONPATH": str(snapshot), "PYTHONDONTWRITEBYTECODE": "1"}
            process = subprocess.Popen(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
            record = {"task": list(eligible), "gpu_uuid": uuid, "host_gpu": available["index"],
                      "pid": process.pid, "command": command, "log": str(log_path), "started_at_utc": utc()}
            launches.append(record)
            active[slot] = process, log, eligible, record
            print("LAUNCH", name, "hostGPU", available["index"], "pid", process.pid, flush=True)
        for slot, (process, log, task, record) in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            log.close()
            record.update(exit_code=status, finished_at_utc=utc())
            if status or not receipt_path(private, *task).exists():
                failed.append(record)
            else:
                finished.add(task)
            del active[slot]
            print("FINISH", "/".join(task), "exit", status, flush=True)
        write(state_path, {"stage": args.stage, "launches": launches, "failed": failed,
                           "finished": [list(t) for t in sorted(finished)], "pending": [list(t) for t in pending],
                           "running": len(active), "elapsed_seconds": time.monotonic()-started,
                           "workers_per_gpu": args.workers_per_gpu, "test_accessed": False})
        if failed and not active:
            break
        if pending or active:
            time.sleep(1)
    if failed or pending or len(finished) != len(tasks):
        raise RuntimeError("Pilot stage stopped; inspect isolated task logs before repairing/retrying")
    write(private/f"{args.stage.upper()}_COMPLETED.json", {"completed_at_utc": utc(), "tasks": len(tasks),
                                                            "elapsed_seconds": time.monotonic()-started})
    print(args.stage.upper()+"_ALL_COMPLETE", len(tasks), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot"), required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
