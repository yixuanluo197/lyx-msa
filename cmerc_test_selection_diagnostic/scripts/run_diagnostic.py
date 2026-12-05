"""Launch only the 10 audited CMERC jobs on their original local GPUs."""

import fcntl
import os
import subprocess
import sys
import time
from collections import defaultdict, deque

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json

from .train_cmerc_test_selected import ASSETS, LOCAL


MODULE = "cmerc_test_selection_diagnostic.scripts.train_cmerc_test_selected"


def gpu_line(index):
    values = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=uuid,name",
                                      "--format=csv,noheader"], text=True).strip().split(",")
    if len(values) != 2 or values[1].strip() != "NVIDIA TITAN Xp":
        raise ValueError(f"Unexpected original GPU model or availability for {index}")
    return values[0].strip()


def run():
    assets = read_json(ASSETS)
    if not (set(assets["datasets"]) == {"iemocap_d", "meld_minmax_b"}
            and tuple(assets["seeds"]) == tuple(range(20261203, 20261208))
            and assets["audit_training_runs"] == 0 and assets["audit_model_forwards"] == 0):
        raise ValueError("The diagnostic requires both complete audited five-Seed rosters")
    asset_sha = sha256(ASSETS)
    queue, devices = defaultdict(deque), {}
    for group, data in assets["datasets"].items():
        if set(data["seeds"]) != set(map(str, assets["seeds"])):
            raise ValueError(f"Missing enrolled run: {group}")
        for seed, entry in data["seeds"].items():
            effective = read_json(entry["cmerc"]["effective_config"])
            gpu = effective["gpu"]
            index, uuid = gpu["index"], gpu["uuid"]
            if index not in devices:
                devices[index] = gpu_line(index)
            if devices[index] != uuid:
                raise ValueError(f"Original physical GPU identity differs for {group}/{seed}")
            queue[index].append((group, seed))
    for index in devices:
        occupied = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-compute-apps=pid",
                                            "--format=csv,noheader"], text=True).strip()
        if occupied:
            raise ValueError(f"Original GPU {index} already has a compute process")

    live = {}
    statuses = LOCAL / "launcher"
    statuses.mkdir(exist_ok=True)
    planned = [(index, group, seed) for index in queue for group, seed in queue[index]]
    for index, group, seed in planned:
        slot = statuses / f"{group}_{seed}"
        if slot.exists() or (LOCAL / "runs" / group / seed).exists():
            raise FileExistsError(f"Diagnostic record already exists: {group}/{seed}")
    write_json(statuses / "launch_plan.json", {"source_assets_sha256": asset_sha, "planned": planned, "gpu_uuids": devices,
                                               "python": sys.executable, "models": ["cmerc"]})
    try:
        while any(queue.values()) or live:
            for index, (job, pos, log) in list(live.items()):
                code = job.poll()
                if code is None:
                    continue
                log.close()
                (pos / "exit_code").write_text(f"{code}\n", encoding="ascii")
                del live[index]
                if code:
                    raise RuntimeError(f"Stopped diagnostic queue after a failed job: {pos}/worker.log")
                print("Completed", pos.name, flush=True)
            for index, jobs in queue.items():
                if index in live or not jobs:
                    continue
                group, seed = jobs.popleft()
                pos = statuses / f"{group}_{seed}"
                pos.mkdir()
                cmd = [sys.executable, "-uB", "-m", MODULE, "--group", group, "--seed", seed, "--host-gpu", str(index),
                       "--gpu-uuid", devices[index], "--asset-sha256", asset_sha]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(index), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
                log = (pos / "worker.log").open("xb")
                job = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                live[index] = job, pos, log
                write_json(pos / "command.json", {"argv": cmd, "pid": job.pid, "gpu": index, "uuid": devices[index]})
                print(f"Started {group}/{seed} on original GPU {index}", flush=True)
            if any(queue.values()) or live:
                time.sleep(2)
    finally:
        for job, _, _ in live.values():
            job.terminate()
        for job, _, log in live.values():
            job.wait()
            log.close()
    write_json(statuses / "COMPLETE.json", {"completed": len(planned), "cmerc_trainings": len(planned),
                                             "m3net_trainings": 0, "source_assets_sha256": asset_sha})


def main():
    LOCAL.mkdir(exist_ok=True)
    with (LOCAL / "scheduler.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
