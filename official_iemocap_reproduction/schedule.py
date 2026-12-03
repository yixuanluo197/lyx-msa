"""Run the factorial IEMOCAP reproduction on healthy biggpu devices."""
import argparse
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


ARMS = ("official_cache", "official_lyx", "mask_cache", "mask_lyx")
MODELS = ("m3net", "cmerc")
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
GPUS = (2, 3, 5, 6, 7, 0, 1)
CODE = Path(__file__).resolve().parents[1]


def jobs(phase):
    stage = phase.removeprefix("pilot_")
    seeds = SEEDS[:1] if phase.startswith("pilot_") else SEEDS[1:] if stage in ("m3net", "difficulty", "cmerc") else SEEDS
    models = ("m3net",) if stage in ("m3net", "difficulty") else ("cmerc",) if stage == "cmerc" else MODELS
    return [(stage, arm, model, seed) for seed, arm, model in itertools.product(seeds, ARMS, models)]


def tag(job):
    return "_".join(map(str, job))


def job_path(root, job, suffix):
    return root / "logs" / f"{tag(job)}.{suffix}"


def terminal(root, job):
    path = job_path(root, job, "exit")
    return int(path.read_text()) if path.is_file() else None


def sessions(job):
    return f"lyx_of_{tag(job)}"


def running(job):
    return subprocess.run(["tmux", "has-session", "-t", sessions(job)], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def listed_gpus():
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    rows = subprocess.check_output(command, text=True).splitlines()
    hardware = {}
    for row in rows:
        index, uuid, memory, util = (value.strip() for value in row.split(","))
        if int(index) in GPUS:
            hardware[int(index)] = (uuid, int(memory), int(util))
    return hardware


def launch(root, job, gpu, uuid):
    phase, arm, model, seed = job
    existing = [job_path(root, job, suffix) for suffix in ("log", "command.json", "exit")]
    if any(path.exists() for path in existing):
        raise RuntimeError(f"Retaining prior launch evidence: {tag(job)}")
    evaluation = phase in ("pretest", "evaluate")
    endpoint = "evaluate" if evaluation else "train"
    operation = "train" if phase in MODELS else phase
    command = [sys.executable, "-uB", "-m", f"official_iemocap_reproduction.{endpoint}", operation,
               "--root", str(root), "--arm", arm, "--model", model, "--seed", str(seed),
               "--host-gpu", str(gpu), "--gpu-uuid", uuid]
    if phase == "evaluate":
        command.extend(["--lock-sha256", (root / "FINAL_TEST_ONLY.sha256").read_text().strip()])
    output, _, status = map(shlex.quote, map(str, existing))
    shell = (f"cd {shlex.quote(str(CODE))} && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} "
             f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && {shlex.join(command)} > {output} 2>&1; "
             f"rc=$?; printf '%s\\n' \"$rc\" > {status}.partial; mv {status}.partial {status}; exit \"$rc\"")
    with existing[1].open("x") as handle:
        json.dump({"argv": command, "host_gpu": gpu, "gpu_uuid": uuid, "session": sessions(job),
                   "experiment_base": "c02c366", "working_tree": str(CODE)}, handle, indent=2)
    subprocess.run(["tmux", "new-session", "-d", "-s", sessions(job), shell], check=True)
    print("started", tag(job), "GPU", gpu, uuid, flush=True)


def can_share(root, job):
    _, arm, model, seed = job
    path = root / arm / "runs" / f"{model}_IEMOCAP_{seed}" / "epochs.jsonl"
    if not path.is_file():
        return False
    lines = path.read_text().splitlines()
    if not lines:
        return False
    try:
        return json.loads(lines[-1])["peak_gpu_bytes"] < 10 * 1024**3
    except json.JSONDecodeError:
        return False  # A monitoring read can overlap a log write.


def schedule(root, phase):
    required = {"pilot_difficulty": ("pilot_m3net",), "pilot_cmerc": ("pilot_difficulty",),
                "m3net": ("pilot_cmerc",), "difficulty": ("m3net",), "cmerc": ("difficulty",),
                "pretest": ("pilot_cmerc", "cmerc"), "evaluate": ("pretest",)}
    for previous in required.get(phase, ()):
        if any(terminal(root, job) != 0 for job in jobs(previous)):
            raise RuntimeError(f"Prerequisite not complete: {previous}")
    while True:
        current, pending = {gpu: [] for gpu in GPUS}, []
        for job in jobs(phase):
            code = terminal(root, job)
            if code == 0:
                continue
            if code is not None:
                raise RuntimeError(f"{tag(job)} exited {code}; inspect {job_path(root, job, 'log')}")
            if running(job):
                device = json.loads(job_path(root, job, "command.json").read_text())["host_gpu"]
                current[device].append(job)
            elif job_path(root, job, "command.json").exists():
                raise RuntimeError(f"No exit receipt for {tag(job)}")
            else:
                pending.append(job)
        if not pending and not any(current.values()):
            print(phase, "complete", flush=True)
            return
        hardware = listed_gpus() if pending else {}
        if pending:
            candidates = sorted(hardware, key=lambda gpu: (bool(current[gpu]), GPUS.index(gpu)))
            for gpu in candidates:
                if not pending:
                    break
                uuid, memory, utilization = hardware[gpu]
                occupants = current[gpu]
                isolated = not occupants and memory < 100 and utilization <= 10
                measured_share = (len(occupants) == 1 and phase.removeprefix("pilot_") in MODELS and memory < 14000
                                  and utilization <= 75 and can_share(root, occupants[0]))
                if isolated or measured_share:
                    launch(root, pending.pop(0), gpu, uuid)
        time.sleep(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot_m3net", "pilot_difficulty", "pilot_cmerc", "m3net", "difficulty", "cmerc", "pretest", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    schedule(root, args.phase)


if __name__ == "__main__":
    main()
