"""Schedule the frozen hybrid comparison, with one independent process per Titan Xp."""

import argparse
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


DATASETS = ("IEMOCAP", "MELD")
MODELS = ("m3net", "cmerc")
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
DEVICES = {
    0: "GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248",
    1: "GPU-eed2f34f-b4c0-7b7a-498e-71a026e30c5a",
    2: "GPU-d17e4326-9d3b-2025-fbf8-c9b0d16623a0",
    3: "GPU-e53c5e2b-cabd-d4e7-ab11-b12f94557456",
}
PREVIOUS = {"m3net": "smoke", "difficulty": "m3net", "cmerc": "difficulty", "pretest": "cmerc", "evaluate": "pretest"}
SYSTEM_TMUX = ("env", "-u", "LD_LIBRARY_PATH", "tmux")


def jobs(phase):
    models = ("m3net",) if phase in ("m3net", "difficulty") else ("cmerc",) if phase == "cmerc" else MODELS
    seeds = SEEDS[:1] if phase == "smoke" else SEEDS
    # Start the longer MELD jobs first so the shorter IEMOCAP jobs can fill the tail.
    primary = [(phase, "B", dataset, model, seed) for dataset, model, seed in product(reversed(DATASETS), models, seeds)]
    if phase == "evaluate":
        primary.extend((phase, "A", "IEMOCAP", model, seed) for model, seed in product(MODELS, SEEDS))
    return primary


def ready_devices():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    devices = {}
    for row in rows:
        index, uuid, name, used, utilization = (field.strip() for field in row.split(","))
        index = int(index)
        if index in DEVICES:
            if uuid != DEVICES[index] or name != "NVIDIA TITAN Xp":
                raise ValueError(f"Requested Titan Xp binding changed: GPU {index}, {uuid}, {name}")
            devices[index] = (uuid, int(used) < 256 and int(utilization) <= 10)
    if set(devices) != set(DEVICES):
        raise ValueError("The four authorized local Titan Xp GPUs were not enumerated")
    return devices


def job_tag(job):
    return "_".join(map(str, job))


def attempt_paths(root, job):
    prefix = root / "launcher" / job_tag(job)
    return sorted(prefix.glob("attempt-*.command.json"))


def latest(root, job):
    attempts = attempt_paths(root, job)
    if not attempts:
        return None, None
    command_path = attempts[-1]
    attempt = command_path.name.split(".")[0]
    exit_path = command_path.with_name(f"{attempt}.exit")
    code = int(exit_path.read_text()) if exit_path.is_file() else None
    return json.loads(command_path.read_text()), code


def alive(record):
    return subprocess.run([*SYSTEM_TMUX, "has-session", "-t", f"={record['session']}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def launch(args, job, gpu, uuid, resume=False):
    phase, arm, dataset, model, seed = job
    root = args.root
    code_path = Path(__file__).resolve().parents[1]
    launcher = root / "launcher" / job_tag(job)
    launcher.mkdir(parents=True, exist_ok=True)
    number = len(attempt_paths(root, job)) + 1
    attempt = f"attempt-{number:02d}"
    cmd_path = launcher / f"{attempt}.command.json"
    log_path = launcher / f"{attempt}.log"
    exit_path = launcher / f"{attempt}.exit"
    session = f"lyx_hyb_{job_tag(job)}_{number:02d}"
    scoring = phase in ("pretest", "evaluate")
    module = "evaluate" if scoring else "train"
    operation = "train" if phase in MODELS else phase
    command = [sys.executable, "-uB", "-m", f"hybrid_feature_reproduction.{module}", operation,
               "--root", str(root), "--aligned", str(args.aligned), "--arm", arm,
               "--dataset", dataset, "--model", model, "--seed", str(seed),
               "--host-gpu", str(gpu), "--gpu-uuid", uuid]
    if phase == "evaluate":
        command += ["--lock-sha256", (root / "FINAL_TEST_ONLY.sha256").read_text().strip(),
                    "--historical-iemocap-root", str(args.historical_iemocap_root)]
    if resume:
        command.append("--resume")
    exports = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": str(code_path),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    env = " ".join(f"{name}={shlex.quote(value)}" for name, value in exports.items())
    output = shlex.quote(str(log_path))
    status = shlex.quote(str(exit_path))
    shell = (f"cd {shlex.quote(str(code_path))} && export {env} && {shlex.join(command)} > {output} 2>&1; "
             f"rc=$?; printf '%s\\n' \"$rc\" > {status}.tmp; mv {status}.tmp {status}; exit \"$rc\"")
    with cmd_path.open("x", encoding="utf-8") as handle:
        json.dump({"argv": command, "session": session, "gpu_index": gpu, "gpu_uuid": uuid,
                   "base_commit": "7a87f7b", "code_directory": str(code_path), "resume": resume}, handle, indent=2)
    subprocess.run([*SYSTEM_TMUX, "new-session", "-d", "-s", session, shell], check=True)
    print("started", job_tag(job), "GPU", gpu, "attempt", number, flush=True)


def schedule(args):
    root, phase = args.root, args.phase
    previous = PREVIOUS.get(phase)
    if previous and any(latest(root, job)[1] != 0 for job in jobs(previous)):
        raise RuntimeError(f"Required phase has not finished cleanly: {previous}")
    if phase == "evaluate" and not (root / "FINAL_TEST_ONLY.sha256").is_file():
        raise RuntimeError("All 20 model selections must be sealed before Test")
    while True:
        gpu_busy = set()
        pending = []
        for job in jobs(phase):
            record, code = latest(root, job)
            if code == 0:
                continue
            if record is None:
                pending.append((job, False))
                continue
            if code is None and alive(record):
                gpu_busy.add(record["gpu_index"])
                continue
            _, arm, dataset, model, seed = job
            checkpoint = root / arm / "runs" / f"{model}_{dataset}_{seed}" / "checkpoint_last.pt"
            if (job_tag(job) not in args.resume_job or phase not in MODELS or not checkpoint.is_file()
                    or len(attempt_paths(root, job)) != 1):
                raise RuntimeError(f"{job_tag(job)} needs diagnosis (exit={code}); see {root / 'launcher' / job_tag(job)}")
            pending.append((job, True))
        if not pending and not gpu_busy:
            print(phase, "complete", flush=True)
            return
        if pending:
            for gpu, (uuid, idle) in ready_devices().items():
                if not pending:
                    break
                if gpu not in gpu_busy and idle:
                    job, resume = pending.pop(0)
                    launch(args, job, gpu, uuid, resume)
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", *PREVIOUS))
    for name in ("root", "aligned", "historical-iemocap-root"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--resume-job", action="append", default=[], help="Resume a diagnosed interrupted formal job once")
    args = parser.parse_args()
    logs = args.root / "launcher"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / ".active_phase.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule(args)


if __name__ == "__main__":
    main()
