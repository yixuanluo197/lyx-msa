"""Schedule isolated AV factorial jobs across the assigned local Titan XP cards."""
import argparse
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from hybrid_feature_reproduction import schedule as hybrid

from .downstream import ARMS, DATASETS, MODELS, SEEDS

PHASES = ("smoke", "m3net", "difficulty", "cmerc", "pretest", "evaluate")


def jobs(phase, *, arms, datasets, seeds):
    models = (("m3net",) if phase in ("m3net", "difficulty")
              else ("cmerc",) if phase == "cmerc" else MODELS)
    # Use the first enrolled seed only for structural smoke checks.
    selected = seeds[:1] if phase == "smoke" else seeds
    return [(phase, arm, dataset, model, seed)
            for dataset, arm, model, seed in product(reversed(datasets), arms, models, selected)]


def launch(args, job, gpu, uuid, resume=False):
    phase, arm, dataset, model, seed = job
    code = Path(__file__).resolve().parents[1]
    launcher = args.root / "launcher" / hybrid.job_tag(job)
    launcher.mkdir(parents=True, exist_ok=True)
    number = len(hybrid.attempt_paths(args.root, job)) + 1
    attempt = f"attempt-{number:02d}"
    command_path = launcher / f"{attempt}.command.json"
    log_path = launcher / f"{attempt}.log"
    exit_path = launcher / f"{attempt}.exit"
    session = f"lyx_av_{args.root.name}_{hybrid.job_tag(job)}_{number:02d}"
    command = [sys.executable, "-uB", "-m", "audio_visual_reconstruction.downstream",
               "train" if phase in MODELS else phase, "--root", str(args.root), "--aligned", str(args.aligned),
               "--arm", arm, "--dataset", dataset, "--model", model, "--seed", str(seed),
               "--host-gpu", str(gpu), "--gpu-uuid", uuid]
    if phase == "evaluate":
        command += ["--lock-sha256", (args.root / "FINAL_TEST_ONLY.sha256").read_text().strip()]
    if resume:
        command.append("--resume")
    exports = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": str(code), "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    env = " ".join(f"{name}={shlex.quote(value)}" for name, value in exports.items())
    out, status = shlex.quote(str(log_path)), shlex.quote(str(exit_path))
    shell = (f"cd {shlex.quote(str(code))} && export {env} && {shlex.join(command)} > {out} 2>&1; "
             f"rc=$?; printf '%s\\n' \"$rc\" > {status}.tmp; mv {status}.tmp {status}; exit \"$rc\"")
    with command_path.open("x", encoding="utf-8") as handle:
        json.dump({"argv": command, "session": session, "gpu_index": gpu, "gpu_uuid": uuid,
                   "base_commit": "f880336", "code_directory": str(code), "resume": resume}, handle, indent=2)
    subprocess.run([*hybrid.SYSTEM_TMUX, "new-session", "-d", "-s", session, shell], check=True)
    print("started", hybrid.job_tag(job), "GPU", gpu, "attempt", number, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--root", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--aligned", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--gpus", nargs="+", type=int, choices=tuple(hybrid.DEVICES), default=tuple(hybrid.DEVICES))
    parser.add_argument("--resume-job", action="append", default=[])
    args = parser.parse_args()
    for choices in (args.arms, args.datasets, args.seeds, args.gpus):
        if len(choices) != len(set(choices)):
            parser.error("Job selectors must be duplicate-free")
    if args.phase == "evaluate" and not (args.root / "FINAL_TEST_ONLY.sha256").is_file():
        parser.error("The complete 80-checkpoint experiment must be frozen before evaluating Test")
    allowed = set(args.gpus)
    discover_devices = hybrid.ready_devices
    # Reuse the diagnosed restart and one-process-per-device queue rules.
    hybrid.ready_devices = lambda: {i: result for i, result in discover_devices().items() if i in allowed}
    hybrid.jobs = lambda phase: jobs(phase, arms=args.arms, datasets=args.datasets, seeds=args.seeds)
    hybrid.launch = launch
    logs = args.root / "launcher"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / ".active_phase.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hybrid.schedule(args)


if __name__ == "__main__":
    main()
