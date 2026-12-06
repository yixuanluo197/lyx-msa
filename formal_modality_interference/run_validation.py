"""Schedule frozen Validation inference jobs and advance only after measured receipts."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .infer import HERE, MODES, ROOT, SPEC, check_finished


@dataclass(frozen=True)
class Job:
    dataset: str
    seed: int
    phase: str
    modality: str = ""

    @property
    def stem(self):
        return f"{self.dataset}_{self.seed}_{self.phase}" + (f"_{self.modality}" if self.modality else "")

    def ready(self, stage):
        if self.modality:
            return (stage / f"{self.dataset}_{self.modality}.json").exists()
        if self.dataset == "MELD" and self.phase in ("smoke", "joint"):
            suffix = "smoke" if self.phase == "smoke" else "full"
            return (stage / f"MELD_audio_joint_{suffix}.json").exists()
        return True


def jobs(stage, phase):
    datasets, seeds = SPEC["datasets"], SPEC["seeds"]
    if phase == "single":
        for m in MODES:
            for s in seeds:
                for d in datasets:
                    yield Job(d, s, phase, m)
    else:
        for s in (seeds[:1] if phase == "smoke" else seeds):
            for d in datasets:
                yield Job(d, s, phase)


def append_log(path, d):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **d}) + "\n")


def gpu_usage():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    return {int(i): (uid, int(used), int(total)) for row in rows for i, uid, used, total in
            [tuple(x.strip() for x in row.split(","))]}


def launch(stage, slot, job, log, uuid):
    args = [sys.executable, "-u", "-B", "-m", "formal_modality_interference.infer", job.phase,
            "--stage", str(stage), "--dataset", job.dataset, "--seed", str(job.seed), "--gpu-uuid", uuid]
    if job.modality:
        args.extend(("--modality", job.modality))
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    job_log = log.parent / f"{job.stem}.log"
    with job_log.open("ab") as stream:
        process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    append_log(log, {"job": job.stem, "pid": process.pid, "gpu": slot, "gpu_uuid": uuid, "event": "started"})
    return process


def run_phase(stage, slots, phase, log):
    pending, running, failed = list(jobs(stage, phase)), {}, set()
    while pending or running:
        for slot, (job, process) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            prefix = stage / job.stem
            signed = prefix.with_suffix(".json").is_file()
            if code == 0 or signed:
                check_finished(prefix)
            else:
                failed.add(job)
            append_log(log, {"job": job.stem, "pid": process.pid, "code": code,
                             "gpu": slot[0], "event": "finished"})
            del running[slot]
        for job in pending[:]:
            archive = stage / job.stem
            if archive.with_suffix(".json").is_file():
                check_finished(archive)
                pending.remove(job)
        if pending and len(running) < len(slots):
            usage = gpu_usage()
            for slot in slots:
                if slot in running:
                    continue
                gpu = slot[0]
                uuid, used, total = usage[gpu]
                if total - used < 2500:
                    continue
                occupied = sum(s[0] == gpu for s in running)
                if slot[1] > occupied:
                    continue
                for job in pending:
                    prefix = stage / job.stem
                    if not job.ready(stage) or any(prefix.with_suffix(suffix).exists()
                                                    for suffix in (".writing", ".jsonl")):
                        continue
                    running[slot] = (job, launch(stage, gpu, job, log, uuid))
                    pending.remove(job)
                    break
        if failed and not running and not any(j.ready(stage) and
                                              not (stage / j.stem).with_suffix(".writing").exists() for j in pending):
            break
        if running or pending:
            time.sleep(3)
    if failed:
        raise RuntimeError("Inference failed for " + ", ".join(sorted(job.stem for job in failed)))


def replay_joint_audio(stage, phase, python):
    if (stage / f"MELD_audio_joint_{phase}.json").exists():
        return
    child = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_ENABLE_ONEDNN_OPTS": "0",
             "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1", "OMP_NUM_THREADS": "1",
             "OPENBLAS_NUM_THREADS": "1"}
    with (stage / "logs" / f"MELD_audio_joint_{phase}.log").open("ab") as stream:
        subprocess.run([python, "-u", "-B", "-m", "formal_modality_interference.joint_audio",
                        "--stage", str(stage), "--phase", phase], cwd=ROOT, env=child, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=HERE / "local")
    p.add_argument("--gpus", nargs="+", type=int, required=True)
    p.add_argument("--per-gpu", type=int, default=1)
    p.add_argument("--audio-python", required=True, help="Frozen TensorFlow CPU Python")
    args = p.parse_args()
    stage = args.stage.resolve()
    logdir = stage / "logs"
    logdir.mkdir(exist_ok=True)
    log = logdir / "validation_scheduler.jsonl"
    slots = [(g, k) for k in range(args.per_gpu) for g in args.gpus]
    assert len(set(slots)) == len(slots)
    run_phase(stage, slots, "single", log)
    for d in SPEC["datasets"]:
        for s in SPEC["seeds"]:
            if (stage / f"{d}_{s}_single.json").exists():
                check_finished(stage / f"{d}_{s}_single")
                continue
            subprocess.run([sys.executable, "-B", "-m", "formal_modality_interference.infer", "seal-single",
                            "--stage", str(stage), "--dataset", d, "--seed", str(s)], cwd=ROOT, check=True)
    for d in SPEC["datasets"]:
        if not (stage / f"{d}_plan.json").exists():
            subprocess.run([sys.executable, "-B", "-m", "formal_modality_interference.infer", "plan",
                            "--stage", str(stage), "--dataset", d, "--seed", str(SPEC["smoke_seed"])],
                           cwd=ROOT, check=True)
    replay_joint_audio(stage, "smoke", args.audio_python)
    run_phase(stage, slots, "smoke", log)
    replay_joint_audio(stage, "full", args.audio_python)
    run_phase(stage, slots, "joint", log)
    append_log(log, {"event": "completed", "role": "validation", "all_single_and_joint_seeds_passed": True})


if __name__ == "__main__":
    main()
