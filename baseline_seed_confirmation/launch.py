"""Source-bound local scheduling for the sixteen new seed-confirmation runs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from baseline_protocol_repair.launch import (
    case as base_case, dependencies as base_dependencies,
    receipt_path as base_receipt_path, resources, utc, write,
)
from baseline_protocol_repair.provenance import sha256, verify_source
from baseline_protocol_repair.report import (
    COUNTS, _replay_certificate, _validation, public_input_manifest,
)
from .protocol import REPLICATES, all_jobs, configuration, jobs

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt_path(private, task):
    replicate, phase, dataset, objective, model = task
    require(replicate in REPLICATES, "Unknown replicate")
    configuration(dataset, model, objective, replicate)
    return base_receipt_path(Path(private)/replicate, phase, dataset, objective, model)


def tasks_for_stage(stage):
    if stage == "smoke":
        return [(r, "smoke", d, o, m) for r, d, o, m in all_jobs()]
    if stage == "pilot":
        result = []
        for replicate in REPLICATES:
            conditions = list(dict.fromkeys((d, o) for d, o, _ in jobs(replicate)))
            result.extend((replicate, phase, dataset, objective, model)
                          for dataset, objective in conditions
                          for phase, model in (("train", "m3net"),
                                               ("difficulty", "m3net"), ("train", "cmerc")))
        return result
    raise ValueError("Only the predeclared smoke and pilot stages are permitted")


def dependencies(task):
    replicate, *base = task
    return [(replicate, *item) for item in base_dependencies(tuple(base))]


def read(path):
    return json.loads(Path(path).read_bytes())


def checked_hash(path, expected):
    require(isinstance(expected, str) and len(expected) == 64 and sha256(path) == expected,
            f"Receipt/artifact signature changed: {path}")


def expected_binding(private, task, lock):
    replicate, _, dataset, objective, model = task
    config = configuration(dataset, model, objective, replicate)
    case = base_case(Path(private)/replicate, dataset, objective)
    inputs = public_input_manifest(read(case/"INPUT_MANIFEST.json"))
    require(all(row["dataset"] == dataset for row in inputs.values()), "Input dataset changed")
    return config, {"source_lock_sha256": sha256(Path(lock["snapshot"])/"SOURCE_LOCK.json"),
                    "source_commit": lock["git_commit"], "input_sha256": digest(inputs),
                    "config_sha256": digest(config), "test_labels_read": False}


def verify_completed(private, task, lock):
    """Return False only for missing receipts; existing invalid artifacts fail closed.

    No checkpoint tensor, feature archive, or Test file is deserialized.
    """
    path = receipt_path(private, task)
    if not path.exists():
        return False
    replicate, phase, dataset, objective, model = task
    config, binding = expected_binding(private, task, lock)
    value = read(path)
    require(all(value.get(k) == v for k, v in binding.items()), "Source/input/config lineage changed")
    require(value.get("status") == config["status"], "Experiment status changed")
    if phase == "smoke":
        require(value.get("phase") == "smoke" and value.get("config") == config,
                "Smoke effective configuration changed")
        require(value.get("restored_epoch") == 1 and value.get("optimizer_steps") == 2
                and all(value.get(k) is True for k in
                        ("finite_backward", "restored_adam", "restored_rng",
                         "restored_model_exactly", "validation_replay_verified")),
                "Complete real Train/Validation smoke is required")
        _validation(value["validation"], dataset)
        _replay_certificate(value, actual=value["validation"])
        checked_hash(path.parent/"checkpoint_last.pt", value["checkpoint_sha256"])
        return True
    require((value.get("dataset"), value.get("objective"), value.get("model"), value.get("seed")) ==
            (dataset, objective, model, config["seed"]), "Completed run identity changed")
    if phase == "difficulty":
        require(model == "m3net" and value.get("role") == "train", "Wrong difficulty role")
        teacher_task = (replicate, "train", dataset, objective, "m3net")
        require(verify_completed(private, teacher_task, lock), "Missing matched new M3Net teacher")
        teacher_path = receipt_path(private, teacher_task)
        teacher = read(teacher_path)
        total, known = COUNTS[dataset]["train"]
        require(value.get("context_rows") == total and value.get("known_supervised_rows") == known
                and value.get("unknown_supervised_rows") == 0
                and value.get("m3net_selection_sha256") == sha256(teacher_path)
                and value.get("m3net_checkpoint_sha256") == teacher["checkpoint_sha256"],
                "Difficulty teacher provenance or known-label mask changed")
        rows = value["dialogues"]
        require(len(rows) == (108 if dataset == "IEMOCAP" else 1038)
                and len({r["id"] for r in rows}) == len(rows)
                and sum(r["utterances"] for r in rows) == total
                and sum(r["known"] for r in rows) == known
                and all(0 <= r["known"] <= r["utterances"]
                        and math.isfinite(r["difficulty"]) for r in rows), "Incomplete Train difficulty")
        return True
    require(phase == "train" and value.get("criterion") == "validation_weighted_f1",
            "Unknown phase or checkpoint criterion")
    for filename, field in (("checkpoint_best.pt", "checkpoint_sha256"),
                            ("checkpoint_last.pt", "last_checkpoint_sha256"),
                            ("effective.json", "effective_config_sha256"),
                            ("epochs.jsonl", "epochs_sha256"),
                            ("gradient_diagnostics.jsonl", "diagnostics_sha256")):
        checked_hash(path.parent/filename, value[field])
    effective = read(path.parent/"effective.json")
    require(effective.get("config") == config and effective.get("started_from_baseline_weights") is False
            and all(effective.get(k) == v for k, v in binding.items()), "Effective training settings changed")
    smoke_task = (replicate, "smoke", dataset, objective, model)
    require(verify_completed(private, smoke_task, lock), "Missing own source-bound smoke")
    checked_hash(receipt_path(private, smoke_task), effective["smoke_receipt_sha256"])
    epochs = [json.loads(line) for line in (path.parent/"epochs.jsonl").read_text().splitlines()]
    require(value.get("epochs_completed") == config["epochs"] and
            [e["epoch"] for e in epochs] == list(range(1, config["epochs"]+1)), "Incomplete epoch budget")
    chosen = max(range(len(epochs)), key=lambda i: epochs[i]["validation"]["weighted_f1"])
    require(value.get("selected_epoch") == chosen+1 and
            value.get("selected_validation_weighted_f1") == epochs[chosen]["validation"]["weighted_f1"]
            and value.get("optimizer_updates") == sum(e["optimizer_updates"] for e in epochs),
            "Validation earliest-best selection or optimizer history changed")
    _validation(value["selected_validation"], dataset)
    _replay_certificate(value, epochs[chosen]["validation"])
    if model == "cmerc":
        difficulty_task = (replicate, "difficulty", dataset, objective, "m3net")
        require(verify_completed(private, difficulty_task, lock), "Missing matched frozen difficulty")
        difficulty_path = receipt_path(private, difficulty_task)
        difficulty = read(difficulty_path)
        lineage = {"sha256": sha256(difficulty_path),
                   "teacher_checkpoint_sha256": difficulty["m3net_checkpoint_sha256"]}
        require(value.get("difficulty") == effective.get("difficulty") == lineage,
                "CMERC uses a different loss/Seed teacher")
    else:
        require(value.get("difficulty") is None and effective.get("difficulty") is None,
                "M3Net cannot consume curriculum teacher difficulty")
    return True


def require_all_smokes(private, lock):
    tasks = tasks_for_stage("smoke")
    require(len(tasks) == 16 and all(verify_completed(private, task, lock) for task in tasks),
            "All sixteen source-bound smokes must pass before any Pilot")


def worker_command(task, args, uuid):
    replicate, phase, dataset, objective, model = task
    return [sys.executable, "-u", "-B", "-m", "baseline_seed_confirmation.runner",
            "--replicate", replicate, "--phase", phase, "--source-root", str(args.source_root),
            "--private", str(args.private/replicate), "--dataset", dataset,
            "--objective", objective, "--model", model, "--gpu-uuid", uuid]


def healthy_uuids(environment, current):
    recorded = environment["hardware"]["gpu_inventory_at_probe"]
    uuids = [r["uuid"] for r in recorded if r.get("health_whitelisted")]
    require(len(uuids) == len(set(uuids)) == 4 and all(
        u in current and current[u]["index"] in range(4) and
        current[u]["name"] == "NVIDIA TITAN Xp" for u in uuids),
        "Historical local healthy-GPU inventory changed")
    return uuids


def concurrency_policy(snapshot, reference, workers):
    require(workers in (1, 2), "Only one/two local workers per GPU are allowed")
    if workers == 1:
        return None
    require(reference is not None, "Two workers require the signed Phase 2 resource reference")
    frozen = read(snapshot/"FROZEN_CONFIG.json")
    expected = frozen.get("concurrency_reference_sha256")
    checked_hash(reference, expected)
    value = read(reference)
    require(value.get("selected_workers_per_gpu") == 2 and value.get("steady_throughput_ratio", 0) >= 1.05
            and value.get("batch_size") == 16 and value.get("precision") == "FP32"
            and max(value[k]["max_worker_peak_gpu_bytes"] for k in ("one_worker", "two_workers")) < 3*1024**3,
            "Reference does not support unchanged two-worker execution")
    return {"path": str(reference.resolve()), "sha256": expected,
            "steady_throughput_ratio": value["steady_throughput_ratio"], "workers_per_gpu": workers}


def reject_live_scheduler(state_path):
    if not state_path.exists():
        return
    state = read(state_path)
    for row in state.get("launches", []):
        if "exit_code" in row:
            continue
        try:
            os.kill(row["pid"], 0)
        except ProcessLookupError:
            continue
        raise RuntimeError("A previously recorded worker PID is still live; do not launch duplicates")


def reject_partial_output(private, task):
    path = receipt_path(private, task)
    if path.exists():
        return
    if task[1] in {"smoke", "train"} and path.parent.exists():
        raise FileExistsError(f"Partial output requires explicit checked recovery: {path.parent}")


def run(args):
    args.snapshot, args.private = args.snapshot.resolve(), args.private.resolve()
    args.source_root = args.source_root.resolve()
    lock = verify_source(args.snapshot)
    require(args.snapshot == ROOT == Path(lock["snapshot"]).resolve(),
            "Run the scheduler from its immutable source snapshot")
    require(not args.private.is_relative_to(ROOT) and
            not args.private.is_relative_to(Path(lock["mutable_repository"]).resolve()),
            "Private outputs must be outside mutable and frozen source worktrees")
    environment = read(args.snapshot/"FROZEN_ENVIRONMENT.json")
    uuids = healthy_uuids(environment, resources())
    policy = concurrency_policy(args.snapshot, args.concurrency_reference, args.workers_per_gpu)
    tasks = tasks_for_stage(args.stage)
    if args.stage == "pilot":
        require_all_smokes(args.private, lock)
    args.private.mkdir(parents=True, exist_ok=True)
    state_path = args.private/f"{args.stage.upper()}_LAUNCH_STATE.json"
    reject_live_scheduler(state_path)
    previous_launches = read(state_path).get("launches", []) if state_path.exists() else []
    pending, finished = [], set()
    for task in tasks:
        if verify_completed(args.private, task, lock):
            finished.add(task)
        else:
            reject_partial_output(args.private, task)
            pending.append(task)
    active, failed, launches = {}, [], list(previous_launches)
    slots = uuids*args.workers_per_gpu
    logs = args.private/"logs"; logs.mkdir(exist_ok=True)
    started = time.monotonic()
    while pending or active:
        for slot, uuid in enumerate(slots):
            if slot in active or failed:
                continue
            task = next((t for t in pending if all(d in finished for d in dependencies(t))), None)
            if task is None:
                continue
            available = resources()[uuid]
            if available["total_mib"]-available["used_mib"] < 3072:
                continue
            pending.remove(task)
            name = "_".join(task); path = logs/(name+".log"); log = path.open("a")
            command = worker_command(task, args, uuid)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "PYTHONPATH": str(args.snapshot), "PYTHONDONTWRITEBYTECODE": "1"}
            process = subprocess.Popen(command, cwd=args.snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
            row = {"task": list(task), "gpu_uuid": uuid, "host_gpu": available["index"],
                   "pid": process.pid, "command": command, "log": str(path), "started_at_utc": utc()}
            launches.append(row); active[slot] = process, log, task, row
            print("LAUNCH", name, "hostGPU", available["index"], "pid", process.pid, flush=True)
        for slot, (process, log, task, row) in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            log.close(); row.update(exit_code=status, finished_at_utc=utc())
            try:
                if status or not verify_completed(args.private, task, lock):
                    raise ValueError("Worker failed or did not produce a verified receipt")
            except (ValueError, OSError, KeyError) as error:
                row["verification_error"] = str(error); failed.append(row)
            else:
                finished.add(task)
            del active[slot]
            print("FINISH", "/".join(task), "exit", status, flush=True)
        write(state_path, {"stage": args.stage, "launches": launches, "failed": failed,
                           "finished": [list(t) for t in sorted(finished)],
                           "pending": [list(t) for t in pending], "running": len(active),
                           "elapsed_seconds": time.monotonic()-started, "concurrency_reference": policy,
                           "workers_per_gpu": args.workers_per_gpu, "test_accessed": False,
                           "source_lock_sha256": sha256(args.snapshot/"SOURCE_LOCK.json")})
        if failed and not active:
            break
        if pending or active:
            time.sleep(1)
    if failed or pending or len(finished) != len(tasks):
        raise RuntimeError("Stage stopped; inspect preserved logs and repair before checked recovery")
    write(args.private/f"{args.stage.upper()}_COMPLETED.json",
          {"completed_at_utc": utc(), "tasks": len(tasks), "source_lock_sha256": sha256(args.snapshot/"SOURCE_LOCK.json"),
           "elapsed_seconds": time.monotonic()-started, "test_accessed": False})
    print(args.stage.upper()+"_ALL_COMPLETE", len(tasks), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "pilot"), required=True)
    for key in ("snapshot", "source-root", "private"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--concurrency-reference", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
