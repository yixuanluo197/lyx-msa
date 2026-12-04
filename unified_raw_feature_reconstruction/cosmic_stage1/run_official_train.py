"""Validate Canonical inputs and execute a pinned COSMIC training script."""

from argparse import ArgumentParser
import ctypes
import difflib
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

SOURCE_COMMIT = "6128ca20e9c736605cce7e99d5d95db0356c35f5"
SOURCE_SHA256 = {
    "train.py": "4d394f3c0b873cb5fdd920d4e43837abc8a8179f699d484c914c8544d570a655",
    "roberta_train_iemocap.sh": "6f818931875b96904aea9822d58123ed99411cceb0ee5eadaf8a3e7d96ac74bc",
    "roberta_train_meld.sh": "a0224f410d31365a85be59ef672aee7b4486b1a28dd19d9904faa407db40a6dc",
}
BASE_SHA256 = "cd20a511b2f1ad1efc68b6e0d47c7a9bd611becf26b24f04f3378848e3c03801"
CANONICAL_SHA256 = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
DATASETS = {"IEMOCAP": (5112, 646, 4840, 290), "MELD": (9989, 1109, 9364, 562)}
INSPECTOR = Path(__file__).with_name("inspect_official_iterator.py").resolve()


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(path, expected=None):
    actual = sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path} ({actual})")
    return actual


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def verified_data_bin(path):
    expected = {
        f"{component}/{filename}"
        for component in ("input0", "label")
        for filename in ("dict.txt", "train.bin", "train.idx", "valid.bin", "valid.idx")
    }
    inventory = {str(file.relative_to(path)) for file in path.rglob("*") if file.is_file()}
    allowed_logs = {"input0/preprocess.log", "label/preprocess.log"}
    if not expected <= inventory <= expected | allowed_logs or any(file.is_symlink() for file in path.rglob("*")):
        raise ValueError(f"Training data-bin must contain only direct Train/Validation files: {inventory}")
    receipt_path = path.parent / "PREPARATION_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text())
    receipt_sha = digest(receipt_path, receipt_path.with_suffix(".sha256").read_text().split()[0])
    hashes = {name: digest(path / name, receipt["prepared_file_sha256"][f"data-bin/{name}"])
              for name in sorted(inventory)}
    return receipt, receipt_sha, hashes


def source_tree(args, source):
    originals = {name: digest(args.upstream / name, SOURCE_SHA256[name]) for name in (source, "train.py")}
    shutil.copyfile(args.upstream / "train.py", args.run_dir / "train.py")
    shutil.copyfile(args.upstream / source, args.run_dir / f"upstream_{source}")
    for path in (args.base_model, args.data_bin, args.run_dir):
        if ":" in str(path):
            raise ValueError(f"Colon is reserved by Fairseq for multi-directory datasets: {path}")
    return originals, (args.upstream / source).read_text()


def compatibility_shell(original, dataset, total, warmup, resume=False):
    source = original
    substitutions = (
        (r'^TOTAL_NUM_UPDATES=\d+', f'TOTAL_NUM_UPDATES={total}'),
        (r'^WARMUP_UPDATES=\d+', f'WARMUP_UPDATES={warmup}'),
        (r'^ROBERTA_PATH="roberta\.large/model\.pt"$', 'ROBERTA_PATH="$LYX_COSMIC_BASE_MODEL"'),
        (rf'^CUDA_VISIBLE_DEVICES=0 python train.py "{dataset.lower()}-bin/"',
         'CUDA_VISIBLE_DEVICES="$LYX_COSMIC_GPU" "$LYX_COSMIC_PYTHON" -B "$LYX_COSMIC_ENTRY" "$LYX_COSMIC_DATA_BIN"'),
        (r'--restore-file \$ROBERTA_PATH', '--restore-file "$ROBERTA_PATH"'),
        (r'--log-format "simple"', '--log-format "json"'),
        (rf'--save-dir "checkpoints/{dataset.lower()}/"', '--save-dir "$LYX_COSMIC_CHECKPOINTS"'),
    )
    for pattern, replacement in substitutions:
        source, count = re.subn(pattern, replacement, source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected exactly one pinned source line: {pattern}")
    if resume:
        # A Fairseq continuation must restore the optimizer, counters and meter state.
        source = source.replace('ROBERTA_PATH="$LYX_COSMIC_BASE_MODEL"', 'ROBERTA_PATH="checkpoint_last.pt"')
        source = source.replace("    --reset-optimizer --reset-dataloader --reset-meters \\\n", "")
    return source


def run_environment(args):
    return dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        LYX_COSMIC_PYTHON=sys.executable,
        LYX_COSMIC_DATA_BIN=str(args.data_bin),
        LYX_COSMIC_GPU="",
        LYX_COSMIC_BASE_MODEL=str(args.base_model),
        LYX_COSMIC_CHECKPOINTS=str(args.run_dir / "checkpoints"),
    )


def inspect_batches(args, original, env, total, warmup):
    shell = args.run_dir / "inspect_official_iterator.sh"
    shell.write_text(compatibility_shell(original, args.dataset, total, warmup))
    result = args.run_dir / "ITERATOR_INSPECTION.json"
    inspect_env = dict(env, LYX_COSMIC_ENTRY=str(INSPECTOR), LYX_COSMIC_INSPECTION=str(result))
    with (args.run_dir / "iterator_inspection.log").open("w") as log:
        subprocess.run(["bash", "-e", str(shell)], cwd=args.run_dir, env=inspect_env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(result.read_text())


def verify_gpu(index, expected_uuid, environment):
    if index is None or not expected_uuid:
        raise ValueError("Training requires --gpu and --gpu-uuid from current nvidia-smi")
    query = subprocess.check_output([
        "nvidia-smi", "-i", str(index), "--query-gpu=index,uuid,pci.bus_id,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(",")
    host_index, uuid, pci, name, free, total = map(str.strip, query)
    if str(index) != host_index or uuid != expected_uuid:
        raise ValueError("GPU index and UUID disagree")
    if (os.uname().nodename == "user22" and index == 4
            or uuid == "GPU-46fb379f-cc90-dc82-9b5e-5d011f552264"):
        raise ValueError("biggpu GPU 4 is excluded")

    # Torch 1.13 in the audited runtime cannot bind by UUID. Verify the
    # driver index and CUDA runtime's logical-device PCI address independently.
    check = """import ctypes, torch
assert torch.cuda.device_count() == 1
buffer = ctypes.create_string_buffer(32)
status = ctypes.CDLL('libcudart.so.11.0').cudaDeviceGetPCIBusId(buffer, len(buffer), 0)
assert status == 0
print(buffer.value.decode())
"""
    visible_pci = subprocess.check_output(
        [sys.executable, "-B", "-c", check], text=True,
        env=dict(environment, CUDA_VISIBLE_DEVICES=str(index)),
    ).strip()
    normalize = lambda address: tuple(int(group, 16) for group in re.split(r"[:.]", address))
    if normalize(visible_pci) != normalize(pci):
        raise ValueError(f"CUDA device PCI mismatch: {visible_pci} vs {pci}")
    return {"index": index, "uuid": uuid, "pci": pci, "name": name,
            "free_mib_before_launch": int(free), "total_mib": int(total)}


def checkpoint_metadata(path):
    import torch

    state = torch.load(path, map_location="cpu")
    extra = state["extra_state"]
    iterator = extra["train_iterator"]
    if iterator.get("version") != 2 or iterator["iterations_in_epoch"] != 0:
        raise ValueError(f"Expected an end-of-epoch Fairseq iterator snapshot: {path}")
    optimizer = state["last_optimizer_state"]
    if not optimizer["state"] or not optimizer["param_groups"]:
        raise ValueError(f"Expected complete optimizer state: {path}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        # Fairseq iterator v2 stores the *next* epoch at a completed boundary.
        "epoch": int(iterator["epoch"]) - 1,
        "iterator_next_epoch": int(iterator["epoch"]),
        "validation_accuracy": float(extra["val_loss"]),
        "best_validation_accuracy": float(extra["best"]),
        "optimizer_updates": int(state["optimizer_history"][-1]["num_updates"]),
    }


def complete(args, train_config, attempts):
    if not attempts or attempts[-1].get("returncode") != 0:
        raise ValueError("A successful Fairseq subprocess exit must be recorded")
    validation = {}
    for attempt in attempts:
        log = Path(attempt["log"])
        if log.parent != args.run_dir:
            raise ValueError(f"Training log escapes the run snapshot: {log}")
        digest(log, attempt["log_sha256"])
        for line in log.read_text().splitlines():
            if " | INFO | valid | {" in line:
                row = json.loads(line.split(" | INFO | valid | ", 1)[1])
                if "valid_accuracy" in row:
                    validation[int(row["epoch"])] = row
    if "done training in " not in log.read_text():
        raise ValueError("Official Fairseq completion marker is absent")
    best = checkpoint_metadata(args.run_dir / "checkpoints/checkpoint_best.pt")
    last = checkpoint_metadata(args.run_dir / "checkpoints/checkpoint_last.pt")
    updates = train_config["scheduler"]["total_num_updates"]
    if last["epoch"] != 30 or last["optimizer_updates"] != updates or sorted(validation) != list(range(1, 31)):
        raise ValueError("Incomplete 30-epoch Validation / checkpoint evidence")
    for checkpoint in (best, last):
        row = validation[checkpoint["epoch"]]
        if (checkpoint["optimizer_updates"] != int(row["valid_num_updates"])
                or not math.isclose(checkpoint["validation_accuracy"], float(row["valid_accuracy"]), abs_tol=0.051)):
            raise ValueError("Checkpoint and Validation log disagree about epoch, updates or accuracy")
    if (best["validation_accuracy"] != last["best_validation_accuracy"]
            or best["validation_accuracy"] + 0.051 < max(float(row["valid_accuracy"]) for row in validation.values())):
        raise ValueError("Best checkpoint does not match the reported Validation maximum")
    save_json(args.run_dir / "TRAINING_RECEIPT.json", {
        "dataset": args.dataset,
        "canonical_sha256": CANONICAL_SHA256,
        "upstream_commit": SOURCE_COMMIT,
        "training_config_sha256": sha256(args.run_dir / "TRAINING_CONFIG.json"),
        "best_checkpoint": best,
        "last_checkpoint": last,
        "validation_by_epoch": [validation[epoch] for epoch in sorted(validation)],
        "attempts": attempts,
    })


def run(args):
    script = f"roberta_train_{args.dataset.lower()}.sh"
    task_train, task_valid, upstream_total, upstream_warmup = DATASETS[args.dataset]
    receipt, receipt_sha, bin_hashes = verified_data_bin(args.data_bin)
    if (receipt["dataset"] != args.dataset or receipt["canonical_sha256"] != CANONICAL_SHA256
            or receipt["test_labels_accessed"] is not False or receipt["test_binaries_created"] is not False):
        raise ValueError("Preparation receipt does not match this dataset and Canonical split")
    originals, original = source_tree(args, script)
    base_sha = digest(args.base_model, BASE_SHA256)
    env = run_environment(args)
    initial = inspect_batches(args, original, env, upstream_total, upstream_warmup)
    if initial["supervised_rows"] != {"train": task_train, "valid": task_valid}:
        raise ValueError(f"Fairseq row counts disagree with Canonical inputs: {initial['supervised_rows']}")
    total = initial["updates_per_epoch"] * 30
    warmup = int(total * 0.06)
    final = inspect_batches(args, original, env, total, warmup)
    effective = compatibility_shell(original, args.dataset, total, warmup)
    patched = args.run_dir / script
    patched.write_text(effective)
    (args.run_dir / "UPSTREAM_COMPATIBILITY.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(keepends=True), effective.splitlines(keepends=True),
        fromfile=f"upstream/{script}", tofile=f"effective/{script}",
    )))
    subprocess.run(["bash", "-n", str(patched)], check=True)
    config = {
        "dataset": args.dataset, "canonical_sha256": CANONICAL_SHA256,
        "source_commit": SOURCE_COMMIT, "source_sha256": originals,
        "base_model_sha256": base_sha, "preparation_receipt_sha256": receipt_sha,
        "data_bin_sha256": bin_hashes, "effective_script_sha256": sha256(patched),
        "compatibility_patch_sha256": sha256(args.run_dir / "UPSTREAM_COMPATIBILITY.patch"),
        "wrapper_sha256": sha256(Path(__file__)), "iterator_inspector_sha256": sha256(INSPECTOR),
        "host": os.uname().nodename, "python": sys.version, "python_path": sys.executable,
        "fairseq_pythonpath": env.get("PYTHONPATH"),
        "packages": {p: importlib.metadata.version(p) for p in
                     ("fairseq", "torch", "hydra-core", "omegaconf", "numpy")},
        "scheduler": {"upstream_total_num_updates": upstream_total, "upstream_warmup_updates": upstream_warmup,
                      "total_num_updates": total, "warmup_updates": warmup},
        "iterator": final,
    }
    config_path = args.run_dir / "TRAINING_CONFIG.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed after its initial snapshot")
    save_json(config_path, config)
    if args.prepare_only:
        print(json.dumps({"dataset": args.dataset, "run_dir": str(args.run_dir),
                          "scheduler": config["scheduler"], "max_actual_padded_tokens": final["max_actual_padded_tokens"]}))
        return
    gpu = verify_gpu(args.gpu, args.gpu_uuid, env)
    if gpu["free_mib_before_launch"] < args.min_gpu_free_mib:
        raise ValueError(f"GPU headroom below the configured capacity floor: {gpu}")
    attempt_record = args.run_dir / "TRAINING_ATTEMPTS.json"
    attempts = json.loads(attempt_record.read_text()) if attempt_record.exists() else []
    if args.resume:
        if not (args.run_dir / "checkpoints/checkpoint_last.pt").is_file():
            raise ValueError("True Fairseq resume requires checkpoint_last.pt")
        patched = args.run_dir / f"resume-{len(attempts) + 1:02d}-{script}"
        patched.write_text(compatibility_shell(original, args.dataset, total, warmup, resume=True))
        subprocess.run(["bash", "-n", str(patched)], check=True)
    elif attempts or (args.run_dir / "checkpoints/checkpoint_last.pt").exists():
        raise ValueError("Run already attempted; inspect logs and use --resume if compatible")
    log_path = args.run_dir / f"training-{len(attempts) + 1:02d}.log"
    start_time = time.time()
    attempt = {"status": "running", "gpu": gpu, "resume": args.resume, "log": str(log_path),
               "script_sha256": sha256(patched), "started_at_utc_epoch": start_time}
    attempts.append(attempt)
    save_json(attempt_record, attempts)
    with log_path.open("x") as log:
        process = subprocess.Popen(["bash", "-e", str(patched)], cwd=args.run_dir,
                                   env=dict(env, LYX_COSMIC_ENTRY="train.py", LYX_COSMIC_GPU=str(args.gpu)),
                                   stdout=log, stderr=subprocess.STDOUT)
        attempt["pid"] = process.pid
        save_json(attempt_record, attempts)
        status = process.wait()
    attempt.update(status="exited", returncode=status, seconds=time.time() - start_time, log_sha256=sha256(log_path))
    save_json(attempt_record, attempts)
    if status:
        raise SystemExit(status)
    complete(args, config, attempts)


def receipt_only(args):
    """Collect a failed post-run receipt without rerunning or updating training."""
    config_path = args.run_dir / "TRAINING_CONFIG.json"
    config = json.loads(config_path.read_text())
    if (config["dataset"] != args.dataset or config["canonical_sha256"] != CANONICAL_SHA256
            or config["source_commit"] != SOURCE_COMMIT):
        raise ValueError("Training snapshot is not for the requested Canonical run")
    _, receipt_sha, bin_hashes = verified_data_bin(args.data_bin)
    if config["preparation_receipt_sha256"] != receipt_sha or config["data_bin_sha256"] != bin_hashes:
        raise ValueError("Canonical training inputs changed after launch")
    digest(args.base_model, config["base_model_sha256"])
    digest(args.run_dir / "train.py", SOURCE_SHA256["train.py"])
    script = f"roberta_train_{args.dataset.lower()}.sh"
    digest(args.run_dir / f"upstream_{script}", SOURCE_SHA256[script])
    digest(args.run_dir / script, config["effective_script_sha256"])
    digest(args.run_dir / "UPSTREAM_COMPATIBILITY.patch", config["compatibility_patch_sha256"])
    attempts = json.loads((args.run_dir / "TRAINING_ATTEMPTS.json").read_text())
    complete(args, config, attempts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    for name in ("upstream", "data-bin", "base-model", "run-dir"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--gpu", type=int, help="Host nvidia-smi GPU index")
    parser.add_argument("--gpu-uuid", help="Expected UUID for the assigned host GPU")
    parser.add_argument("--min-gpu-free-mib", type=int, default=10000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Audit the CPU iterator and effective command")
    mode.add_argument("--resume", action="store_true", help="Restore the complete Fairseq training checkpoint")
    mode.add_argument("--receipt-only", action="store_true", help="Verify artifacts from a completed Fairseq process")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.run_dir / "TRAINING_RECEIPT.json").exists():
            raise ValueError("An accepted run is already complete")
        if args.receipt_only:
            receipt_only(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
