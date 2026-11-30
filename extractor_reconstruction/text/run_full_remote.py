"""Stage the shared approval on biggpu and collect verified complete text shards."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from run import DATASETS, authorize_full_generation, file_sha256, verify_bundle

HOST = "biggpu"
REMOTE_ROOT = "/home/qinjinghui/lyx_extractor_reconstruction_20261130/text"
REMOTE_PYTHON = "/data2/yb/conda_envs/cmerc-repro/bin/python"
APPROVAL_FILES = ("extractor_config.json", "asset_hash_manifest.json", "raw_input_manifest.jsonl")


def ssh(command, **execution):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, command], **execution)


def rsync(sources, target, immutable=False):
    args = ["--ignore-existing"] if immutable else []
    subprocess.run(["rsync", "-a", "--checksum", "--partial-dir=.rsync-partial", "--delay-updates",
                    *args, *map(str, sources), str(target)], check=True)


def accept_local_approval(root):
    config, assets, manifest = (root / name for name in APPROVAL_FILES)
    verified = {}
    for dataset in DATASETS:
        bundle = root / "assets/text/frozen" / dataset
        receipt = json.loads((bundle / "checkpoint_receipt.json").read_bytes())
        checkpoint = bundle / "model.pt"
        if receipt["dataset"] != dataset or receipt["smoke"] or receipt["sha256"] != file_sha256(checkpoint):
            raise ValueError(f"{dataset} frozen inference weights have an invalid checkpoint receipt")
        request = argparse.Namespace(dataset=dataset, assets=bundle, checkpoint=checkpoint,
                                     data_bin=bundle / "data-bin", manifest=manifest,
                                     approval_config=config, approval_assets=assets)
        asset_sha = verify_bundle(request, receipt)
        verified[dataset] = {"model_sha256": receipt["sha256"],
                             "raw_input_manifest_sha256": file_sha256(manifest),
                             **authorize_full_generation(request, receipt, asset_sha)}
    return verified


def install_outputs(root, remote_stage, dataset, expected):
    remote_dataset = f"{remote_stage}/outputs/{dataset}/text"
    destination = root / dataset / "text"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        stage = Path(temporary)
        rsync([f"{HOST}:{remote_dataset}/ready.json"], stage)
        marker = stage / "ready.json"
        ready = json.loads(marker.read_bytes())
        if ready["dataset"] != dataset or any(ready.get(name) != value for name, value in expected.items()):
            raise ValueError(f"{dataset} remote completion receipt differs from the local approval")
        names = {f"outputs/{dataset}/text/{role}/{role}{suffix}"
                 for role in ("train", "validation", "test") for suffix in (".npz", ".receipt.json")}
        if set(ready["remote_file_sha256"]) != names:
            raise ValueError(f"{dataset} output receipt does not list all six required files")
        for relative, expected_sha in ready["remote_file_sha256"].items():
            filename = Path(relative).name
            target = destination / filename
            if not target.exists():
                rsync([f"{HOST}:{remote_stage}/{relative}"], stage)
                artifact = stage / filename
                if file_sha256(artifact) != expected_sha:
                    raise ValueError(f"{dataset} transfer checksum mismatch: {filename}")
                artifact.rename(target)
            elif file_sha256(target) != expected_sha:
                raise ValueError(f"Existing local {dataset} artifact conflicts with the approved run: {filename}")
        marker.rename(destination / "approved_generation_receipt.json")
    print(f"Verified three complete text shards for {dataset}", flush=True)


def orchestrate(root, wait):
    code = Path(__file__).resolve().parent
    evidence = accept_local_approval(root)
    for evidence_for_dataset in evidence.values():
        evidence_for_dataset.update({"extractor_code_sha256": file_sha256(code / "run.py"),
                                     "export_driver_sha256": file_sha256(code / "export_full.py")})
    approval_sha = next(iter(evidence.values()))["shared_config_sha256"]
    remote_stage = f"{REMOTE_ROOT}/approved/{approval_sha}"
    code_stage = f"{remote_stage}/code"
    code_files = (code / "run.py", code / "export_full.py")
    approval_files = tuple(root / name for name in APPROVAL_FILES)
    ssh(shlex.join(["mkdir", "-p", code_stage]), check=True)
    rsync(code_files, f"{HOST}:{code_stage}/", immutable=True)
    rsync(approval_files, f"{HOST}:{remote_stage}/", immutable=True)
    checksums = "".join(f"{file_sha256(source)}  {directory}/{source.name}\n"
                        for directory, files in ((code_stage, code_files), (remote_stage, approval_files))
                        for source in files)
    ssh("sha256sum --strict -c -", input=checksums, text=True, check=True)

    sessions = {}
    for dataset in DATASETS:
        session = f"lyx_text_{dataset.lower()}_full_{approval_sha[:12]}"
        ready = f"{remote_stage}/outputs/{dataset}/text/ready.json"
        sessions[dataset] = (session, ready)
        command = shlex.join([REMOTE_PYTHON, "-B", f"{code_stage}/export_full.py",
                              "--run-root", REMOTE_ROOT, "--approval-root", remote_stage, "--dataset", dataset])
        log = shlex.quote(f"{remote_stage}/{dataset}.log")
        wrapped = f"PYTHONPATH={shlex.quote(f'{REMOTE_ROOT}/assets/runtime/python')} {command} >>{log} 2>&1"
        launch = shlex.join(["tmux", "new-session", "-d", "-s", session, "-c", REMOTE_ROOT, wrapped])
        exists = shlex.join(["tmux", "has-session", "-t", session])
        ssh(f"if ! test -s {shlex.quote(ready)} && ! {exists} 2>/dev/null; then {launch}; fi", check=True)
        print(f"{dataset} text generation={session} log={remote_stage}/{dataset}.log", flush=True)
    if not wait:
        return
    for dataset, (session, ready) in sessions.items():
        quoted_ready = shlex.quote(ready)
        exists = shlex.join(["tmux", "has-session", "-t", session])
        while True:
            result = ssh(f"if test -s {quoted_ready}; then exit 0; fi; "
                         f"if {exists} 2>/dev/null; then exit 3; fi; test -s {quoted_ready}")
            if result.returncode == 0:
                break
            if result.returncode not in (3, 255):
                raise RuntimeError(f"{dataset} full text generation stopped; see {remote_stage}/{dataset}.log")
            time.sleep(30)
        install_outputs(root, remote_stage, dataset, evidence[dataset])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="local features_reconstructed directory containing the shared approval")
    parser.add_argument("--wait", action="store_true", help="monitor and pull verified shards after remote completion")
    args = parser.parse_args()
    orchestrate(args.root.resolve(), args.wait)
