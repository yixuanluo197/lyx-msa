"""Generate and validate complete text shards under shared LYX approval."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from run import DATASETS, authorize_full_generation, file_sha256, records, verify_bundle, write_json

ROLES = ("train", "validation", "test")


def verify_shard(output, request, model, manifest_sha, asset_sha, approval):
    receipt = output.with_suffix(".receipt.json")
    info = json.loads(receipt.read_bytes())
    expected = {"dataset": request.dataset, "role": request.split, "modality": "text",
                "reference": "lyx_fairseq_roberta_task_finetuned", "checkpoint_sha256": model,
                "asset_manifest_sha256": asset_sha, "source_manifest_sha256": manifest_sha,
                "feature_sha256": file_sha256(output),
                "device": "cpu", "batch_size": 8, "torch_threads": 4,
                "extractor_code_sha256": file_sha256(Path(__file__).with_name("run.py")), **approval}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{output}: incomplete or different extraction provenance")
    rows = records(request, request.split)
    with np.load(output, allow_pickle=False) as shard:
        for name in ("dialogue_id", "utterance_id", "utterance_index"):
            if shard[name].tolist() != [row[name] for row in rows]:
                raise ValueError(f"{output}: misaligned {name}")
        features = shard["features"]
        if (features.shape != (len(rows), 4, 1024) or features.dtype != np.float32
                or not np.isfinite(features).all() or not shard["valid"].all()):
            raise ValueError(f"{output}: invalid text embedding rows")


def export(args):
    run_root, approved = args.run_root.resolve(), args.approval_root.resolve()
    bundle = run_root / "frozen" / args.dataset
    checkpoint = bundle / "model.pt"
    receipt = json.loads((bundle / "checkpoint_receipt.json").read_bytes())
    if receipt["smoke"] or receipt["sha256"] != file_sha256(checkpoint):
        raise ValueError("Invalid formal frozen text model")
    request = argparse.Namespace(dataset=args.dataset, assets=bundle, checkpoint=checkpoint,
                                 data_bin=bundle / "data-bin", canonical=run_root / "canonical.json",
                                 manifest=approved / "raw_input_manifest.jsonl",
                                 approval_config=approved / "extractor_config.json",
                                 approval_assets=approved / "asset_hash_manifest.json")
    assets = verify_bundle(request, receipt)
    approval = authorize_full_generation(request, receipt, assets)
    manifest_sha = file_sha256(request.manifest)
    output_root = approved / "outputs" / args.dataset / "text"
    output_root.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for role in ROLES:
        request.split = role
        completed = output_root / role
        if completed.is_dir():
            verify_shard(completed / f"{role}.npz", request, receipt["sha256"], manifest_sha, assets, approval)
            print(f"Verified existing {args.dataset}/{role} shard", flush=True)
        else:
            with tempfile.TemporaryDirectory(dir=output_root) as temporary:
                stage = Path(temporary) / "shard"
                stage.mkdir()
                output = stage / f"{role}.npz"
                subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("run.py")),
                                "--dataset", args.dataset, "--assets", str(bundle), "extract",
                                "--manifest", str(request.manifest), "--canonical", str(request.canonical),
                                "--split", role, "--checkpoint", str(checkpoint), "--data-bin", str(request.data_bin),
                                "--approval-config", str(request.approval_config),
                                "--approval-assets", str(request.approval_assets), "--device", "cpu",
                                "--output", str(output)], check=True)
                verify_shard(output, request, receipt["sha256"], manifest_sha, assets, approval)
                stage.rename(completed)
            print(f"Generated and verified {args.dataset}/{role}", flush=True)
        for filename in (f"{role}.npz", f"{role}.receipt.json"):
            path = completed / filename
            artifacts[str(path.relative_to(approved))] = file_sha256(path)
    marker = output_root / "ready.json"
    ready = {"dataset": args.dataset, "model_sha256": receipt["sha256"],
             "extractor_code_sha256": file_sha256(Path(__file__).with_name("run.py")),
             "export_driver_sha256": file_sha256(Path(__file__)),
             "raw_input_manifest_sha256": manifest_sha, **approval, "remote_file_sha256": artifacts}
    if marker.exists():
        if json.loads(marker.read_bytes()) != ready:
            raise ValueError("Existing completion marker does not match verified text artifacts")
    else:
        with tempfile.TemporaryDirectory(dir=output_root) as temporary:
            staged = Path(temporary) / "ready.json"
            write_json(staged, ready)
            staged.rename(marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--approval-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    export(parser.parse_args())
