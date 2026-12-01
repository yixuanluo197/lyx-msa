"""Wait for both formal fits, export frozen task bundles, and verify shared smoke rows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from run import CANONICAL_SHA256, DATASETS, file_sha256, write_json

ROLES = ("train", "validation")


def finalize(root):
    code = Path(__file__).resolve().parent
    for dataset in DATASETS:
        receipt = root / "runs" / dataset / "formal/checkpoint_receipt.json"
        while not receipt.is_file():
            session = f"lyx_text_{dataset.lower()}_formal"
            alive = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
            if not alive and not receipt.is_file():
                raise RuntimeError(f"{session} exited before it produced a checkpoint receipt")
            time.sleep(20)
        print(f"Formal {dataset} fit complete: {receipt}", flush=True)

    smoke = root / "smoke.jsonl"
    rows = [json.loads(line) for line in smoke.read_text(encoding="utf-8").splitlines()]
    if any(row["split"] not in ROLES for row in rows):
        raise ValueError("Final smoke accepts only Train/Validation inputs")
    results = {}
    artifacts = {}
    for dataset in DATASETS:
        dest = root / "frozen" / dataset
        if not dest.is_dir():
            subprocess.run([sys.executable, "-B", str(code / "bundle.py"), "--dataset", dataset,
                            "--run", str(root / "runs" / dataset / "formal"), "--prepared",
                            str(root / "prepared_root" / dataset / "formal"), "--assets", str(root / "assets"),
                            "--output", str(dest)], check=True)
        checkpoint = json.loads((dest / "checkpoint_receipt.json").read_bytes())
        origin = json.loads((root / "runs" / dataset / "formal/checkpoint_receipt.json").read_bytes())
        if checkpoint["smoke"] or checkpoint["training_checkpoint_sha256"] != origin["sha256"]:
            raise ValueError(f"Recovered frozen bundle has invalid {dataset} provenance")
        bundle_files = list(checkpoint["bundled_file_sha256"]) + ["checkpoint_receipt.json"]
        for name in bundle_files:
            path = dest / name
            artifacts[str(path.relative_to(root))] = file_sha256(path)
        for role in ROLES:
            selected = [row for row in rows if row["dataset"] == dataset and row["split"] == role]
            if not selected:
                raise ValueError(f"No final smoke rows for {dataset}/{role}")
            output = root / "release_smoke" / dataset / "text" / f"smoke_{role}.npz"
            metadata = output.with_suffix(".receipt.json")
            if not output.is_file() and not metadata.is_file():
                subprocess.run([sys.executable, "-B", str(code / "run.py"), "--dataset", dataset,
                                "--assets", str(dest), "extract", "--manifest", str(smoke),
                                "--canonical", str(root / "canonical.json"), "--split", role,
                                "--checkpoint", str(dest / "model.pt"), "--data-bin", str(dest / "data-bin"),
                                "--device", "cpu", "--limit", str(len(selected)), "--repeat", "--output",
                                str(output)], check=True)
            evidence = json.loads(metadata.read_bytes())
            with np.load(output, allow_pickle=False) as features:
                for name in ("dialogue_id", "utterance_id", "utterance_index"):
                    if features[name].tolist() != [row[name] for row in selected]:
                        raise ValueError(f"{dataset}/{role}: final smoke identity drift in {name}")
                array = features["features"]
                if (array.shape != (len(selected), 4, 1024) or array.dtype != np.float32
                        or not np.isfinite(array).all() or not features["valid"].all()):
                    raise ValueError(f"{dataset}/{role}: final smoke feature validation failed")
            if (evidence["feature_sha256"] != file_sha256(output)
                    or evidence["source_manifest_sha256"] != file_sha256(smoke)
                    or evidence["checkpoint_sha256"] != checkpoint["sha256"]
                    or evidence["device"] != "cpu" or evidence["batch_size"] != 8
                    or evidence["torch_threads"] != 4
                    or not evidence["repeated_array_equal"]):
                raise ValueError(f"{dataset}/{role}: final smoke checksums or repeat evidence do not match")
            for path in (output, metadata):
                artifacts[str(path.relative_to(root))] = file_sha256(path)
            results[f"{dataset}/{role}"] = evidence

    destination = root / "finalization/ready.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "both_formal_text_checkpoints_final_smoke_passed",
        "canonical_sha256": CANONICAL_SHA256,
        "smoke_manifest_sha256": file_sha256(smoke),
        "datasets": results,
        "remote_file_sha256": artifacts,
    }
    if destination.exists():
        if json.loads(destination.read_bytes()) != report:
            raise ValueError("Existing finalization receipt differs from validated artifacts")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "ready.json"
        write_json(staged, report)
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    finalize(parser.parse_args().root.resolve())
