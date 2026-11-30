"""Package a verified Fairseq task checkpoint for frozen text inference."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import torch

from run import CANONICAL_SHA256, DATASETS, file_sha256, write_json


# Fairseq 0.12.2 reconstructs these fused-inference copies from the trained
# attention and FFN tensors on every load (TransformerEncoderLayerBase).
DERIVED_PROJECTION = re.compile(
    r"encoder\.sentence_encoder\.layers\.\d+\.(?:in_proj|out_proj|fc1|fc2)_(?:weight|bias)"
)


def package(args):
    receipt = json.loads((args.run / "checkpoint_receipt.json").read_bytes())
    config = args.run / "train_config.json"
    training_checkpoint = args.run / "checkpoint_best.pt"
    if (receipt["dataset"] != args.dataset or receipt["smoke"] != args.smoke
            or receipt["canonical_sha256"] != CANONICAL_SHA256
            or receipt["checkpoint"] != training_checkpoint.name
            or receipt["sha256"] != file_sha256(training_checkpoint)
            or receipt["train_config_sha256"] != file_sha256(config)):
        raise ValueError("The validation-selected checkpoint does not match its training receipt")

    prepared = json.loads((args.prepared / "input.json").read_bytes())
    training = json.loads(config.read_bytes())
    if (prepared["dataset"] != args.dataset or prepared["smoke"] != args.smoke
            or training["prepared_metadata_sha256"] != file_sha256(args.prepared / "input.json")
            or training["initial_asset_manifest_sha256"] != file_sha256(args.assets / "asset_manifest.json")):
        raise ValueError("Mismatch between the original prepared inputs and training configuration")

    state = torch.load(training_checkpoint, map_location="cpu")
    source_model = state["model"]
    learned = {name: value for name, value in source_model.items() if not DERIVED_PROJECTION.fullmatch(name)}
    derived = sorted(set(source_model) - set(learned))
    if len(derived) != 24 * 8:
        raise ValueError("Unrecognized Fairseq 0.12.2 encoder layout")
    model_state = {key: state[key] for key in ("cfg", "optimizer_history", "extra_state")}
    model_state["model"] = learned
    if "task_state" in state:
        model_state["task_state"] = state["task_state"]
    del source_model, state

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        destination = Path(temporary) / "bundle"
        destination.mkdir()
        checkpoint = destination / "model.pt"
        torch.save(model_state, checkpoint)
        for name in ("data-bin/input0/dict.txt", "data-bin/label/dict.txt"):
            source = args.prepared / name
            if prepared["prepared_file_sha256"][name] != file_sha256(source):
                raise ValueError(f"Prepared dataset dictionary has changed: {name}")
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination / name)
        shutil.copyfile(config, destination / config.name)
        initial_assets = {row["path"]: row["sha256"] for row in
                          json.loads((args.assets / "asset_manifest.json").read_bytes())["files"]}
        for name in ("encoder.json", "vocab.bpe", "dict.txt"):
            path = Path("cosmic") / name
            (destination / path).parent.mkdir(parents=True, exist_ok=True)
            if file_sha256(args.assets / path) != initial_assets[str(path)]:
                raise ValueError(f"Tokenizer file has changed: {path}")
            shutil.copyfile(args.assets / path, destination / path)
        shutil.copyfile(args.assets / "asset_manifest.json", destination / "asset_manifest.json")
        write_json(destination / "checkpoint_receipt.json", {
            **receipt,
            "sha256": file_sha256(checkpoint),
            "checkpoint": checkpoint.name,
            "training_checkpoint_sha256": receipt["sha256"],
            "contains_optimizer_state": False,
            "derived_projection_entries_rebuilt_by_fairseq": len(derived),
            "bundled_file_sha256": {str(path.relative_to(destination)): file_sha256(path)
                                    for path in sorted(destination.rglob("*")) if path.is_file()},
        })
        destination.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    for option in ("run", "prepared", "assets", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    package(parser.parse_args())
