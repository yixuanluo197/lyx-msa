"""Verify a completed COSMIC Fairseq run and hash its local checkpoints."""

import argparse
from enum import Enum
import hashlib
import json
import re
from pathlib import Path

EXPECTED_TRAINING = {"IEMOCAP": (6, 1e-6, 0.2, 4800, 288), "MELD": (7, 1e-5, 0.1, 9390, 563)}


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"name": path.name, "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validation_history(paths):
    history = {}
    finished = False
    for path in paths:
        finished = False
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                finished |= "done training in " in line
                if " | valid | {" not in line:
                    continue
                stats = json.loads(line.partition(" | valid | ")[2])
                epoch = int(stats["epoch"])
                history[epoch] = {
                    "epoch": epoch,
                    "accuracy_percent": float(stats["valid_accuracy"]),
                    "loss": float(stats["valid_loss"]),
                    "updates": int(stats["valid_num_updates"]),
                }
    if not finished or sorted(history) != list(range(1, 31)):
        raise ValueError("A completed log with exactly 30 ordered validation epochs is required")
    return history


def checkpoint_record(path):
    import torch
    from omegaconf import OmegaConf

    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["extra_state"]
    iterator = state["train_iterator"]
    if iterator["version"] != 2 or iterator["iterations_in_epoch"] != 0:
        raise ValueError(f"Expected a Fairseq end-of-epoch checkpoint in {path}")
    optimizer = checkpoint["last_optimizer_state"]
    if not optimizer["state"] or not optimizer["param_groups"]:
        raise ValueError(f"Missing Adam state in {path}")
    config = checkpoint["cfg"]
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=False)
    config = json.loads(json.dumps(config, default=serialize_config_item))
    return {
        **file_record(path),
        # Fairseq 0.12.2 stores the NEXT epoch at an exhausted iterator.
        "epoch": int(iterator["epoch"]) - 1,
        "resume_iterator": dict(iterator),
        "updates": int(checkpoint["optimizer_history"][-1]["num_updates"]),
        "validation_accuracy_percent": float(state["val_loss"]),
        "best_validation_accuracy_percent": float(state["best"]),
        "optimizer_state_saved": True,
        "configuration": config,
    }


def serialize_config_item(value):
    if isinstance(value, argparse.Namespace):
        return vars(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unexpected Fairseq configuration value {type(value).__name__}")


def verify_training_config(dataset, config):
    classes, lr, dropout, updates, warmup = EXPECTED_TRAINING[dataset]
    expected = {
        "model": {"arch": "roberta_large", "dropout": dropout, "attention_dropout": 0.1},
        "dataset": {"batch_size": 8, "max_tokens": 5000, "train_subset": "train", "valid_subset": "valid"},
        "task": {"_name": "sentence_prediction", "num_classes": classes, "max_positions": 512},
        "criterion": {"_name": "sentence_prediction"},
        "optimization": {"max_epoch": 30, "update_freq": [4], "lr": [lr], "clip_norm": 0.0},
        "common": {"seed": 1, "fp16": False, "bf16": False},
        "checkpoint": {"best_checkpoint_metric": "accuracy", "maximize_best_checkpoint_metric": True},
        "optimizer": {"_name": "adam", "adam_betas": "(0.9, 0.98)", "adam_eps": 1e-6, "weight_decay": 0.1},
        "lr_scheduler": {"_name": "polynomial_decay", "warmup_updates": warmup, "total_num_update": updates},
    }
    for group, fields in expected.items():
        for field, value in fields.items():
            if config[group][field] != value:
                raise ValueError(f"Effective Fairseq {group}.{field} differs from the approved recipe")


def verify(dataset, checkpoint_dir, logs):
    history = validation_history(logs)
    best = checkpoint_record(checkpoint_dir / "checkpoint_best.pt")
    last = checkpoint_record(checkpoint_dir / "checkpoint_last.pt")
    highest = max(row["accuracy_percent"] for row in history.values())
    if best["validation_accuracy_percent"] != last["best_validation_accuracy_percent"]:
        raise ValueError("Best checkpoint and end-of-training record disagree")
    if abs(best["validation_accuracy_percent"] - highest) > 0.051 or last["epoch"] != 30:
        raise ValueError("Best checkpoint metric or last checkpoint epoch fails validation")
    for receipt in (best, last):
        row = history[receipt["epoch"]]
        if row["updates"] != receipt["updates"]:
            raise ValueError(f"Checkpoint and log disagree about updates for epoch {receipt['epoch']}")
        if abs(receipt["validation_accuracy_percent"] - row["accuracy_percent"]) > 0.051:
            raise ValueError("Checkpoint metric disagrees with validation log")
        verify_training_config(dataset, receipt["configuration"])
    if last["updates"] != EXPECTED_TRAINING[dataset][3]:
        raise ValueError("Final optimizer update count differs from the audited iterator")
    return {
        "dataset": dataset,
        "completed_epochs": len(history),
        "selection_metric": "validation_accuracy",
        "selection_tie_rule": "Fairseq overwrites the best checkpoint on an exact metric tie",
        "checkpoints": {"best": best, "last": last},
        "training_logs": [file_record(path) for path in logs],
        "validation_history": [history[epoch] for epoch in range(1, 31)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("IEMOCAP", "MELD"))
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path, action="append", help="Chronological training log, or repeat after a resume")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = verify(args.dataset, args.checkpoint_dir, args.log)
    payload = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
