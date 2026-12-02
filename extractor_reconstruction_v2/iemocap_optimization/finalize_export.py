"""Recover export of our own completed runs affected by the PyTorch 1.13 loader."""
import argparse
import json
from pathlib import Path

import torch
from train_native import dump, export_weights, file_sha256


AFFECTED = {
    "anchor_100": "1cd24afc393569d3605b5727fb7e48476f3a7a2cddae13a7dcda54ff7751e8a7",
    "anchor_512": "1cd24afc393569d3605b5727fb7e48476f3a7a2cddae13a7dcda54ff7751e8a7",
    "anchor_lr_1e4": "1cd24afc393569d3605b5727fb7e48476f3a7a2cddae13a7dcda54ff7751e8a7",
    "anchor_uniform": "1cd24afc393569d3605b5727fb7e48476f3a7a2cddae13a7dcda54ff7751e8a7",
    "anchor_dropout": "078bd9d8a194a199744a90b3cf66cbbe9ba70783b8bc0f642a18b41016d94d21",
}


def rank(epoch):
    scores = epoch["validation"]
    return scores["macro_f1"], scores["weighted_f1"]


def recover(name):
    root = Path.home() / "lyx_iemocap_visual_optimization_20261202"
    errors = root / "logs" / (name + ".log")
    status = root / "logs" / (name + ".exit")
    recovery = root / "logs" / (name + "_finalize.exit")
    run = root / "runs" / name
    config = json.loads((run / "effective.json").read_bytes())
    epochs = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    end = epochs[-1]["epoch"]
    best = max(epochs, key=rank)
    expected_stop = end >= config["min_epochs"] and end - best["epoch"] >= config["patience"]
    if (recovery.exists() or (run / "training_receipt.json").exists()
            or (run / "selected_weights.npz").exists() or status.read_text().strip() != "1"
            or "WeightsUnpickler error: Unsupported operand 71" not in errors.read_text().splitlines()[-1]
            or config["name"] != name or config["test_used"] or config["source_sha256"] != AFFECTED[name]
            or not (end == config["epochs"] or expected_stop)
            or [epoch["epoch"] for epoch in epochs] != list(range(1, end + 1))):
        raise ValueError(f"Run {name} is outside the registered export-only failure cases")
    # Checkpoints here are self-produced on this server under this fixed runtime. Do not use this
    # recovery utility on externally sourced checkpoints.
    checkpoint = torch.load(run / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    last = torch.load(run / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    if (checkpoint["metrics"] != best or last["metrics"] != epochs[-1]
            or json.loads(json.dumps(checkpoint["config"])) != config
            or json.loads(json.dumps(last["config"])) != config
            or any(not torch.isfinite(tensor).all() for tensor in checkpoint["model"].values())):
        raise ValueError(f"Recorded best or final state does not match the complete run {name}")
    export_weights(run / "selected_weights.npz", checkpoint["model"])
    artifacts = ("effective.json", "epochs.jsonl", "selected_weights.npz", "checkpoint_best.pt", "checkpoint_last.pt")
    receipt = {"effective": config, "epochs_completed": end, "early_stopped": end < config["epochs"], "best": best,
               "sha256": {file: file_sha256(run / file) for file in artifacts},
               "export_recovery": {"source_error": "PyTorch 1.13 weights-only Unpickler unsupported operand 71",
                                   "original_exit": 1, "new_training_steps": 0,
                                   "recovery_sha256": file_sha256(__file__)}}
    dump(run / "training_receipt.json", receipt)
    recovery.write_text("0\n", encoding="utf-8")
    print(f"{name}: restored export from epoch {best['epoch']} with {end} complete epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=AFFECTED)
    recover(parser.parse_args().name)
