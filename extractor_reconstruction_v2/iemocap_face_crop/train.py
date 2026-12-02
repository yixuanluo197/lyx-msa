"""Train the unchanged native encoder on a face-crop matched cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from cohort import (
    CANONICAL_SHA256, CLIP, MODEL_SHA, MODES, SIZE, STRIDE, V2, VIEWS,
    checked_metadata, clip_indices, file_sha256, load, member,
)
sys.path.insert(0, str(V2 / "iemocap_optimization"))
import train_native as existing

PROTOCOL = Path(__file__).with_name("protocol.json")


def load_dialogue(root, dialogue, view):
    entry = dialogue["members"][view]
    with member(root/view, entry) as data:
        offsets, labels, ids, _, valid_frames, valid_rows = checked_metadata(data, entry, view)
        frames = data["frames"]
    if frames.shape != (entry["frames"], 3, SIZE, SIZE) or frames.dtype != np.float32 or not np.isfinite(frames).all():
        raise ValueError(f"Invalid RGB tensor for {entry['path']}")
    kept, own = [], []
    for i, row in enumerate(dialogue["utterances"]):
        if ids[i] != row["id"] or labels[i] != row["label"]:
            raise ValueError("Cohort identity differs from the immutable visual cache")
        start, end = offsets[i:i+2]
        indices = row["windows"][view]
        common = row["common"]
        if not set(common).issubset(indices) or (indices and not valid_rows[i]):
            raise ValueError("Cohort windows do not follow view validity")
        if labels[i] < 0 or not indices:
            continue
        candidate = np.asarray(clip_indices(end-start, CLIP, STRIDE), dtype=np.int64)
        if len(candidate) != row["native_windows"] or not valid_frames[start:end][candidate[indices]].all():
            raise ValueError("Cohort windows use inadmissible temporal frames")
        cell = frames[start:end]
        if common:
            kept.append((cell, candidate[common], int(labels[i])))
        if dialogue["role"] == "validation":
            own.append((cell, candidate[indices], int(labels[i])))
    return dialogue["role"], kept, own


def own_metrics(result, full_support):
    confusion = np.asarray(result["confusion"], dtype=np.int64)
    observed = confusion.sum(1)
    predicted = confusion.sum(0)
    correct = confusion.diagonal()
    full_support = np.asarray(full_support, dtype=np.int64)
    if np.any(observed > full_support):
        raise ValueError("Operational observations exceed Canonical support")
    f1 = 2 * correct / (full_support + predicted)
    return {
        **result, "accuracy": float(correct.sum()/full_support.sum()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(f1 @ full_support/full_support.sum()),
        "recall": (correct/full_support).tolist(), "class_f1": f1.tolist(), "support": full_support.tolist(),
        "abstained_per_class": (full_support-observed).tolist(), "coverage": float(observed.sum()/full_support.sum()),
    }


def verify_inputs(canonical, cohort, root, view):
    if file_sha256(canonical) != CANONICAL_SHA256 or file_sha256(V2/"iemocap/native_3dcnn.py") != MODEL_SHA:
        raise ValueError("Unexpected Canonical manifest or native architecture digest")
    splits = load(canonical)["datasets"]["IEMOCAP"]["splits"]
    expected = [(role, dialogue) for role in MODES for dialogue in splits[role]["dialogue_ids"]]
    if (cohort["test_used"] or cohort["roles"] != list(MODES) or cohort["canonical_sha256"] != CANONICAL_SHA256
            or [(row["role"], row["dialogue_id"]) for row in cohort["dialogues"]] != expected
            or file_sha256(root/view/"receipt.json") != cohort["cache_receipts"][view]):
        raise ValueError("Cohort data are not the signed Canonical Train and Validation view")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "caches", "cohort", "canonical", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--host-gpu", type=int, choices=existing.HEALTHY, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.host_gpu) or torch.cuda.device_count() != 1):
        raise ValueError("Expected one available and explicitly assigned healthy device")
    gpu = subprocess.check_output(["nvidia-smi", f"--id={args.host_gpu}", "--query-gpu=uuid,name,pci.bus_id",
                                   "--format=csv,noheader"], text=True).strip()
    if gpu.split(",",1)[0] != args.gpu_uuid:
        raise ValueError("GPU host identity does not match")
    config = load(args.config)
    cohort = load(args.cohort)
    plan = load(PROTOCOL)
    view, width = config["view"], config["width"]
    if view not in VIEWS or width not in plan["widths"] or file_sha256(args.cohort) != config["cohort_sha256"]:
        raise ValueError("Unexpected view, readout or cohort hash")
    verify_inputs(args.canonical, cohort, args.caches, view)
    config = config | plan["base"]
    stage = plan[config["stage"]]
    if config["seed"] not in stage.get("seeds", [stage.get("seed")]):
        raise ValueError("Seed outside the declared stage")
    config.update(epochs=stage["epochs"], patience=stage["patience"], min_epochs=stage["minimum_epochs"])
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = {role: [] for role in MODES}
    available = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        out = pool.map(lambda item: load_dialogue(args.caches, item, view), cohort["dialogues"])
        for role, matched, observed in out:
            rows[role].extend(matched)
            available.extend(observed)
    support = {role: np.bincount([entry[2] for entry in rows[role]], minlength=6).tolist() for role in MODES}
    if any(support[role] != cohort["summary"][role]["common_support"] for role in MODES):
        raise ValueError("Loaded cohort supports do not match registration")
    if len(available) != cohort["summary"]["validation"]["views"][view]["labeled_available"]:
        raise ValueError("Loaded operational row counts differ")
    model = existing.UtteranceCNN(CLIP, SIZE, width, 6).to("cuda", memory_format=torch.channels_last_3d)
    optim = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, config["epochs"], eta_min=config["lr"]*.05)
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"])
    weights = np.ones(6)
    gpu_weights = torch.tensor(weights, dtype=torch.float32, device="cuda")
    target = args.output
    target.mkdir(parents=True, exist_ok=False)
    record = {
        **config, "test_used": False, "model_sha256": MODEL_SHA, "canonical_sha256": CANONICAL_SHA256,
        "protocol_sha256": file_sha256(PROTOCOL), "trainer_sha256": file_sha256(__file__),
        "training_primitives_sha256": file_sha256(existing.__file__), "config_sha256": file_sha256(args.config),
        "cache_receipt_sha256": cohort["cache_receipts"][view], "host": platform.node(), "device": gpu,
        "host_gpu_id": args.host_gpu, "torch": str(torch.__version__), "numpy": np.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "matched_support": support, "class_order": existing.CLASS_NAMES,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    existing.dump(target/"effective.json", record)
    print(json.dumps(record), flush=True)
    best_rank = (-math.inf, -math.inf)
    best, state = None, None
    with (target/"epochs.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, config["epochs"]+1):
            started = time.monotonic()
            lr = optim.param_groups[0]["lr"]
            train = existing.train_epoch(model, rows["train"], epoch, config, optim, scaler, gpu_weights)
            val = existing.validate(model, rows["validation"], config["batch_size"], weights)
            scheduler.step()
            result = {"epoch": epoch, "lr": lr, "train": train, "validation_matched": val, "seconds": time.monotonic()-started,
                      "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            print(json.dumps(result, allow_nan=False), flush=True)
            history.write(json.dumps(result, allow_nan=False)+"\n")
            history.flush()
            rank = (val["macro_f1"], val["weighted_f1"])
            if rank > best_rank:
                best_rank, best = rank, result
                state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
                existing.save_pt(target/"checkpoint_best.pt", {"model": state, "effective": record, "best": best})
            stop = epoch >= config["min_epochs"] and epoch-best["epoch"] >= config["patience"]
            if epoch % 5 == 0 or stop or epoch == config["epochs"]:
                existing.save_pt(target/"checkpoint_last.pt", {
                    "model": model.state_dict(), "optimizer": optim.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "rng_cpu": torch.get_rng_state(), "rng_gpu": torch.cuda.get_rng_state_all(),
                    "epoch": epoch, "last": result, "effective": record})
            if stop:
                break
    existing.export_weights(target/"selected_weights.npz", state)
    model.load_state_dict(state, strict=True)
    production_style = existing.validate(model, available, config["batch_size"], weights)
    operational = own_metrics(production_style, cohort["summary"]["validation"]["full_support"])
    names = ("effective.json", "epochs.jsonl", "checkpoint_best.pt", "checkpoint_last.pt", "selected_weights.npz")
    receipt = {"effective": record, "best": best, "completed_epochs": epoch, "validation_operational": operational,
               "selection": "matched Validation Macro-F1, then Weighted-F1, then earliest epoch",
               "sha256": {name: file_sha256(target/name) for name in names}}
    existing.dump(target/"training_receipt.json", receipt)


if __name__ == "__main__":
    main()
