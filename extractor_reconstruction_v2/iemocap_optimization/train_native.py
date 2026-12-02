"""Fit native IEMOCAP 3D-CNN on Canonical Train and select on Validation."""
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
from torch.nn import functional as F

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "iemocap"))
sys.path.insert(0, str(V2 / "formal/iemocap"))
from native_3dcnn import CANONICAL_SHA256, MODES, UtteranceCNN, file_sha256
from fit import minibatches, read_dialogue, save_pt, stack_clips

CLASS_NAMES = ("hap", "sad", "neu", "ang", "exc", "fru")
INPUT_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
MODEL_SHA = "afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1"
HEALTHY = (0, 1, 2, 3, 5, 6, 7)


class ReadoutRegularizedCNN(UtteranceCNN):
    """Apply dropout before the training classifier, leaving the encoded feature unchanged."""

    def __init__(self, frames, resolution, width, classes, dropout):
        super().__init__(frames, resolution, width, classes)
        self.dropout = dropout

    def forward(self, clips):
        return self.classifier(F.dropout(self.encode(clips), self.dropout, self.training))


def load_splits(cache, canonical, video):
    cache_receipt = json.loads((cache / "receipt.json").read_bytes())
    if (file_sha256(canonical) != CANONICAL_SHA256
            or cache_receipt["canonical_sha256"] != CANONICAL_SHA256
            or cache_receipt["source_manifest_sha256"] != INPUT_SHA
            or cache_receipt["native_model_sha256"] != MODEL_SHA
            or file_sha256(V2 / "iemocap/native_3dcnn.py") != MODEL_SHA):
        raise ValueError("Cache, Canonical manifest or native model provenance changed")
    splits = json.loads(canonical.read_bytes())["datasets"]["IEMOCAP"]["splits"]
    expected = [(role, dialogue) for role in MODES for dialogue in splits[role]["dialogue_ids"]]
    entries = cache_receipt["dialogues"]
    if [(entry["role"], entry["dialogue_id"]) for entry in entries] != expected:
        raise ValueError("Expected exclusively ordered Canonical Train and Validation dialogues")
    for role in MODES:
        if sum(entry["rows"] for entry in entries if entry["role"] == role) != splits[role]["utterance_count"]:
            raise ValueError(f"Canonical {role} utterance count changed")
    for entry in entries:
        if entry["path"] != f'{entry["role"]}/{entry["dialogue_id"]}.npz':
            raise ValueError("Cache filename does not match the verified dialogue")
    rows = {role: [] for role in MODES}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for role, dialogue_rows in pool.map(lambda item: read_dialogue(cache, item, video), entries):
            rows[role].extend(dialogue_rows)
    return rows, cache_receipt


def metrics(confusion):
    support = confusion.sum(1)
    predictions = confusion.sum(0)
    correct = confusion.diagonal()
    precision = correct / np.maximum(predictions, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(predictions + support, 1)
    return {
        "accuracy": float(correct.sum() / support.sum()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1 @ support / support.sum()),
        "precision": precision.tolist(), "recall": recall.tolist(), "class_f1": f1.tolist(),
        "support": support.tolist(), "predicted": predictions.tolist(), "confusion": confusion.tolist(),
    }


def gradient_norms(model):
    result = {}
    for name in ("spatio_temporal", "dense", "classifier"):
        grads = [p.grad for p in getattr(model, name).parameters()]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(grad) for grad in grads])).item()
        result[name] = norm if math.isfinite(norm) else None
    return result


def train_epoch(model, rows, epoch, config, optimizer, scaler, class_weights):
    model.train()
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch]))
    order = rng.permutation(len(rows))
    supports = torch.zeros(36, device="cuda", dtype=torch.int64)
    totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    probes = []
    skips, amp = 0, config["amp"]
    for start in range(0, len(order), config["batch_size"]):
        batch = order[start:start+config["batch_size"]]
        chosen = [rows[index] for index in batch]
        x = stack_clips([frames[spans[rng.integers(len(spans))]] for frames, spans, _ in chosen])
        y = torch.tensor([label for _, _, label in chosen], device="cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            logits = model(x)
            item_loss = F.cross_entropy(logits, y, reduction="none")
            weight = class_weights[y]
            loss = (item_loss * weight).sum() / weight.sum()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if start == 0 or start + len(batch) == len(order):
            probes.append(gradient_norms(model))
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skips += scaler.get_scale() < scale
        with torch.no_grad():
            supports += torch.bincount(y * 6 + logits.argmax(1), minlength=36)
            totals += torch.stack(((item_loss * weight).sum(), weight.sum(), item_loss.sum()))
    numerator, denominator, unweighted = totals.cpu().tolist()
    if not all(map(math.isfinite, (numerator, denominator, unweighted))):
        raise ValueError("Non-finite Train CE")
    return {
        **metrics(supports.cpu().numpy().reshape(6, 6)),
        "weighted_loss": numerator / denominator, "loss": unweighted / len(rows),
        "gradient_norm_first_last": probes, "amp_skips": skips, "amp_end_scale": scaler.get_scale(),
        "windows": len(rows),
    }


@torch.inference_mode()
def validate(model, rows, batch_size, class_weights):
    model.eval()
    windows = [(i, frames, span) for i, (frames, spans, _) in enumerate(rows) for span in spans]
    accumulator = np.zeros((len(rows), 6), dtype=np.float64)
    counts = np.zeros(len(rows), dtype=np.int64)
    for chunk in minibatches(windows, batch_size):
        indices = np.array([i for i, _, _ in chunk])
        logits = model(stack_clips([frames[span] for _, frames, span in chunk])).float().cpu().numpy()
        np.add.at(accumulator, indices, logits)
        np.add.at(counts, indices, 1)
    if not np.all(counts) or not np.isfinite(accumulator).all():
        raise ValueError("Invalid Validation window coverage or logits")
    targets = np.array([label for _, _, label in rows])
    logits = accumulator / counts[:, None]
    item_loss = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(targets), reduction="none").numpy()
    weights = class_weights[targets]
    confusion = np.zeros((6, 6), dtype=np.int64)
    np.add.at(confusion, (targets, logits.argmax(1)), 1)
    return {**metrics(confusion), "loss": float(item_loss.mean()),
            "weighted_loss": float(np.average(item_loss, weights=weights)), "windows": len(windows)}


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_weights(path, state):
    staged = path.with_suffix(".part")
    with staged.open("wb") as handle:
        np.savez(handle, **{key: tensor.detach().cpu().numpy() for key, tensor in state.items()})
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cache", "cache-config", "canonical", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--host-gpu", type=int, choices=HEALTHY, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.host_gpu)):
        raise ValueError("Expected exactly one assigned healthy GPU")
    host_gpu = subprocess.check_output(["nvidia-smi", f"--id={args.host_gpu}",
                                        "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"], text=True).strip()
    if host_gpu.split(",", 1)[0] != args.gpu_uuid:
        raise ValueError(f"Unexpected host GPU: {host_gpu}")
    config = json.loads(args.config.read_bytes())
    reference_video = json.loads(args.cache_config.read_bytes())["video"]
    cache_inputs = json.loads((args.cache / "receipt.json").read_bytes())
    video = cache_inputs.get("video", reference_video)
    expected_video = {**reference_video, "crop_size": config["resolution"], "fps": config["fps"]}
    if video != expected_video:
        raise ValueError("Decode cache geometry does not match this experiment")
    frames = config["frames"]
    video = {**video, "clip_frames": frames, "clip_stride_frames": frames // 2}
    seed = config["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows, cache_receipt = load_splits(args.cache, args.canonical, video)
    if cache_receipt["reference_config_sha256"] != file_sha256(args.cache_config):
        raise ValueError("Decode cache configuration hash differs")
    train_counts = np.bincount([row[2] for row in rows["train"]], minlength=6)
    if not np.all(train_counts) or not rows["validation"]:
        raise ValueError("Train class or Validation data unavailable")
    if config["class_weight"] == "sqrt_inverse":
        weights = 1 / np.sqrt(train_counts)
        weights /= weights.mean()
    elif config["class_weight"] == "uniform":
        weights = np.ones(6)
    else:
        raise ValueError("Unknown class weight")
    gpu_weights = torch.tensor(weights, dtype=torch.float32, device="cuda")
    dropout = config.get("readout_dropout", 0.0)
    if not 0 <= dropout < 1:
        raise ValueError("Invalid readout dropout")
    model = ReadoutRegularizedCNN(frames, config["resolution"], config["width"], 6, dropout)
    model.to("cuda", memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=config["lr"] * .05)
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    effective = {
        **config, "window_stride": video["clip_stride_frames"], "host_gpu": host_gpu, "host_gpu_index": args.host_gpu,
        "host": platform.node(), "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "class_order": CLASS_NAMES, "train_counts": train_counts.tolist(),
        "weights": weights.tolist(), "usable_rows": {role: len(rows[role]) for role in MODES},
        "parameters": sum(param.numel() for param in model.parameters()),
        "canonical_sha256": CANONICAL_SHA256, "model_sha256": MODEL_SHA, "source_sha256": file_sha256(__file__),
        "loader_sha256": file_sha256(V2 / "formal/iemocap/fit.py"),
        "cache_config_sha256": file_sha256(args.cache_config), "cache_receipt_sha256": file_sha256(args.cache / "receipt.json"),
        "experiment_config_sha256": file_sha256(args.config), "source_manifest_sha256": INPUT_SHA,
        "test_used": False,
    }
    dump(output / "effective.json", effective)
    print(json.dumps(effective), flush=True)
    best = None
    best_rank = (-1.0, -1.0)
    with (output / "epochs.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(1, config["epochs"] + 1):
            start = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            train = train_epoch(model, rows["train"], epoch, config, optimizer, scaler, gpu_weights)
            validation = validate(model, rows["validation"], config["batch_size"], weights)
            scheduler.step()
            record = {"epoch": epoch, "lr": lr, "train": train, "validation": validation,
                      "seconds": time.monotonic() - start, "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            print(json.dumps(record, allow_nan=False), flush=True)
            history.write(json.dumps(record, allow_nan=False) + "\n")
            history.flush()
            rank = (validation["macro_f1"], validation["weighted_f1"])
            improved = rank > best_rank
            if improved:
                best_rank, best = rank, record
                state = model.state_dict()
                save_pt(output / "checkpoint_best.pt", {"model": state, "metrics": record, "config": effective})
                export_weights(output / "selected_weights.npz", state)
            stop = epoch >= config["min_epochs"] and epoch - best["epoch"] >= config["patience"]
            if epoch % 5 == 0 or stop or epoch == config["epochs"]:
                save_pt(output / "checkpoint_last.pt",
                        {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state_all(),
                         "metrics": record, "config": effective})
            if stop:
                break
    artifacts = ("effective.json", "epochs.jsonl", "selected_weights.npz", "checkpoint_best.pt", "checkpoint_last.pt")
    receipt = {
        "effective": effective, "epochs_completed": epoch, "early_stopped": epoch < config["epochs"], "best": best,
        "sha256": {name: file_sha256(output / name) for name in artifacts},
    }
    dump(output / "training_receipt.json", receipt)


if __name__ == "__main__":
    main()
