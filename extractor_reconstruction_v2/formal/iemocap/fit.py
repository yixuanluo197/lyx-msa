"""Fit one Canonical IEMOCAP native 3D-CNN width and freeze the Validation winner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

V2_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2_DIR / "iemocap"))
from native_3dcnn import CANONICAL_SHA256, MODES, UtteranceCNN, clip_indices, file_sha256

PROTOCOL = Path(__file__).with_name("protocol.json")


def read_dialogue(cache, item, video):
    path = cache / item["path"]
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Cache digest mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        frames, offsets, labels, ids, reasons = (
            data[name] for name in ("frames", "offsets", "labels", "utterance_ids", "missing_reason"))
    size = video["crop_size"]
    if (frames.shape != (item["frames"], 3, size, size) or frames.dtype != np.float32
            or not np.isfinite(frames).all()):
        raise ValueError(f"Invalid RGB cache: {path}")
    if (len(labels) != item["rows"] or len(ids) != len(labels) or len(offsets) != len(labels)+1
            or offsets[0] != 0 or offsets[-1] != len(frames) or np.any(np.diff(offsets) < 0)
            or np.any((labels < -1) | (labels > 5))
            or not np.array_equal(np.diff(offsets) == 0, reasons != "")):
        raise ValueError(f"Inconsistent cache rows: {path}")
    kept = []
    for i, (lower, upper) in enumerate(zip(offsets[:-1], offsets[1:])):
        if lower != upper and labels[i] >= 0:
            spans = np.asarray(clip_indices(upper-lower, video["clip_frames"], video["clip_stride_frames"]), dtype=np.int64)
            kept.append((frames[lower:upper], spans, int(labels[i])))
    return item["role"], kept


def load_cache(cache, video, protocol, protocol_path):
    receipt = json.loads((cache / "receipt.json").read_bytes())
    if (receipt["canonical_sha256"] != CANONICAL_SHA256 or receipt["protocol_sha256"] != file_sha256(protocol_path)
            or receipt["native_model_sha256"] != protocol["native_model_sha256"]
            or receipt["reference_config_sha256"] != protocol["reference_config_sha256"]):
        raise ValueError("Training input receipt is not bound to the current Canonical protocol")
    roles = {role: [] for role in MODES}
    counts = {role: 0 for role in MODES}
    keys = set()
    for item in receipt["dialogues"]:
        role, dialogue = item["role"], item["dialogue_id"]
        if role not in MODES or dialogue in keys or item["path"] != f"{role}/{dialogue}.npz":
            raise ValueError("Cache contains an unexpected dialogue or split")
        keys.add(dialogue)
        counts[role] += item["rows"]
    if counts != {"train": 5163, "validation": 647} or len(keys) != 120:
        raise ValueError("Incomplete Canonical IEMOCAP cache")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for role, rows in pool.map(lambda item:read_dialogue(cache, item, video), receipt["dialogues"]):
            roles[role].extend(rows)
    return roles, receipt


def stack_clips(clips):
    batch = np.stack(clips).transpose(0, 2, 1, 3, 4)
    return torch.from_numpy(batch).to("cuda", memory_format=torch.channels_last_3d)


def minibatches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i+size]


def train_epoch(model, rows, epoch, protocol, optimizer, scaler, weights):
    model.train()
    rng = np.random.default_rng(np.random.SeedSequence([protocol["seed"], epoch]))
    aggregate = 0.0
    targets_seen = 0
    for indices in minibatches(rng.permutation(len(rows)), protocol["batch_size"]):
        clips, targets = [], []
        for index in indices:
            frames, spans, label = rows[index]
            clips.append(frames[spans[rng.integers(len(spans))]])
            targets.append(label)
        x = stack_clips(clips)
        y = torch.tensor(targets, device="cuda", dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            logits = model(x)
            loss = F.cross_entropy(logits, y, weight=weights)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        aggregate += loss.item() * len(indices)
        targets_seen += len(indices)
    return aggregate / targets_seen


@torch.inference_mode()
def validate(model, rows, batch_size):
    model.eval()
    clips = [(i, frames[span]) for i, (frames, spans, _) in enumerate(rows) for span in spans]
    accum = np.zeros((len(rows), 6), dtype=np.float64)
    totals = np.zeros(len(rows), dtype=np.int64)
    for chunk in minibatches(clips, batch_size):
        indices = np.asarray([i for i, _ in chunk], dtype=np.int64)
        logits = model(stack_clips([x for _, x in chunk])).float().cpu().numpy()
        np.add.at(accum, indices, logits)
        np.add.at(totals, indices, 1)
    if not np.isfinite(accum).all() or np.any(totals == 0):
        raise ValueError("Invalid Validation predictions")
    targets = [label for _, _, label in rows]
    predictions = (accum / totals[:, None]).argmax(axis=1)
    confusion = np.zeros((6, 6), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    true_support, predicted_support = confusion.sum(axis=1), confusion.sum(axis=0)
    class_f1 = 2 * confusion.diagonal() / np.maximum(true_support + predicted_support, 1)
    return {
        "accuracy": float(np.mean(np.asarray(targets) == predictions)),
        "macro_f1": float(np.mean(class_f1)),
        "weighted_f1": float(np.dot(class_f1, true_support)/len(rows)),
        "class_f1": class_f1.tolist(), "confusion": confusion.tolist(), "windows": len(clips),
    }


def save_pt(path, payload):
    stage = path.with_suffix(".part")
    torch.save(payload, stage)
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int, choices=(100, 512))
    parser.add_argument("--host-gpu", required=True, type=int, choices=(1, 7))
    parser.add_argument("--host-gpu-uuid", required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--reference-config", type=Path, default=V2_DIR / "iemocap/cmn_style_100.json")
    args = parser.parse_args()
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.host_gpu)):
        raise ValueError("Expected exactly the assigned health-checked GPU")
    host_gpu = subprocess.check_output(["nvidia-smi", f"--id={args.host_gpu}",
        "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"], text=True).strip()
    if host_gpu.split(",", 1)[0] != args.host_gpu_uuid:
        raise ValueError(f"Unexpected GPU identity: {host_gpu}")
    protocol = json.loads(args.protocol.read_bytes())
    source = V2_DIR / "iemocap/native_3dcnn.py"
    config = args.reference_config
    if file_sha256(source) != protocol["native_model_sha256"] or file_sha256(config) != protocol["reference_config_sha256"]:
        raise ValueError("Native architecture or shared preprocessing changed")
    settings = json.loads(config.read_bytes())
    video = settings["video"]
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(protocol["seed"])
    np.random.seed(protocol["seed"])
    torch.manual_seed(protocol["seed"])
    torch.cuda.manual_seed_all(protocol["seed"])
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    roles, cache_receipt = load_cache(args.cache, video, protocol, args.protocol)
    train_frequency = np.bincount([label for _, _, label in roles["train"]], minlength=6)
    weights = np.sqrt(1.0 / train_frequency)
    weights /= weights.mean()
    if not np.isfinite(weights).all() or len(roles["validation"]) == 0:
        raise ValueError("Training classes or Validation examples are missing")
    weights_gpu = torch.tensor(weights, dtype=torch.float32, device="cuda")
    model = UtteranceCNN(video["clip_frames"], video["crop_size"], args.width, 6)
    model = model.to("cuda", memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol["learning_rate"], weight_decay=protocol["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, protocol["epochs"], eta_min=0.05*protocol["learning_rate"])
    scaler = torch.cuda.amp.GradScaler()
    effective = {
        "protocol_sha256": file_sha256(args.protocol), "fit_sha256": file_sha256(__file__),
        "cache_receipt_sha256": file_sha256(args.cache / "receipt.json"),
        "canonical_sha256": CANONICAL_SHA256, "native_model_sha256": file_sha256(source),
        "reference_config_sha256": file_sha256(config), "source_manifest_sha256": cache_receipt["source_manifest_sha256"],
        "host": platform.node(), "gpu": host_gpu, "host_gpu_index": args.host_gpu,
        "torch": str(torch.__version__), "numpy": str(np.__version__), "cuda": torch.version.cuda,
        "width": args.width, "train_usable": len(roles["train"]), "validation_usable": len(roles["validation"]),
        "train_class_counts": train_frequency.tolist(), "train_class_weights": weights.tolist(),
        "parameters": sum(p.numel() for p in model.parameters()), "seed": protocol["seed"],
        "precision": "training AMP fp16 with GradScaler; Validation FP32",
    }
    print(json.dumps(effective, ensure_ascii=False), flush=True)
    (args.output/"effective.json").write_text(json.dumps(effective, indent=2)+"\n")
    rank, best = (-1.0, -1.0), None
    with (args.output/"epoch_metrics.jsonl").open("x", encoding="utf-8") as epoch_log:
        for epoch in range(1, protocol["epochs"]+1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            loss = train_epoch(model, roles["train"], epoch, protocol, optimizer, scaler, weights_gpu)
            metrics = validate(model, roles["validation"], protocol["batch_size"])
            schedule.step()
            current = (metrics["macro_f1"], metrics["weighted_f1"])
            row = {"epoch": epoch, "lr": lr, "train_loss": loss, "validation": metrics,
                   "elapsed_seconds": round(time.monotonic()-started, 4),
                   "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "amp_scale": scaler.get_scale()}
            print(json.dumps(row), flush=True)
            epoch_log.write(json.dumps(row)+"\n")
            epoch_log.flush()
            payload = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": schedule.state_dict(), "scaler": scaler.state_dict(),
                       "rng_cpu": torch.get_rng_state(), "rng_gpu": torch.cuda.get_rng_state_all(),
                       "validation": metrics, "effective": effective}
            save_pt(args.output/"checkpoint_last.pt", payload)
            if current > rank:
                rank, best = current, row
                save_pt(args.output/"checkpoint_best.pt", payload)
                np.savez(args.output/"frozen_best.npz", **{
                    key: param.detach().cpu().numpy() for key, param in model.state_dict().items()})
    results = {
        **effective, "epochs_completed": protocol["epochs"], "selected": best,
        "selection": protocol["checkpoint_selection"],
        "weights_sha256": file_sha256(args.output / "frozen_best.npz"),
        "checkpoint_best_sha256": file_sha256(args.output / "checkpoint_best.pt"),
        "checkpoint_last_sha256": file_sha256(args.output / "checkpoint_last.pt"),
        "epoch_metrics_sha256": file_sha256(args.output / "epoch_metrics.jsonl"),
    }
    (args.output/"training_receipt.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
