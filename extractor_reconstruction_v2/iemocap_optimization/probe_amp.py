"""Compare native FP32 and scaled AMP gradients on a fixed Canonical Train batch."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from train_native import CANONICAL_SHA256, HEALTHY, INPUT_SHA, UtteranceCNN, file_sha256, read_dialogue, stack_clips
from replay_selected import model_from_weights


def grad_snapshot(model, views, labels, amp, scale):
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=amp):
        logits = model(views)
        objective = F.cross_entropy(logits, labels)
    (objective * scale).backward()
    layers = {}
    for name in ("spatio_temporal", "dense", "classifier"):
        layer = getattr(model, name)
        layers[name] = torch.cat([param.grad.flatten().float() for param in layer.parameters()]) / scale
    return objective.item(), logits.detach().float(), layers


def summarize(model, batch, labels):
    fp32, exact, true_grad = grad_snapshot(model, batch, labels, False, 1)
    fp16, approx, amp_grad = grad_snapshot(model, batch, labels, True, 8192)
    return {
        "fp32_ce": fp32, "amp_ce": fp16,
        "max_logit_delta": (exact - approx).abs().max().item(),
        "argmax_same": int((exact.argmax(1) == approx.argmax(1)).sum().item()),
        "gradients": {
            key: {
                "amp_finite": bool(torch.isfinite(amp_grad[key]).all().item()),
                "cosine": F.cosine_similarity(grad, amp_grad[key], dim=0).item(),
                "relative_l2": ((grad - amp_grad[key]).norm() / grad.norm()).item(),
            }
            for key, grad in true_grad.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "canonical", "trained-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--host-gpu", required=True, type=int, choices=HEALTHY)
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.host_gpu) or torch.cuda.device_count() != 1
            or file_sha256(args.canonical) != CANONICAL_SHA256):
        raise ValueError("Unexpected GPU or Canonical manifest")
    canonical = json.loads(args.canonical.read_bytes())["datasets"]["IEMOCAP"]["splits"]["train"]["dialogue_ids"]
    receipt = json.loads((args.cache / "receipt.json").read_bytes())
    if receipt["source_manifest_sha256"] != INPUT_SHA:
        raise ValueError("Unexpected source video manifest")
    train = [entry for entry in receipt["dialogues"] if entry["role"] == "train"]
    if [entry["dialogue_id"] for entry in train] != canonical:
        raise ValueError("Unexpected training dialogue order")
    config = {"width": 100, "resolution": 48, "fps": 8, "frames": 16}
    video = {"crop_size": config["resolution"], "clip_frames": config["frames"], "clip_stride_frames": 8}
    rng = np.random.default_rng(20261202)
    selected = [train[index] for index in sorted(rng.choice(len(train), 8, replace=False))]
    samples = []
    for entry in selected:
        _, rows = read_dialogue(args.cache, entry, video)
        for index in sorted(rng.choice(len(rows), 2, replace=False)):
            frames, spans, label = rows[index]
            samples.append((frames[spans[len(spans)//2]], label))
    views = stack_clips([frames for frames, _ in samples])
    labels = torch.tensor([label for _, label in samples], device="cuda")
    torch.manual_seed(20261201)
    initial = UtteranceCNN(16, 48, 100, 6).to("cuda", memory_format=torch.channels_last_3d)
    trained_receipt = json.loads((args.trained_run / "training_receipt.json").read_bytes())
    weights = args.trained_run / "selected_weights.npz"
    if trained_receipt["sha256"][weights.name] != file_sha256(weights):
        raise ValueError("Trained comparison weight changed")
    trained = model_from_weights(weights, config).requires_grad_(True)
    trained = trained.to("cuda", memory_format=torch.channels_last_3d)
    result = {
        "train_utterances": len(samples), "test_used": False, "precision_probes_only": True, "optimizer_steps": 0,
        "gradient_scale": 8192, "train_dialogues": len(selected),
        "model_sha256": file_sha256(weights), "host_gpu": args.host_gpu,
        "gpu_uuid": subprocess.check_output(["nvidia-smi", f"--id={args.host_gpu}", "--query-gpu=uuid",
                                             "--format=csv,noheader"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "initialization": summarize(initial, views, labels), "validation_selected": summarize(trained, views, labels),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
