"""Real same-crop checks of the frozen V0 and V3 DenseFace entry points."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from meld_visual_reconstruction_v3.assets import file_sha, row_key
from meld_visual_reconstruction_v3.review import read_gray_sample

SEED = "MELD-V0-V3-same-crop-v1"


def sample_crops(assets, per_split=32, per_utterance=4):
    """Select old-valid MELD rows by a label-blind hash, and stream their crops."""
    if set(assets["rows"]) != {"train", "validation"}:
        raise ValueError("Same-crop checks require explicit Train/Validation only")
    values, offsets, selected = [], [0], []
    for split in ("train", "validation"):
        rows = [r for r, valid in zip(assets["rows"][split], assets["baseline"][split]["v0_valid"], strict=True) if valid]
        rows.sort(key=lambda r: sha256(f"{SEED}/{split}/{row_key(r)}".encode()).hexdigest())
        for row in rows[:per_split]:
            crops = read_gray_sample(assets["crops"][split]["v0"][row_key(row)], maximum=per_utterance)
            if not len(crops):
                raise ValueError("A valid V0 row has no authenticated crops")
            values.append(crops)
            offsets.append(offsets[-1] + len(crops))
            selected.append((split, row_key(row)))
    if not values:
        raise ValueError("No old-valid crops available for actual encoder checks")
    gray = np.concatenate(values)
    return gray, np.asarray(offsets, dtype=np.int64), {"sampling_seed": SEED,
        "sample_utterances": len(selected), "sample_frames": len(gray),
        "sample_keys_sha256": sha256(json.dumps(selected).encode()).hexdigest(),
        "input_crops_sha256": sha256(gray.tobytes()).hexdigest(),
        "labels_used_for_selection": False, "pixels_publicly_uploaded": False}


def numerical_comparison(left, right):
    if left.shape != right.shape or left.dtype != np.float32 or right.dtype != np.float32:
        raise ValueError("Encoder outputs must share finite float32 shape")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite encoder output")
    delta = np.abs(left.astype(np.float64) - right)
    return {"shape": list(left.shape), "max_absolute_error": float(delta.max()),
            "mean_absolute_error": float(delta.mean()), "bitexact": left.tobytes() == right.tobytes(),
            "within_declared_tolerance": bool(np.allclose(left, right, atol=1e-5, rtol=1e-5)),
            "atol": 1e-5, "rtol": 1e-5}


def _state_digest(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_check(assets, private, repo, *, gpu=None, gpu_uuid=None):
    """Run CPU and optional UUID-bound GPU checks; no fitting or new media decode."""
    import torch
    from audio_visual_reconstruction.denseface import Encoder, CHECKPOINT_SHA256, MODEL_SOURCE_SHA256
    from audio_visual_reconstruction.meld_visual import pool_embeddings
    from meld_visual_reconstruction_v3.run import pool

    private, repo = Path(private), Path(repo)
    gray, offsets, metadata = sample_crops(assets)
    if file_sha(assets["paths"]["denseface_checkpoint"]) != CHECKPOINT_SHA256:
        raise ValueError("Frozen shared checkpoint differs")
    devices = ["cpu"]
    if gpu is not None:
        actual = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        if actual != gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
            raise ValueError("Bind and verify the physical local GPU before inference")
        devices.append("cuda:0")
    torch.set_num_threads(1)
    checks, cpu_reference = [], None
    for device in devices:
        old = Encoder.load(assets["paths"]["denseface_checkpoint"], device=device, frame_batch_size=16)
        new = Encoder.load(assets["paths"]["denseface_checkpoint"], device=device, frame_batch_size=32)
        before = _state_digest(old.model)
        if before != _state_digest(new.model):
            raise ValueError("V0/V3 instantiated encoder states differ")
        v0, v3 = old.encode(gray), new.encode(gray)
        frames = numerical_comparison(v0, v3)
        historical_pool = pool_embeddings(old, gray, offsets)
        independent_pool = []
        for start, stop in zip(offsets[:-1], offsets[1:]):
            middle = int(start + max(1, (stop - start) // 2))
            blocks = [v3[start:middle], v3[middle:stop]]
            tracks = [{"feature": block.mean(axis=0, dtype=np.float64).astype(np.float32), "feature_frames": len(block)}
                      for block in blocks if len(block)]
            independent_pool.append(pool(tracks, list(range(len(tracks)))))
        pooled = numerical_comparison(historical_pool, np.stack(independent_pool))
        after = _state_digest(old.model)
        if before != after or after != _state_digest(new.model):
            raise ValueError("Inference changed frozen DenseFace state")
        cross_device = None if cpu_reference is None else numerical_comparison(cpu_reference, v3)
        if device == "cpu":
            cpu_reference = v3.copy()
        checks.append({"device": device, "physical_gpu": gpu if device != "cpu" else None,
                       "gpu_uuid": gpu_uuid if device != "cpu" else None,
                       "v0_batch_frames": 16, "v3_batch_frames": 32, "frame_outputs": frames,
                       "same_crop_pooling_roundoff": pooled, "cpu_vs_device_v3_outputs": cross_device,
                       "frozen_state_sha256": before,
                       "weights_changed": False, "training_performed": False})
        del old, new
        if device != "cpu":
            torch.cuda.empty_cache()
    result = {**metadata, "status": "completed", "same_encoder_source": True,
              "experiment_code_sha256": file_sha(__file__),
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                          "cudnn_benchmark": torch.backends.cudnn.benchmark,
                          "cudnn_deterministic": torch.backends.cudnn.deterministic},
              "checkpoint_sha256": CHECKPOINT_SHA256, "model_source_sha256": MODEL_SOURCE_SHA256,
              "checks": checks, "all_within_tolerance": all(r["frame_outputs"]["within_declared_tolerance"]
                    and r["same_crop_pooling_roundoff"]["within_declared_tolerance"] for r in checks),
              "interpretation": "Shared frozen Encoder source/state checked at V0 and V3 batch settings. Pooling test isolates two-stage float32 rounding; native crops/track choices are compared separately.",
              "human_review_status": "PENDING_HUMAN_REVIEW"}
    private.mkdir(parents=True, exist_ok=True)
    path = private / "ENCODER_SAME_CROP_CHECK.json"
    raw = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if path.exists() and path.read_text() != raw:
        raise ValueError("Existing encoder evidence differs; choose a new namespace")
    path.write_text(raw)
    return result
