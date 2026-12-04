"""Frozen MMIN-style FER+ DenseFace encoder shared by the raw video extractors."""

from pathlib import Path

import numpy as np
import torch

from extractor_reconstruction_v2.meld import denseface as v2


REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "features_reconstructed_v2/formal/meld/run_seed42/denseface_ferplus_frozen.npz"
CHECKPOINT_SHA256 = "6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39"
MODEL_SOURCE_SHA256 = "ce1127abb2d58d26e3b7966d0b8b14e5cbc6e9652525d48c309424cf89a1b54f"
MMIN_COMMIT = "69a45fedff66fa0da74205ad425440c1ee8f6d1f"
GRAY_MEAN, GRAY_STD, SIZE, WIDTH = 131.0754, 47.858177, 64, 342


class Encoder:
    def __init__(self, model, device, frame_batch_size, weight_sha256):
        self.model = model
        self.device = device
        self.frame_batch_size = frame_batch_size
        self.weight_sha256 = weight_sha256

    @classmethod
    def load(cls, checkpoint=CHECKPOINT, expected_sha256=CHECKPOINT_SHA256, device="cpu", frame_batch_size=16):
        if frame_batch_size < 1 or v2.sha256_file(v2.__file__) != MODEL_SOURCE_SHA256:
            raise ValueError("Unapproved DenseFace graph or invalid frame batch size")
        device = torch.device(device)
        model = v2.load_npz_state(v2.DenseFace(), checkpoint, expected_sha256).to(device)
        return cls(model, device, frame_batch_size, expected_sha256)

    @torch.inference_mode()
    def encode(self, gray_uint8):
        frames = np.asarray(gray_uint8)
        if frames.ndim != 3 or frames.shape[1:] != (SIZE, SIZE) or frames.dtype != np.uint8:
            raise ValueError("Expected prealigned 64×64 uint8 gray frames")
        if not len(frames):
            return np.empty((0, WIDTH), dtype=np.float32)

        outputs = []
        for begin in range(0, len(frames), self.frame_batch_size):
            pixels = frames[begin : begin + self.frame_batch_size].astype(np.float32)
            pixels = (pixels - GRAY_MEAN) / GRAY_STD
            batch = torch.from_numpy(pixels[:, None]).to(self.device)
            outputs.append(self.model.embedding(batch).cpu().numpy())
        features = np.concatenate(outputs)
        if features.shape != (len(frames), WIDTH) or not np.isfinite(features).all():
            raise RuntimeError("Expected finite native DenseFace activations")
        return features

    def receipt(self):
        return {
            "mmin_commit": MMIN_COMMIT,
            "weights_origin": "LYX FER+ V2, epoch 24, frozen by deduplicated FER+ Validation Macro-F1",
            "weight_sha256": self.weight_sha256,
            "model_source_sha256": MODEL_SOURCE_SHA256,
            "shared_encoder_source_sha256": v2.sha256_file(__file__),
            "gray_mean": GRAY_MEAN,
            "gray_std": GRAY_STD,
            "frame_batch_size": self.frame_batch_size,
            "torch": str(torch.__version__),
            "device": str(self.device),
            "device_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "precision": "float32",
        }
