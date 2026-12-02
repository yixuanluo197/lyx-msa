"""Replay one selected 3D-CNN checkpoint on fixed raw Train/Validation clips."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "iemocap"))
from native_3dcnn import UtteranceCNN, file_sha256, smoke_rows, write_split

TV_MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"


def model_from_weights(weights, configuration):
    model = UtteranceCNN(configuration["frames"], configuration["resolution"], configuration["width"], 6)
    state = model.state_dict()
    with np.load(weights, allow_pickle=False) as archive:
        if set(state) != set(archive.files):
            raise ValueError("Selected weights do not match the native architecture")
        for name, expected in state.items():
            recorded = archive[name]
            if recorded.shape != tuple(expected.shape) or recorded.dtype != np.float32 or not np.isfinite(recorded).all():
                raise ValueError(f"Invalid tensor {name}")
            state[name] = torch.from_numpy(recorded)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "canonical", "manifest", "reference", "ffmpeg", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = json.loads((args.run / "training_receipt.json").read_bytes())
    configuration = receipt["effective"]
    weights = args.run / "selected_weights.npz"
    if configuration["test_used"] or receipt["sha256"][weights.name] != file_sha256(weights):
        raise ValueError("Weights or Train/Validation scope differs from the run receipt")
    reference = json.loads(args.reference.read_bytes())
    if (file_sha256(args.manifest) != TV_MANIFEST_SHA256
            or file_sha256(args.reference) != configuration["cache_config_sha256"]
            or file_sha256(args.ffmpeg) != reference["ffmpeg_sha256"]):
        raise ValueError("Raw source, base geometry or FFmpeg digest changed")
    reference["video"].update(crop_size=configuration["resolution"], fps=configuration["fps"],
                               clip_frames=configuration["frames"], clip_stride_frames=configuration["window_stride"])
    reference["embedding_width"] = configuration["width"]
    roles = smoke_rows(args.manifest, args.canonical, 8)
    model = model_from_weights(weights, configuration)
    args.output.mkdir(parents=True, exist_ok=False)
    records = {role: write_split(args.output, role, model, rows, args.ffmpeg, reference) for role, rows in roles.items()}
    if any(row["valid_rows"] != 8 for row in records.values()):
        raise ValueError("One or more fixed source smoke rows did not yield valid features")
    summary = {"run": configuration["name"], "weights_sha256": file_sha256(weights),
               "video": reference["video"], "smoke": records, "test_used": False}
    (args.output / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
