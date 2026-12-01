"""Exercise the native DenseFace embedding on verified V2 Train/Validation crops."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from denseface import DenseFace, load_npz_state, save_npz_state, sha256_file


CONFIG = Path(__file__).with_name("config.json")
OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "features_reconstructed_v2/meld"


def checked_output(path):
    if not path.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("MELD V2 outputs must stay below features_reconstructed_v2/meld")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def build_model(args, seed):
    if args.initialize_smoke:
        checked_output(args.initialize_smoke)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = DenseFace()
        save_npz_state(model, args.initialize_smoke)
        digest = sha256_file(args.initialize_smoke)
        model = load_npz_state(model, args.initialize_smoke, digest)
        return model, digest, "random_initialization_for_engineering_smoke_only"
    if not args.checkpoint_sha256:
        raise ValueError("External inference weights require the expected SHA-256")
    model = load_npz_state(DenseFace(), args.checkpoint, args.checkpoint_sha256)
    return model, args.checkpoint_sha256, "external_checkpoint_pretraining_provenance_requires_review"


def load_inputs(path, config):
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if receipt["config_sha256"] != sha256_file(CONFIG) or receipt["face_inputs_sha256"] != sha256_file(path):
        raise ValueError("Face package does not match its receipt or the current V2 config")
    if receipt["manifest_sha256"] != config["canonical_smoke_manifest_sha256"]:
        raise ValueError("Unexpected Canonical small-sample manifest")
    meta = receipt["rows"]
    if not meta or any(record["split"] not in ("train", "validation") for record in meta):
        raise ValueError("Only the Canonical Train/Validation smoke package is accepted")
    keys = {(row["dialogue_id"], row["utterance_id"]) for row in meta}
    if len(keys) != len(meta) or not 1 <= len(meta) <= 16 or len(meta) != receipt["row_count"]:
        raise ValueError("Face package must contain distinct small-sample row keys")
    with np.load(path, allow_pickle=False) as source:
        frames, offsets = source["gray_frames"], source["offsets"]
    if (frames.dtype != np.uint8 or frames.shape != (receipt["frame_count"], 64, 64)
            or offsets.dtype != np.int64 or offsets.shape != (len(meta) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(frames) or np.any(np.diff(offsets) < 0)):
        raise ValueError("Mismatched face package array shapes or offsets")
    return frames, offsets, meta


@torch.inference_mode()
def embed(model, frames, offsets, gray):
    if len(frames):
        pixels = (frames.astype(np.float32) - gray["mean"]) / gray["std"]
        batch = torch.from_numpy(pixels[:, None, :, :])
        all_frames = np.concatenate([model.embedding(part).numpy() for part in batch.split(16)])
    else:
        all_frames = np.empty((0, model.output_dim), dtype=np.float32)
    features = np.zeros((len(offsets) - 1, model.output_dim), dtype=np.float32)
    for index, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if end > begin:
            features[index] = all_frames[begin:end].mean(axis=0, dtype=np.float64)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face-inputs", required=True, type=Path)
    assets = parser.add_mutually_exclusive_group(required=True)
    assets.add_argument("--initialize-smoke", type=Path, metavar="WEIGHTS_NPZ")
    assets.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    checked_output(args.output)
    checked_output(args.output.with_suffix(".json"))
    torch.set_num_threads(2)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    frames, offsets, rows = load_inputs(args.face_inputs, config)
    model, weight_hash, weight_kind = build_model(args, config["smoke_only_random_seed"])
    features = embed(model, frames, offsets, config["gray_normalization"])
    repeated = embed(model, frames, offsets, config["gray_normalization"])
    reasons = np.asarray([row["missing_reason"] for row in rows], dtype=str)
    valid = np.diff(offsets) > 0
    if (not np.array_equal(features, repeated) or not np.isfinite(features).all()
            or not np.array_equal(valid, reasons == "") or np.any(features[~valid] != 0)
            or np.any(~np.any(features[valid], axis=1))):
        raise ValueError("DenseFace smoke output fails integrity or repeated-forward checks")
    with args.output.open("xb") as stream:
        np.savez(stream, features=features, valid=valid, missing_reason=reasons,
                 **{name: np.asarray([row[name] for row in rows], dtype=dtype)
                    for name, dtype in (("split", str), ("dialogue_id", np.int64),
                                        ("utterance_id", np.int64), ("utterance_index", np.int64))})
    receipt = {
        "scope": "canonical_train_validation_engineering_only",
        "weight_kind": weight_kind,
        "weight_sha256": weight_hash, "config_sha256": sha256_file(CONFIG),
        "model_source_sha256": sha256_file(Path(__file__).with_name("denseface.py")),
        "feature_extractor_source_sha256": sha256_file(Path(__file__)),
        "face_inputs_sha256": sha256_file(args.face_inputs), "feature_sha256": sha256_file(args.output),
        "shape": list(features.shape), "dtype": str(features.dtype), "valid_count": int(valid.sum()),
        "valid_per_role": dict(Counter(row["split"] for row, accepted in zip(rows, valid) if accepted)),
        "invalid_reasons": dict(Counter(reason for reason in reasons if reason)),
        "frame_count": len(frames), "repeat_bitwise_equal": True,
        "torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu", "frame_batch_size": 16,
    }
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
