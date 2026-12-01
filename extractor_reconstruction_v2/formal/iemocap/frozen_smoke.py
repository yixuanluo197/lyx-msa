"""Replay frozen IEMOCAP readouts twice on independent raw Train/Validation video samples."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

V2_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V2_DIR / "iemocap"))
from native_3dcnn import UtteranceCNN, file_sha256, smoke_rows, write_split

PROTOCOL = Path(__file__).with_name("protocol.json")
RUNTIME_ROOT = V2_DIR.parent / "features_reconstructed_v2" / "formal" / "iemocap"
SAMPLE_SHA256 = "132de4c5cbca15e36243326e2cf117b0d6cebc52334dd91cd1b2267f48312453"
CONFIGS = {100: "cmn_style_100", 512: "archive_interface_512"}


def load_release(run, width, protocol, protocol_path, reference_path, report_config):
    weight_file = run / "frozen_best.npz"
    training_path = run / "training_receipt.json"
    training = json.loads(training_path.read_bytes())
    if (training["weights_sha256"] != file_sha256(weight_file)
            or training["protocol_sha256"] != file_sha256(protocol_path)
            or training["reference_config_sha256"] != file_sha256(reference_path)
            or training["native_model_sha256"] != file_sha256(V2_DIR/"iemocap/native_3dcnn.py")
            or training["width"] != width or training["epochs_completed"] != protocol["epochs"]):
        raise ValueError(f"Unverified trained weights for width {width}")
    config_path = V2_DIR/"iemocap"/f"{CONFIGS[width]}.json" if report_config is None else report_config
    config = json.loads(config_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    if any(config[name] != reference[name] for name in ("video", "panel", "classes")):
        raise ValueError("Inference and training data recipes differ")
    config["embedding_width"] = width
    video = config["video"]
    model = UtteranceCNN(video["clip_frames"], video["crop_size"], width, config["classes"])
    with np.load(weight_file, allow_pickle=False) as checkpoint:
        model.load_state_dict({name: torch.from_numpy(checkpoint[name]) for name in checkpoint.files}, strict=True)
    return model.eval().requires_grad_(False), config, config_path, weight_file, training_path


def run_replay(args, output):
    protocol = json.loads(args.protocol.read_bytes())
    reference = args.reference_config or V2_DIR/"iemocap/cmn_style_100.json"
    if file_sha256(args.manifest) != SAMPLE_SHA256:
        raise ValueError("Expected the frozen Train/Validation smoke manifest")
    samples = smoke_rows(args.manifest, args.canonical, 8)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    receipts = {}
    for width in CONFIGS:
        model, config, config_path, weight_file, training_path = load_release(
            args.runs/str(width), width, protocol, args.protocol, reference, args.reference_config)
        if file_sha256(args.ffmpeg) != config["ffmpeg_sha256"]:
            raise ValueError("Unexpected ffmpeg digest")
        repeats = []
        for name in ("initial", "replay"):
            target = output / str(width) / name
            target.mkdir(parents=True)
            repeats.append({role:write_split(target, role, model, rows, args.ffmpeg, config)
                            for role, rows in samples.items()})
        if repeats[0] != repeats[1] or not all(entry["valid_rows"] == 8 for entry in repeats[0].values()):
            raise ValueError(f"Frozen raw media repeat failed for width {width}")
        receipts[str(width)] = {
            "width": width, "weights_sha256": file_sha256(weight_file),
            "training_receipt_sha256": file_sha256(training_path), "readout_config_sha256": file_sha256(config_path),
            "bitwise_repeat": True, "splits": repeats[0],
        }
    return {
        "scope": "independent_raw_media_train_validation_replay",
        "canonical_sha256": file_sha256(args.canonical), "smoke_manifest_sha256": file_sha256(args.manifest),
        "ffmpeg_sha256": file_sha256(args.ffmpeg), "protocol_sha256": file_sha256(args.protocol),
        "native_implementation_sha256": file_sha256(V2_DIR/"iemocap/native_3dcnn.py"),
        "implementation_sha256": file_sha256(__file__), "torch": str(torch.__version__),
        "numpy": str(np.__version__), "device": "cpu", "candidates": receipts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("runs", "manifest", "canonical", "ffmpeg", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--reference-config", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    if target == RUNTIME_ROOT or not target.is_relative_to(RUNTIME_ROOT) or target.exists():
        raise ValueError("Use a new subdirectory of the IEMOCAP formal V2 runtime")
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary)/"result"
        result = run_replay(args, stage)
        (stage/"frozen_smoke_receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        stage.rename(target)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
