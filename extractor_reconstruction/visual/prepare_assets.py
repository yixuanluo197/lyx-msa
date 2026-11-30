"""Freeze publicly released FER+ and YuNet inference assets for LYX."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import onnx
from onnx import shape_inference


ASSETS = {
    "emotion-ferplus-8.onnx": (
        "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/"
        "4d016bfebdb4122b1f37511c5a9d40b5c87054a8/emotion-ferplus-8.onnx",
        "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}
SOURCE_DIM = 1024
TARGET_DIM = 342
PROJECTION_SEED = 20261130


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verified_download(path, url, expected):
    if not path.exists():
        temporary = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as remote, temporary.open("xb") as local:
                for block in iter(lambda: remote.read(1024 * 1024), b""):
                    local.write(block)
            if sha256(temporary) != expected:
                raise ValueError(f"Unrecognized asset bytes: {url}")
            temporary.replace(path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if sha256(path) != expected:
        raise ValueError(f"Unrecognized existing asset bytes: {path}")


def export_embedding(source, target):
    model = shape_inference.infer_shapes(onnx.load(source, load_external_data=False))
    logits = model.graph.output[0].name
    by_output = {out: node for node in model.graph.node for out in node.output}
    while by_output[logits].op_type in ("Softmax", "Identity"):
        logits = by_output[logits].input[0]
    classifier = by_output[logits]
    if classifier.op_type == "Add":
        classifier = by_output[classifier.input[0]]
    if classifier.op_type not in ("Gemm", "MatMul"):
        raise ValueError(f"Expected a final linear operator, got {classifier.op_type}")
    embedding = classifier.input[0]
    if by_output[embedding].op_type == "Dropout":
        embedding = by_output[embedding].input[0]
    activation = by_output[embedding].op_type
    if activation not in ("Relu", "Flatten", "Reshape"):
        raise ValueError(f"Unexpected pre-classifier activation: {activation}")
    info = next(item for item in model.graph.value_info if item.name == embedding)
    if info.type.tensor_type.shape.dim[-1].dim_value != SOURCE_DIM:
        raise ValueError("Unexpected FER+ penultimate dimensionality")
    del model.graph.output[:]
    model.graph.output.append(info)
    onnx.checker.check_model(model)
    onnx.save(model, target)
    return {"name": embedding, "operation": activation, "classifier_name": classifier.name}


def projection():
    rng = np.random.default_rng(PROJECTION_SEED)
    matrix, triangle = np.linalg.qr(rng.standard_normal((SOURCE_DIM, TARGET_DIM)), mode="reduced")
    matrix *= np.where(np.diag(triangle) < 0, -1, 1)
    matrix *= np.sqrt(SOURCE_DIM / TARGET_DIM)
    return matrix.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_dir", type=Path)
    args = parser.parse_args()
    directory = args.asset_dir
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "visual_extractor_config.json"
    if config_path.exists():
        parser.error(f"Will not replace the frozen asset config: {config_path}")

    for filename, (url, digest) in ASSETS.items():
        verified_download(directory / filename, url, digest)
    destination = directory / "ferplus-preclassifier.onnx"
    embedding = export_embedding(directory / "emotion-ferplus-8.onnx", destination)
    np.save(directory / "ferplus-342-projection.npy", projection(), allow_pickle=False)

    files = {
        name: {"sha256": sha256(directory / name), "url": url}
        for name, (url, _) in ASSETS.items()
    }
    for name in (destination.name, "ferplus-342-projection.npy"):
        files[name] = {"sha256": sha256(directory / name), "url": None}
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    config = {
        "feature_space": "lyx-ferplus-onnx-prelogit-jl342-v2",
        "assets": files,
        "ffmpeg": {"source": "imageio-ffmpeg platform wheel", "sha256": sha256(ffmpeg)},
        "weights_frozen": True,
        "embedding": embedding,
        "projection": {"source_dim": SOURCE_DIM, "output_dim": TARGET_DIM, "seed": PROJECTION_SEED,
                       "method": "Gaussian QR with positive diagonal, norm-preserving scale", "fit": "none"},
        "video": {"width": 512, "height": 288, "fps": 8, "minimum_face_pixels": 15,
                  "face_score": 0.60, "nms_threshold": 0.3, "tracking_min_iou": 0.25,
                  "tracking_min_appearance": 0.38, "tracking_max_frame_gap": 2,
                  "iemocap_panel_crop": [0.18, 0.82],
                  "fer_crop_size": 64, "fer_input_scale": "raw grayscale 0-255", "face_mean_pool": True,
                  "eye_left_target": [21, 23], "eye_right_target": [43, 23], "mouth_target": [32, 45]},
        "speaker": {"sample_rate": 16000, "minimum_coverage": 0.30, "multi_track_min_pairs": 6,
                    "min_av_correlation": 0.22, "minimum_activity": 1.4, "min_track_margin": 0.12,
                    "relative_alignment": "MELD clip audio, fixed 8 Hz grid",
                    "iemocap_panel": {"marked_side": "left", "seam_max_intensity": 40,
                                      "seam_min_contrast": 12, "seam_min_frame_share": 0.75,
                                      "panel_margin_fraction": 0.08, "min_foreground_area_ratio": 1.8}},
        "environment": {"python": sys.version.split()[0], **{
            name: importlib.metadata.version(name) for name in (
                "numpy", "opencv-python-headless", "onnx", "onnxruntime", "imageio-ffmpeg"
            )}},
    }
    with config_path.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
