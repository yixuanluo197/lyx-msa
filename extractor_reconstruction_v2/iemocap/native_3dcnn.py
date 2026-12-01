"""Paper-derived RGB 3D-CNN and a bounded IEMOCAP Train/Validation smoke."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CANONICAL_SHA256 = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
MODES = ("train", "validation")
MAX_SMOKE_ROWS_PER_ROLE = 16
RUNTIME_ROOT = Path(__file__).resolve().parents[2] / "features_reconstructed_v2" / "iemocap"


@lru_cache(maxsize=None)
def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class UtteranceCNN(nn.Module):
    """Expose the learned preclassifier activation as the visual representation."""

    def __init__(self, frames, crop_size, embedding_width, classes):
        super().__init__()
        pooled = math.prod((size - 4) // 3 for size in (frames, crop_size, crop_size))
        self.spatio_temporal = nn.Conv3d(3, 128, kernel_size=5)
        self.max_pool = nn.MaxPool3d(kernel_size=3, stride=3)
        self.dense = nn.Linear(128 * pooled, embedding_width)
        self.classifier = nn.Linear(embedding_width, classes)

    def encode(self, clips):
        pooled = self.max_pool(self.spatio_temporal(clips)).relu()
        return self.dense(pooled.flatten(1)).relu()

    def forward(self, clips):
        return self.classifier(self.encode(clips))


def decode(ffmpeg, path, start, end, video):
    width, height, fps = (video[k] for k in ("decode_width", "decode_height", "fps"))
    filters = (
        f"fps={fps}:start_time=0:round=near,"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bilinear,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )
    args = [str(ffmpeg), "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
            "-ss", f"{start:.6f}", "-i", str(path), "-t", f"{end-start:.6f}", "-map", "0:v:0",
            "-an", "-vf", filters, "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(args, check=True, capture_output=True, timeout=120)
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)


def speaker_panel(frames, row, panel):
    """Use the official dialogue/turn roles after verifying split-screen geometry."""
    marker = re.fullmatch(r"Ses0[1-5]([FM])_.+", row["dialogue_id"])
    turn = re.fullmatch(re.escape(row["dialogue_id"]) + r"_([FM])\d+", row["utterance_id"])
    if marker is None or turn is None or row["speaker"] != turn[1]:
        return None, "SPEAKER_METADATA_MISMATCH", {}
    side = "left" if marker[1] == turn[1] else "right"
    _, height, width, _ = frames.shape
    middle = width // 2
    band = frames[:, height // 3:2 * height // 3]
    center = np.median(band[:, :, middle-1:middle+2], axis=(1, 2, 3))
    left = np.median(band[:, :, middle-20:middle-12], axis=(1, 2, 3))
    right = np.median(band[:, :, middle+12:middle+20], axis=(1, 2, 3))
    seam_share = float(np.mean(
        (center <= panel["seam_max_intensity"])
        & (np.minimum(left, right) - center >= panel["seam_min_contrast"])
    ))
    record = {"marker_role": marker[1], "speaker_role": turn[1], "expected_panel": side,
              "seam_frame_share": seam_share}
    if seam_share < panel["seam_min_frame_share"]:
        return None, "PANEL_GEOMETRY_UNVERIFIED", record
    margin = round(width * panel["seam_crop_margin_fraction"])
    left_x, right_x = (0, middle-margin) if side == "left" else (middle+margin, width)
    top, bottom = (round(height * fraction) for fraction in panel["vertical_crop_fraction"])
    record["crop_xyxy"] = [left_x, top, right_x, bottom]
    return frames[:, top:bottom, left_x:right_x], "", record


def clip_indices(frame_count, clip_frames, stride):
    """Cover an utterance without crossing its time bounds or inventing new frames."""
    last = max(0, frame_count - clip_frames)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return [[min(start + delta, frame_count - 1) for delta in range(clip_frames)] for start in starts]


def resize_panel(panel, size):
    # Work in time-major RGB and preserve the speaker-panel aspect ratio.
    rgb = torch.from_numpy(panel.transpose(0, 3, 1, 2).copy()).float() / 255.0
    height, width = rgb.shape[-2:]
    scale = size / max(height, width)
    new_h, new_w = round(height * scale), round(width * scale)
    rgb = F.interpolate(rgb, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    rgb = F.pad(rgb, (left, size-new_w-left, top, size-new_h-top))
    return rgb.permute(1, 0, 2, 3)


def visual_row(model, ffmpeg, row, config):
    path = row["video_path"]
    start, end = row["media_start_seconds"], row["media_end_seconds"]
    record = {key: row[key] for key in ("dialogue_id", "utterance_id", "utterance_index", "split")}
    if path is None or not Path(path).is_file():
        return None, "MISSING_VIDEO", record
    if not (start is not None and end is not None and 0 <= start < end):
        return None, "INVALID_TIME_BOUNDS", record
    actual = file_sha256(path)
    if actual != row["video_sha256"]:
        raise ValueError(f"Source video changed for {row['dialogue_id']}")
    record.update(video_sha256=actual, source_segment_seconds=[start, end])
    try:
        frames = decode(ffmpeg, path, start, end, config["video"])
    except (subprocess.SubprocessError, ValueError) as error:
        record["decode_failure"] = type(error).__name__
        return None, "VIDEO_DECODE_FAILURE", record
    record["decoded_frames"] = len(frames)
    if not len(frames):
        return None, "NO_SAMPLEABLE_FRAMES", record

    panel, reason, panel_record = speaker_panel(frames, row, config["panel"])
    record.update(panel_record)
    if panel is None:
        return None, reason, record

    video = config["video"]
    spans = clip_indices(len(panel), video["clip_frames"], video["clip_stride_frames"])
    record["relative_sample_indices"] = spans
    rgb = resize_panel(panel, video["crop_size"])
    with torch.inference_mode():
        # Fixed batch of one prevents unrelated clips from changing numerical reduction.
        encodings = [model.encode(rgb[:, span].unsqueeze(0)).numpy()[0] for span in spans]
    feature = np.mean(np.stack(encodings), axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(feature).all() or not np.any(feature):
        return None, "INVALID_3DCNN_ACTIVATION", record
    return feature, "", record


def smoke_rows(manifest, canonical, limit):
    if file_sha256(canonical) != CANONICAL_SHA256:
        raise ValueError("Unexpected canonical manifest SHA-256")
    splits = json.loads(canonical.read_bytes())["datasets"]["IEMOCAP"]["splits"]
    expected = {mode: set(splits[mode]["dialogue_ids"]) for mode in MODES}
    samples = {mode: [] for mode in MODES}
    dedup = set()
    with manifest.open(encoding="utf-8") as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["split"] not in MODES:
                raise ValueError("Visual smoke requires an exclusively Train/Validation input manifest")
            if row["dataset"] != "IEMOCAP":
                continue
            mode = row["split"]
            if row["dialogue_id"] not in expected[mode]:
                raise ValueError(f"IEMOCAP dialogue is outside its canonical {mode} role")
            key = (row["dialogue_id"], row["utterance_id"])
            if key in dedup:
                raise ValueError(f"Duplicate IEMOCAP utterance {key}")
            dedup.add(key)
            if len(samples[mode]) < limit:
                samples[mode].append(row)
    if any(len(rows) != limit for rows in samples.values()):
        raise ValueError("Insufficient Canonical Train/Validation rows for this smoke")
    return samples


def write_split(directory, mode, model, rows, ffmpeg, config):
    values, records = [], []
    for row in rows:
        value, reason, record = visual_row(model, ffmpeg, row, config)
        values.append(value if value is not None else np.zeros(config["embedding_width"], dtype=np.float32))
        records.append({**record, "valid": value is not None, "missing_reason": reason})
    result = directory / f"{mode}.npz"
    np.savez(
        result, features=np.stack(values),
        dialogue_id=np.asarray([row["dialogue_id"] for row in records]),
        utterance_id=np.asarray([row["utterance_id"] for row in records]),
        utterance_index=np.asarray([row["utterance_index"] for row in records], dtype=np.int64),
        valid=np.asarray([row["valid"] for row in records], dtype=bool),
        missing_reason=np.asarray([row["missing_reason"] for row in records]),
    )
    sidecar = directory / f"{mode}.jsonl"
    sidecar.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    return {
        "shape": [len(rows), config["embedding_width"]], "dtype": "float32",
        "valid_rows": sum(row["valid"] for row in records),
        "missing_reasons": dict(Counter(row["missing_reason"] for row in records if not row["valid"])),
        "expected_panel_rows": dict(Counter(row.get("expected_panel", "unresolved") for row in records)),
        "sha256": file_sha256(result), "row_evidence_sha256": file_sha256(sidecar),
    }


def run_smoke(args):
    args.output = args.output.resolve()
    if args.output == RUNTIME_ROOT or not args.output.is_relative_to(RUNTIME_ROOT):
        raise ValueError("IEMOCAP 3D-CNN smoke output must be a child of features_reconstructed_v2/iemocap")
    config = json.loads(args.config.read_bytes())
    if config["purpose"] != "random_initialization_smoke_only":
        raise ValueError("Only engineering-smoke initialization is supported here")
    if file_sha256(args.ffmpeg) != config["ffmpeg_sha256"]:
        raise ValueError("FFmpeg does not match the V2 configuration")
    samples = smoke_rows(args.manifest, args.canonical, args.rows_per_role)
    video = config["video"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["initialization_seed"])
    model = UtteranceCNN(video["clip_frames"], video["crop_size"], config["embedding_width"], config["classes"])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        directory = Path(temporary) / "artifacts"
        directory.mkdir()
        weights = directory / "SMOKE_ONLY_INITIALIZATION.npz"
        np.savez(weights, **{name: value.detach().numpy() for name, value in model.state_dict().items()})
        with np.load(weights, allow_pickle=False) as checkpoint:
            model.load_state_dict({name: torch.from_numpy(checkpoint[name]) for name in checkpoint.files}, strict=True)
        summary = {
            "purpose": config["purpose"], "eligible_for_formal_generation": False,
            "pytorch": str(torch.__version__), "numpy": str(np.__version__),
            "parameters": sum(p.numel() for p in model.parameters()),
            "canonical_sha256": file_sha256(args.canonical), "selected_manifest_sha256": file_sha256(args.manifest),
            "ffmpeg_sha256": file_sha256(args.ffmpeg), "config_sha256": file_sha256(args.config),
            "implementation_sha256": file_sha256(__file__), "smoke_initialization_sha256": file_sha256(weights),
            "splits": {mode: write_split(directory, mode, model, rows, args.ffmpeg, config)
                       for mode, rows in samples.items()},
        }
        (directory / "SMOKE_RECEIPT.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
        directory.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "manifest", "canonical", "ffmpeg", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--rows-per-role", type=int, choices=range(1, MAX_SMOKE_ROWS_PER_ROLE+1), default=8)
    run_smoke(parser.parse_args())
