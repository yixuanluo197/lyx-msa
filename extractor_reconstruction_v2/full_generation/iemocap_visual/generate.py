"""Generate one Canonical split with the released IEMOCAP C100 encoder."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from extractor_reconstruction_v2.full_generation.store import open_job, write_shard
from extractor_reconstruction_v2.iemocap.native_3dcnn import clip_indices, decode, file_sha256
from extractor_reconstruction_v2.iemocap_face_crop.replay_face import encode, model_from_weights


ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "extractor_reconstruction_v2"
CONFIG = V2 / "iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json"
REFERENCE = V2 / "formal/iemocap/reference_48px.json"
NATIVE = V2 / "iemocap/native_3dcnn.py"
REPLAY = V2 / "iemocap_face_crop/replay_face.py"
REPLAY_RECEIPT = V2 / "iemocap_face_crop/REPLAY_FACE_RECEIPT.json"
CONFIG_SHA = "90b18fbc36ce43af8247e0a19b3026cc35a814f9161983dd29b03aaa551f8b71"
REPLAY_RECEIPT_SHA = "0152d43d367cb825430d917f3c3202de17fcfecf48975f36dff441a586daa31c"
FORBIDDEN_LABEL_FIELDS = frozenset(("label", "label_source", "label_source_sha256", "source_emotion", "emotion"))
WIDTH, SIZE, CLIP, STRIDE = 100, 48, 16, 8
_WORKER = {}


def read_json(path):
    return json.loads(path.read_bytes())


def require_digest(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 differs for {path}: {actual}")
    return actual


def load_assets(args, pipeline, cv2):
    require_digest(CONFIG, CONFIG_SHA)
    require_digest(REPLAY_RECEIPT, REPLAY_RECEIPT_SHA)
    config = read_json(CONFIG)
    extractor = config["selected_extractor"]
    prep = extractor["preprocessing"]
    replay = read_json(REPLAY_RECEIPT)
    if (config["decision"] != "READY_FOR_FORMAL_VISUAL_GENERATION"
            or not config["approved_to_generate_full_features"] or extractor["view"] != "C"
            or extractor["readout"]["width"] != WIDTH
            or extractor["resize_px"] != [SIZE, SIZE] or extractor["fps"] != 8
            or (extractor["window_frames"], extractor["window_stride"]) != (CLIP, STRIDE)
            or prep["settings"] != pipeline.SETTINGS or cv2.__version__ != prep["opencv"]
            or replay["torch"] != str(torch.__version__) or replay["numpy"] != np.__version__):
        raise ValueError("Runtime or extraction configuration differs from the released C100 receipt")
    checkpoint = extractor["checkpoint"]
    require_digest(args.weights, checkpoint["weights_sha256"])
    require_digest(args.weights.with_name("training_receipt.json"), checkpoint["receipt_sha256"])
    require_digest(REFERENCE, prep["reference_sha256"])
    require_digest(NATIVE, extractor["native_model_sha256"])
    require_digest(Path(pipeline.__file__), prep["face_pipeline_sha256"])
    require_digest(REPLAY, replay["replay_code_sha256"])
    require_digest(args.ffmpeg, prep["ffmpeg_sha256"])
    require_digest(args.detector, prep["detector_sha256"])
    return config, read_json(REFERENCE)


def initialize(args, reference):
    from extractor_reconstruction_v2.iemocap_face_crop import face_pipeline

    torch.set_num_threads(1)
    model = model_from_weights(args.weights, {"frames": CLIP, "resolution": SIZE, "width": WIDTH})
    _WORKER.update(model=model, detector=face_pipeline.new_detector(args.detector), ffmpeg=args.ffmpeg,
                   reference=reference, cache=args.cache, pipeline=face_pipeline)


def confirmed_source(row):
    path, digest = row["video_path"], row["video_sha256"]
    if path is None:
        if digest is not None:
            raise ValueError(f"Missing indexed path for {row['utterance_id']}")
        return None
    source = Path(path)
    if not source.is_file() or not digest:
        raise ValueError(f"Indexed video or digest is unavailable: {row['utterance_id']}")
    require_digest(source, digest)
    return source


def usable_windows(mask, valid):
    if not len(mask):
        return [], []
    candidates = clip_indices(len(mask), CLIP, STRIDE)
    selected = [index for index, span in enumerate(candidates) if mask[span].all()] if valid else []
    return candidates, selected


def embedding(frames, windows, selected, reason):
    if bool(selected) == bool(reason):
        raise ValueError("C100 window availability differs from its missing reason")
    value = encode(_WORKER["model"], frames, windows, selected, WIDTH)
    if not np.isfinite(value).all() or (not selected and np.any(value)):
        raise ValueError("Malformed C100 embedding or missing placeholder")
    if selected and not np.any(value):
        return value, False, "INVALID_3DCNN_ACTIVATION"
    return value, bool(selected), reason


def raw_row(row):
    source = confirmed_source(row)
    if source is None:
        return np.zeros(WIDTH, dtype=np.float32), False, "MISSING_VIDEO"
    start, end = row["media_start_seconds"], row["media_end_seconds"]
    if start is None or end is None or not 0 <= start < end:
        return np.zeros(WIDTH, dtype=np.float32), False, "INVALID_TIME_BOUNDS"
    reference = _WORKER["reference"]
    try:
        raw = decode(_WORKER["ffmpeg"], source, start, end, reference["video"])
    except (subprocess.SubprocessError, ValueError):
        return np.zeros(WIDTH, dtype=np.float32), False, "VIDEO_DECODE_FAILURE"
    pipeline = _WORKER["pipeline"]
    track = pipeline.track_clip(raw, row, reference, _WORKER["detector"])
    mask = np.asarray([item["frame_state"] != "invalid" for item in track["frames"]], dtype=bool)
    if len(mask) != len(raw):
        raise ValueError(f"Frozen tracker changed the frame grid for {row['utterance_id']}")
    reason = track["missing_reason"]
    windows, selected = usable_windows(mask, not reason)
    if len(selected) != track["window_count"]:
        raise ValueError(f"Frozen tracker and window mask disagree for {row['utterance_id']}")
    frames = np.zeros((len(raw), 3, SIZE, SIZE), dtype=np.float32)
    for index in np.flatnonzero(mask) if selected else ():
        frames[index] = pipeline.crop_frame(raw[index], track["frames"][index], "C").transpose(2, 0, 1) / np.float32(255)
    return embedding(frames, windows, selected, reason)


def checked_cache_member(entry, rows):
    path = _WORKER["cache"] / entry["path"]
    require_digest(path, entry["sha256"])
    if any(row["video_sha256"] != entry["source_video_sha256"] for row in rows):
        raise ValueError(f"Crop cache source video differs for {entry['dialogue_id']}")
    for row in rows:
        confirmed_source(row)
    with np.load(path, allow_pickle=False) as saved:
        keys = ("frames", "offsets", "utterance_ids", "valid", "missing_reason", "frame_valid", "valid_windows")
        frames, offsets, ids, valid, reasons, mask, counts = (saved[key] for key in keys)
    if (ids.tolist() != [row["utterance_id"] for row in rows] or len(rows) != entry["rows"]
            or frames.shape != (entry["frames"], 3, SIZE, SIZE) or frames.dtype != np.float32
            or not np.isfinite(frames).all() or offsets.shape != (len(rows) + 1,)
            or offsets[0] != 0 or offsets[-1] != len(frames) or np.any(np.diff(offsets) < 0)
            or mask.shape != (len(frames),) or mask.dtype != np.bool_
            or valid.dtype != np.bool_ or valid.shape != (len(rows),)
            or reasons.dtype.kind != "U" or reasons.shape != (len(rows),)
            or counts.shape != (len(rows),) or np.any(valid == (reasons != ""))):
        raise ValueError(f"Signed crop cache has inconsistent structure for {entry['dialogue_id']}")
    for index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        windows, selected = usable_windows(mask[start:stop], bool(valid[index]))
        if len(selected) != counts[index]:
            raise ValueError(f"Signed crop cache window count differs for {ids[index]}")
        yield embedding(frames[start:stop], windows, selected, str(reasons[index]))


def dialogue_job(item):
    entry, rows = item
    if entry is None:
        return [raw_row(row) for row in rows]
    return list(checked_cache_member(entry, rows))


def replay_indices(valid):
    accepted = np.flatnonzero(valid)
    rejected = np.flatnonzero(~valid)
    # Spread across each category in canonical order without affecting any output.
    groups = [indices[np.linspace(0, len(indices) - 1, min(len(indices), limit), dtype=int)]
              for indices, limit in ((accepted, 8), (rejected, 4)) if len(indices)]
    return sorted(int(index) for group in groups for index in group)


def build_tasks(rows, args, config):
    tasks = [(dialogue, list(group)) for dialogue, group in groupby(rows, key=lambda row: row["dialogue_id"])]
    if args.role == "test":
        return [(None, group) for _, group in tasks]
    receipt = args.cache / "receipt.json"
    require_digest(receipt, config["cache_receipt_sha256"]["C"])
    cache_meta = read_json(receipt)
    if cache_meta["test_used"] or cache_meta["view"] != "C" or cache_meta["canonical_sha256"] != config["canonical_sha256"]:
        raise ValueError("Cached C100 inputs are not the signed Train/Validation data")
    entries = [entry for entry in cache_meta["dialogues"] if entry["role"] == args.role]
    if [dialogue for dialogue, _ in tasks] != [entry["dialogue_id"] for entry in entries]:
        raise ValueError("Frozen crop cache and inference dialogue order differ")
    return [(entry, group) for entry, (_, group) in zip(entries, tasks, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "weights", "cache", "ffmpeg", "detector", "opencv-site"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--role", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 28:
        parser.error("Expected 1–28 available CPU workers")
    sys.path.append(str(args.opencv_site))
    import cv2
    from extractor_reconstruction_v2.iemocap_face_crop import face_pipeline

    args.ffmpeg = args.ffmpeg.resolve()
    args.detector = args.detector.resolve()
    args.weights = args.weights.resolve()
    args.cache = args.cache.resolve()
    config, reference = load_assets(args, face_pipeline, cv2)
    rows = open_job(args.runtime, "IEMOCAP", "visual", args.role)
    if any(FORBIDDEN_LABEL_FIELDS.intersection(row) for row in rows):
        raise ValueError("Inference rows contain label values or a label source")
    tasks = build_tasks(rows, args, config)
    started = monotonic()
    values = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args, reference)) as pool:
        for index, batch in enumerate(pool.map(dialogue_job, tasks), 1):
            values.extend(batch)
            print(f"{args.role}: {index}/{len(tasks)} complete dialogues, {len(values)} utterances", flush=True)
        if len(values) != len(rows):
            raise ValueError("The dialogue workers did not cover all canonical utterances")
        features, valid, reasons = zip(*values, strict=True)
        features = np.stack(features)
        valid = np.asarray(valid, dtype=bool)
        reasons = np.asarray(reasons)
        indices = replay_indices(valid)
        replayed = list(pool.map(raw_row, [rows[index] for index in indices]))
    repeated, repeated_valid, repeated_reasons = zip(*replayed, strict=True)
    repeat_values = np.stack(repeated)
    if not np.array_equal(valid[indices], repeated_valid) or not np.array_equal(reasons[indices], repeated_reasons):
        raise ValueError("Repeated raw inference changed the validity mask or reasons")
    bitwise = bool(np.array_equal(features[indices].view(np.uint32), repeat_values.view(np.uint32)))
    error = float(np.max(np.abs(features[indices].astype(np.float64) - repeat_values.astype(np.float64))))
    if not bitwise:
        raise ValueError(f"Independent raw C100 replay differs, maximum error {error:g}")
    repeat = {"indices": indices, "bitwise_equal": bitwise, "max_absolute_error": error,
              "mode": "fresh raw FFmpeg/YuNet C100 replay with identical validity and reasons"}
    execution = {
        "input": "fresh raw video" if args.role == "test" else "rehash source video and signed view-C pixel cache",
        "weights_sha256": config["selected_extractor"]["checkpoint"]["weights_sha256"],
        "face_release_config_sha256": CONFIG_SHA,
        "crop_cache_receipt_sha256": None if args.role == "test" else config["cache_receipt_sha256"]["C"],
        "workers": args.workers, "torch": str(torch.__version__), "numpy": np.__version__, "opencv": cv2.__version__,
        "elapsed_seconds": round(monotonic() - started, 2),
        "invalid_reasons": dict(Counter(reason for reason in reasons.tolist() if reason)),
    }
    write_shard(args.runtime, "IEMOCAP", "visual", args.role, features, valid, reasons,
                repeat=repeat, execution=execution)
    print(json.dumps({"role": args.role, "rows": len(rows), "repeat": repeat, "execution": execution}), flush=True)


if __name__ == "__main__":
    main()
