"""Publish frozen DenseFace video features with preserved Canonical validity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[3]
DENSEFACE = REPO / "extractor_reconstruction_v2/meld"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DENSEFACE))
from denseface import DenseFace, load_npz_state  # noqa: E402
from extract_smoke import embed  # noqa: E402
from extractor_reconstruction_v2.full_generation.store import (  # noqa: E402
    open_job, read_json, sha256, write_shard,
)

FREEZE = REPO / "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
FREEZE_SHA = "6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e"
EMBED_SHA = "7584d65d9eb4cfb9fe684923b9295466ab59ca9b5525995c529d20b67ba53800"
INPUT_FIELDS = ("dataset", "split", "dialogue_id", "utterance_id", "utterance_index", "speaker",
                "video_path", "video_sha256", "media_start_seconds", "media_end_seconds")
ROLES = ("train", "validation", "test")
FRAME_BATCH = 16
WIDTH = 342


def checked_assets():
    if sha256(FREEZE) != FREEZE_SHA or sha256(DENSEFACE / "extract_smoke.py") != EMBED_SHA:
        raise ValueError("Frozen MELD encoding provenance differs")
    archive = read_json(FREEZE)["assets"]
    paths, digests = {}, {}
    names = ("meld_visual_weights", "meld_visual_config", "meld_visual_encoder_source",
             "meld_matcher_frozen_config", "meld_matcher_templates", "meld_matcher_sface",
             "meld_matcher_yunet", "meld_matcher_source", "meld_matcher_protocol", "meld_matcher_inference")
    for name in names:
        item = archive[name]
        paths[name], digests[name] = REPO / item["path"], item["sha256"]
        if sha256(paths[name]) != digests[name]:
            raise ValueError(f"Frozen {name} bytes differ")
    return paths, digests


def projected_digest(rows):
    projection = [{name: row[name] for name in INPUT_FIELDS} for row in rows]
    return hashlib.sha256(json.dumps(projection, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_crops(runtime, role, rows, hashes):
    directory = runtime / "meld_visual" / role
    record = read_json(directory / "raw.json")
    if (record["stage"] != "raw_matcher" or record["split"] != role
            or record["rows_sha256"] != projected_digest(rows) or record["shard_input_count"] != len(rows)
            or record["assets"] != hashes or not record["repeat_raw"]["bitwise_equal"]
            or record["opencv"] != "4.12.0" or record["numpy"] != "2.2.6"
            or record["imageio_ffmpeg"] != "0.6.0" or (role == "test" and record["bootstrapped_train_validation"])):
        raise ValueError("Crop receipt differs from signed input and frozen matcher")
    frames, counts, reasons = [], [], []
    last = 0
    for part in record["members"]:
        start, stop, filename = (part[k] for k in ("start", "stop", "file"))
        if start != last or not start < stop <= len(rows) or Path(filename).name != filename:
            raise ValueError("Missing, reordered or malformed crop part")
        last = stop
        path = directory / filename
        proof = read_json(path.with_suffix(".json"))
        if (part["sha256"] != sha256(path) or part["sha256"] != proof["npz_sha256"]
                or proof["rows_sha256"] != projected_digest(rows[start:stop])
                or proof["producer_receipt"]["assets"] != hashes):
            raise ValueError(f"Crop part provenance differs in {filename}")
        with np.load(path, allow_pickle=False) as item:
            gray, offsets, why = (item[key] for key in ("gray", "offsets", "reasons"))
        if (gray.shape != (part["frame_count"], 64, 64) or gray.dtype != np.uint8
                or offsets.shape != (stop-start+1,) or offsets.dtype != np.int64 or offsets[0] != 0
                or offsets[-1] != len(gray) or np.any(np.diff(offsets) < 0)
                or why.shape != (stop-start,) or why.dtype.kind != "U"
                or not np.array_equal(np.diff(offsets) > 0, why == "")):
            raise ValueError("Malformed crop offsets/frame mask in part")
        frames.append(gray)
        counts.extend(np.diff(offsets))
        reasons.extend(why)
    if last != len(rows) or record["valid_count"] != sum(int(n > 0) for n in counts):
        raise ValueError("Incomplete crop order or masks")
    return np.concatenate(frames), np.r_[0, np.cumsum(counts, dtype=np.int64)], np.asarray(reasons), record


def init_worker(weights, digest, gray):
    global MODEL, GRAY_CONFIG
    torch.set_num_threads(2)
    MODEL = load_npz_state(DenseFace(), weights, digest)
    GRAY_CONFIG = gray


def part_embedding(job):
    start, stop = job
    offsets = OFFSETS[start:stop + 1]
    # Preserve the exact 16-image frame-forward boundaries of the frozen full-array pooling.
    begin_batch = int(offsets[0]) // FRAME_BATCH * FRAME_BATCH
    end_batch = (int(offsets[-1]) + FRAME_BATCH - 1) // FRAME_BATCH * FRAME_BATCH
    chunk = FRAMES[begin_batch:end_batch]
    return embed(MODEL, chunk, offsets - begin_batch, GRAY_CONFIG)


def produce(runtime, role, workers):
    global FRAMES, OFFSETS
    if (torch.__version__, np.__version__) != ("1.13.1+cu117", "1.26.4"):
        raise ValueError("Use the frozen DenseFace embedding environment")
    start_time = time.monotonic()
    rows = open_job(runtime, "MELD", "visual", role)
    paths, hashes = checked_assets()
    FRAMES, OFFSETS, reasons, raw = read_crops(runtime, role, rows, hashes)
    config = read_json(paths["meld_visual_config"])
    valid = np.diff(OFFSETS) > 0
    indices = raw["repeat_raw"]["indices"]
    if not indices or len(indices) != len(set(indices)) or not all(0 <= i < len(rows) for i in indices):
        raise ValueError("Unexpected raw repeat roster")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork"), initializer=init_worker,
        initargs=(paths["meld_visual_weights"], hashes["meld_visual_weights"], config["gray_normalization"]),
    ) as pool:
        jobs = [(i, min(i + 96, len(rows))) for i in range(0, len(rows), 96)]
        parts = []
        for n, part in enumerate(pool.map(part_embedding, jobs, chunksize=1)):
            parts.append(part)
            if n % 10 == 0:
                print(f"{role}: completed {n+1}/{len(jobs)} DenseFace groups at {time.monotonic()-start_time:.1f}s",
                      flush=True)
        features = np.concatenate(parts)
        repeated = np.concatenate(list(pool.map(part_embedding, [(i, i+1) for i in indices], chunksize=1)))
    if features.shape != (len(rows), WIDTH) or not np.array_equal(features[indices], repeated):
        raise ValueError("Frozen DenseFace features fail dimensionality or exact sampled forward replay")
    report = write_shard(runtime, "MELD", "visual", role, features, valid, reasons, repeat={
        "indices": indices, "bitwise_equal": True, "max_absolute_error": 0.0,
        "mode": "independent frozen raw clip decoding, speaker tracking and grayscale crop replay; "
                "second CPU DenseFace forward with unchanged frame-batch boundaries",
    }, execution={
        "implementation": "frozen actor-aware matcher and DenseFace-BC100 k12",
        "device": "CPU", "numpy": np.__version__, "torch": str(torch.__version__),
        "raw_matcher_receipt_sha256": sha256(runtime/"meld_visual"/role/"raw.json"),
        "raw_elapsed_seconds": raw["elapsed_seconds"], "embedding_elapsed_seconds": time.monotonic()-start_time,
        "frozen_assets": hashes, "frozen_embedding_helper_sha256": EMBED_SHA,
        "encoder_adapter_sha256": sha256(__file__), "input_frames": len(FRAMES), "frame_batch_size": FRAME_BATCH,
    })
    print(json.dumps({key: report[key] for key in ("shape", "valid", "missing_reasons", "feature_sha256")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--split", choices=ROLES, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError("Invalid CPU encoder worker count")
    produce(args.runtime, args.split, args.workers)


if __name__ == "__main__":
    main()
