"""Run the frozen V2 MELD speaker matcher on Canonical raw clips."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from extractor_reconstruction_v2.formal.speaker.inference import (  # noqa: E402
    FrozenInferenceMatcher, INPUT_FIELDS, verified_rows,
)
from extractor_reconstruction_v2.formal.speaker.matcher import (  # noqa: E402
    MeldSpeakerMatcher, load_json, require_digest, sha256_file,
)

FREEZE = REPO / "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
FREEZE_SHA256 = "6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e"
SOURCE = REPO / "features_reconstructed/train_validation_input_manifest.jsonl"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
ORIGINAL_MEDIA = Path("/data2/yb/OpenDataLab___MELD/raw/MELD/MELD.Raw")
ASSET_NAMES = (
    "meld_matcher_frozen_config", "meld_matcher_templates", "meld_matcher_sface",
    "meld_matcher_yunet", "meld_matcher_source", "meld_matcher_protocol", "meld_matcher_inference",
    "meld_visual_weights", "meld_visual_config", "meld_visual_encoder_source",
)
ROLES = ("train", "validation", "test")


def assets():
    require_digest(FREEZE, FREEZE_SHA256)
    value = load_json(FREEZE)
    require_digest(CANONICAL, value["canonical_manifest_sha256"])
    require_digest(SOURCE, value["assets"]["train_validation_input_index"]["sha256"])
    paths = {}
    hashes = {}
    for name in ASSET_NAMES:
        item = value["assets"][name]
        paths[name] = REPO / item["path"]
        hashes[name] = item["sha256"]
        require_digest(paths[name], hashes[name])
    return paths, hashes


def projected_rows(runtime, role, bootstrap):
    if bootstrap:
        if role == "test":
            raise ValueError("Test requires the signed, label-free formal job")
        split = load_json(CANONICAL)["datasets"]["MELD"]["splits"][role]
        return verified_rows(SOURCE, split, role)
    from extractor_reconstruction_v2.full_generation.store import open_job
    return [{name: row[name] for name in INPUT_FIELDS} for row in open_job(runtime, "MELD", "visual", role)]


def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bind_media(rows, media):
    projected = []
    for row in rows:
        record = dict(row)
        if record["video_path"] and record["video_sha256"]:
            relative = Path(record["video_path"]).relative_to(ORIGINAL_MEDIA)
            if ".." in relative.parts:
                raise ValueError("Non-canonical MELD video name")
            target = media / relative
            if not target.is_file():
                raise FileNotFoundError(f"Signed MELD clip was not staged: {target}")
            record["video_path"] = str(target)
        elif record["video_path"] or record["video_sha256"]:
            raise ValueError("MELD video path and source digest must co-occur")
        projected.append(record)
    return projected


def start_worker(paths, rows, role):
    global MATCHER
    matcher = MeldSpeakerMatcher(
        paths["meld_matcher_templates"], paths["meld_matcher_sface"],
        detector_path=paths["meld_matcher_yunet"], config_path=paths["meld_matcher_frozen_config"],
    )
    MATCHER = FrozenInferenceMatcher(matcher, rows, role)


def process(row):
    selected, receipt = MATCHER.selected_faces(row)
    if selected:
        frames = np.stack(selected)
    else:
        frames = np.empty((0, 64, 64), dtype=np.uint8)
    if (frames.dtype != np.uint8 or frames.shape != (len(selected), 64, 64)
            or bool(frames.size) == bool(receipt["missing_reason"])):
        raise ValueError("Frozen MELD face result has invalid crop array or missing reason")
    return frames, receipt["missing_reason"], int(receipt["sampled_frames"])


def write_json(path, value):
    stage = path.with_name(path.name + ".part")
    with stage.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    stage.rename(path)


def chunk_file(output, start):
    return output / f"{start:06d}.npz", output / f"{start:06d}.json"


def read_chunk(path, metadata, rows, parent_receipt):
    record = load_json(metadata)
    if (record["rows_sha256"] != rows_digest(rows)
            or record["producer_receipt"] != parent_receipt
            or record["npz_sha256"] != sha256_file(path)):
        raise ValueError(f"Cannot reuse stale MELD crop archive {path}")
    with np.load(path, allow_pickle=False) as package:
        frames, offsets, reasons, sampled = (package[k].copy() for k in ("gray", "offsets", "reasons", "sampled"))
    if (offsets.shape != (len(rows) + 1,) or offsets.dtype != np.int64
            or offsets[0] != 0 or offsets[-1] != len(frames)
            or np.any(np.diff(offsets) < 0) or frames.dtype != np.uint8 or frames.shape[1:] != (64, 64)
            or reasons.shape != (len(rows),) or reasons.dtype.kind != "U"
            or sampled.dtype != np.int64 or sampled.shape != (len(rows),) or np.any(sampled < np.diff(offsets))
            or not np.array_equal(np.diff(offsets) > 0, reasons == "")):
        raise ValueError(f"Malformed MELD crop archive {path}")
    return frames, offsets, reasons, sampled


def produce(args):
    import cv2
    import imageio_ffmpeg

    timing = time.monotonic()
    if (cv2.__version__, np.__version__, imageio_ffmpeg.__version__) != ("4.12.0", "2.2.6", "0.6.0"):
        raise ValueError("Use the frozen raw speaker-matching runtime")
    paths, hashes = assets()
    rows = projected_rows(args.runtime, args.split, args.bootstrap)
    start_row = args.start if args.start is not None else 0
    stop_row = args.stop if args.stop is not None else len(rows)
    if (not 0 <= start_row < stop_row <= len(rows) or start_row % args.chunk_size
            or (stop_row != len(rows) and stop_row % args.chunk_size)):
        raise ValueError("Worker partitions must use aligned Canonical crop chunk boundaries")
    complete = start_row == 0 and stop_row == len(rows)
    subset = rows[start_row:stop_row]
    video_rows = bind_media(subset, args.media_root)
    output = args.runtime / "meld_visual" / args.split
    output.mkdir(parents=True, exist_ok=True)
    base_receipt = {
        "stage": "raw_matcher", "split": args.split, "assets": hashes,
        "opencv": cv2.__version__, "numpy": np.__version__, "imageio_ffmpeg": imageio_ffmpeg.__version__,
    }
    all_reasons = []
    members = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("fork"), initializer=start_worker,
        initargs=(paths, video_rows, args.split),
    ) as pool:
        for start in range(start_row, stop_row, args.chunk_size):
            stop = min(start + args.chunk_size, stop_row)
            package, metadata = chunk_file(output, start)
            if package.exists() or metadata.exists():
                frames, offsets, reasons, sampled = read_chunk(package, metadata, rows[start:stop], base_receipt)
            else:
                items = list(pool.map(process, video_rows[start-start_row:stop-start_row], chunksize=1))
                frames = np.concatenate([item[0] for item in items])
                offsets = np.r_[0, np.cumsum([len(item[0]) for item in items], dtype=np.int64)]
                reasons = np.asarray([item[1] for item in items], dtype=str)
                sampled = np.asarray([item[2] for item in items], dtype=np.int64)
                stage = package.with_suffix(".part")
                with stage.open("wb") as stream:
                    np.savez(stream, gray=frames, offsets=offsets, reasons=reasons, sampled=sampled)
                stage.rename(package)
                write_json(metadata, {"rows_sha256": rows_digest(rows[start:stop]),
                                      "producer_receipt": base_receipt, "npz_sha256": sha256_file(package)})
            all_reasons.extend(reasons.tolist())
            members.append({"start": start, "stop": stop, "file": package.name,
                            "sha256": sha256_file(package), "frame_count": len(frames),
                            "decoded_frame_count": int(sampled.sum())})
            print(f"{args.split} {stop}/{len(rows)} {len(frames)} crops in chunk; {time.monotonic()-timing:.1f}s",
                  flush=True)
        if not complete:
            return
        flags = np.asarray(all_reasons) == ""
        selected = []
        for accepted in (True, False):
            candidates = np.flatnonzero(flags == accepted)
            selected.extend(candidates[np.linspace(0, len(candidates)-1, min(6, len(candidates)), dtype=int)].tolist())
        selected.sort()
        rerun = dict(zip(selected, pool.map(process, [video_rows[i] for i in selected], chunksize=1)))
    for item in members:
        start, stop = item["start"], item["stop"]
        hits = [i for i in selected if start <= i < stop]
        if not hits:
            continue
        package, metadata = chunk_file(output, start)
        frames, offsets, reasons, sampled = read_chunk(package, metadata, rows[start:stop], base_receipt)
        for i in hits:
            crops, reason, decoded = rerun[i]
            relative_i = i - start
            if (reason != reasons[relative_i] or decoded != sampled[relative_i]
                    or not np.array_equal(crops, frames[offsets[relative_i]:offsets[relative_i + 1]])):
                raise ValueError(f"Raw video/face repetition mismatch at index {i}")
    report = {
        **base_receipt, "rows_sha256": rows_digest(rows), "shard_input_count": len(rows), "members": members,
        "valid_count": int(flags.sum()), "invalid_reasons": dict(Counter(x for x in all_reasons if x)),
        "repeat_raw": {"indices": selected, "bitwise_equal": True}, "elapsed_seconds": time.monotonic() - timing,
        "bootstrapped_train_validation": args.bootstrap,
    }
    write_json(output / "raw.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--split", choices=ROLES, required=True)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--chunk-size", type=int, default=768)
    parser.add_argument("--start", type=int, help="First row of a disjoint aligned crop partition")
    parser.add_argument("--stop", type=int, help="Exclusive end of a disjoint aligned crop partition")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 40 or args.chunk_size < 1:
        raise ValueError("Invalid process-worker or row chunk count")
    produce(args)


if __name__ == "__main__":
    main()
