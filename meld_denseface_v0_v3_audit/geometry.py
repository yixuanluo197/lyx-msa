"""Replay frozen V0 geometry only, authenticated against historical face pixels.

No DenseFace, active-speaker model, supervision or held-out data is loaded here.
Every sample-level output remains in the caller's private audit directory.
"""

import argparse
import ast
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

from extractor_reconstruction_v2.formal.speaker import matcher
from meld_visual_reconstruction_v3.assets import dialogue_group, file_sha, load_assets, require, row_key
from meld_visual_reconstruction_v3.frontend import frozen_video_utilities


SPLITS = ("train", "validation")
PRIVATE = Path("/data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/meld_denseface_v0_v3_audit")


def _bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def replay_utilities(source):
    """Execute only exact frozen definitions; do not execute historical globals."""
    module = frozen_video_utilities(source)
    wanted = {"audio_envelope", "detect_faces", "speech_motion"}
    body = [node for node in ast.parse(Path(source).read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in wanted]
    require({node.name for node in body} == wanted, "Missing frozen replay utility definition")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), module.__dict__)
    return module


def make_context(paths, repo):
    """Initialize the unchanged CPU matcher without its unused ONNX globals."""
    protocol = json.loads(Path(paths["matcher_protocol"]).read_bytes())
    config = json.loads(Path(paths["video_config"]).read_bytes())
    source = Path(repo) / "extractor_reconstruction/visual/extract_visual.py"
    require(file_sha(source) == protocol["pinned_video_utilities_sha256"], "Frozen utility source differs")
    require(file_sha(paths["video_config"]) == protocol["pinned_video_config_sha256"], "Frozen video configuration differs")
    require(file_sha(matcher.__file__) == file_sha(paths["meld_matcher_source"]), "Frozen matcher source differs")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    require(file_sha(ffmpeg) == config["ffmpeg"]["sha256"], "Frozen FFmpeg differs")
    require(file_sha(paths["yunet"]) == config["assets"]["face_detection_yunet_2023mar.onnx"]["sha256"],
            "Frozen face detector differs")
    require(file_sha(paths["sface"]) == protocol["model"]["sha256"], "Frozen identity encoder differs")
    freeze = json.loads(Path(paths["matcher_config"]).read_bytes())
    require(file_sha(paths["templates"]) == freeze["templates_sha256"]
            and file_sha(matcher.__file__) == freeze["matcher_sha256"]
            and file_sha(paths["matcher_protocol"]) == freeze["protocol_sha256"], "Frozen matching assets differ")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    context = matcher.VisualEvidence.__new__(matcher.VisualEvidence)
    context.protocol, context.video_config = protocol, config
    context.video, context.speaker = config["video"], config["speaker"]
    require((context.video["fps"], context.video["width"], context.video["height"]) == (8, 512, 288),
            "Unexpected historical V0 decoding geometry")
    context.utils, context.ffmpeg = replay_utilities(source), ffmpeg
    context.detector = cv2.FaceDetectorYN.create(str(paths["yunet"]), "", (512, 288),
        context.video["face_score"], context.video["nms_threshold"], 100)
    context.recognizer = cv2.FaceRecognizerSF.create(str(paths["sface"]), "")
    with np.load(paths["templates"], allow_pickle=False) as archive:
        templates = {role: archive[role].copy() for role in protocol["role_ids"] if role in archive}
    return context, templates, freeze["thresholds"]


class CropReader:
    """Keep a few forward deflate streams; retain only one sample's gray pixels."""

    def __init__(self, capacity=2):
        self.capacity, self.streams = capacity, OrderedDict()

    def close(self):
        for archive, stream, _, _ in self.streams.values():
            stream.close()
            archive.close()
        self.streams.clear()

    def read(self, reference):
        path = str(reference["path"])
        if path not in self.streams:
            require(file_sha(path) == reference["sha256"], "Historical crop archive SHA-256 changed")
            archive = zipfile.ZipFile(path)
            stream = archive.open("gray.npy")
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("Unsupported frozen crop NPY format")
            require(len(shape) == 3 and shape[1:] == (64, 64) and dtype == np.uint8 and not fortran,
                    "Malformed frozen crop layout")
            self.streams[path] = archive, stream, stream.tell(), shape[0]
            while len(self.streams) > self.capacity:
                _, (old_archive, old_stream, _, _) = self.streams.popitem(last=False)
                old_stream.close()
                old_archive.close()
        archive, stream, origin, n = self.streams[path]
        self.streams.move_to_end(path)
        start, stop = reference["start"], reference["stop"]
        require(type(start) is int and type(stop) is int and 0 <= start <= stop <= n,
                "Frozen sample crop offsets are invalid")
        stream.seek(origin + start * 4096)
        raw = stream.read((stop - start) * 4096)
        require(len(raw) == (stop - start) * 4096, "Truncated frozen crop sample")
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64, 64).copy()


def replay_case(row, reference, context, templates, thresholds, reader, signature):
    """Return only proven historical geometry; mismatch never becomes agreement."""
    require(row["split"] in SPLITS and row["dataset"] == "MELD", "Geometry scope is MELD Train/Validation")
    require(reference["reason"] == "" and reference["stop"] > reference["start"], "Expected V0-valid sample")
    frozen = reader.read(reference)
    n, cuts, candidates, error = context.observe_clip(row)
    if error:
        selected, reason, evidence = [], error, []
    else:
        selected, reason, evidence = matcher.evaluate(candidates, templates, row["speaker"],
            context.protocol["track_verification"], thresholds)
    reason = "" if selected else reason
    current = np.stack([face.gray for face in selected]) if selected else np.empty((0, 64, 64), np.uint8)
    same = current.shape == frozen.shape and current.dtype == frozen.dtype and current.tobytes() == frozen.tobytes()
    verified = bool(same and reason == reference["reason"])
    detail_by_track = {d["track"]: d for d in evidence}
    tracks, face_track = [], {}
    width, height, fps = (context.video[k] for k in ("width", "height", "fps"))
    for index, candidate in enumerate(candidates):
        observations = candidate["track"]
        for item in observations:
            face_track[id(item.face)] = index
        tracks.append({"track": index, "shot": candidate["shot"],
            "frame_indices": [int(o.face.frame) for o in observations],
            "decision": detail_by_track.get(index, {}).get("decision", "UNRECORDED"),
            "verification": detail_by_track.get(index, {}),
            "selected": detail_by_track.get(index, {}).get("decision") == "ACCEPTED"})
    frames = []
    for face in selected:
        x, y, w, h = map(float, face.box)
        frames.append({"frame": int(face.frame), "time_seconds": float(face.frame / fps),
            "box_xywh": [x, y, w, h], "box_normalized_xywh": [x / width, y / height, w / width, h / height],
            "track": face_track[id(face)], "gray_sha256": sha256(face.gray.tobytes()).hexdigest()})
    return {"split": row["split"], **{key: int(row[key]) for key in ("dialogue_id", "utterance_id", "source_utterance_index")},
        "video_sha256": row["video_sha256"], "geometry_signature": signature,
        "historical_geometry_verified": verified,
        "status": "VERIFIED_EXACT_V0_GRAY_REPLAY" if verified else "HISTORICAL_GEOMETRY_UNVERIFIED",
        "reason_matches": reason == reference["reason"], "gray_bytes_match": same,
        "historical_gray_count": len(frozen), "replayed_gray_count": len(current),
        "historical_gray_sha256": sha256(frozen.tobytes()).hexdigest(),
        "replayed_gray_sha256": sha256(current.tobytes()).hexdigest(), "replayed_missing_reason": reason,
        "fps": fps, "decode_canvas_wh": [width, height], "sampled_frames": n, "shot_boundaries": list(map(int, cuts)),
        "selected_frames": frames if verified else [], "tracks": tracks if verified else [],
        "unverified_replay_selected_count": len(frames) if not verified else None,
        "interpretation": "Box/track geometry is attributed to historical V0 only after exact ordered gray64 and reason equality. SFace/motion/sync decisions are not human identity truth.",
        "denseface_or_asd_executed": False, "human_review_status": "PENDING_HUMAN_REVIEW"}


def _case_path(private, row):
    return Path(private) / "v0_geometry/cases" / row["split"] / ("_".join(map(str, row_key(row))) + ".json")


def _signature(row, reference, provenance):
    return sha256(_bytes({"row": row, "historical_crop": reference, "replay": provenance})).hexdigest()


def _write_once(path, value):
    path = Path(path)
    raw = _bytes(value)
    if path.exists():
        require(path.read_bytes() == raw, "Existing geometry artifact differs; refusing overwrite")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _init(paths, repo):
    global CONTEXT, TEMPLATES, THRESHOLDS, READER
    CONTEXT, TEMPLATES, THRESHOLDS = make_context(paths, repo)
    READER = CropReader()


def _worker(job):
    row, reference, signature, path = job
    started = time.time()
    record = replay_case(row, reference, CONTEXT, TEMPLATES, THRESHOLDS, READER, signature)
    _write_once(path, record)
    return record["historical_geometry_verified"], time.time() - started


def load_verified(private, assets, *, require_complete=True):
    """Load private old-valid geometry; do not claim mismatched replays are truth."""
    provenance = json.loads((Path(private) / "v0_geometry/PROVENANCE.json").read_bytes())
    records = {split: {} for split in SPLITS}
    for split in SPLITS:
        for row, valid in zip(assets["rows"][split], assets["baseline"][split]["v0_valid"], strict=True):
            if not valid:
                continue
            path = _case_path(private, row)
            if not path.exists():
                require(not require_complete, "Missing V0 geometry replay record")
                continue
            record = json.loads(path.read_bytes())
            reference = assets["crops"][split]["v0"][row_key(row)]
            require(record["geometry_signature"] == _signature(row, reference, provenance)
                    and row_key(record) == row_key(row) and record["split"] == split
                    and record["video_sha256"] == row["video_sha256"], "V0 geometry record differs from Canonical provenance")
            require(record["historical_gray_count"] == reference["stop"] - reference["start"], "V0 crop count drifted")
            records[split][row_key(row)] = record
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Development-only technical check, never a completed full run")
    args = parser.parse_args()
    require(1 <= args.workers <= 16 and (args.limit is None or args.limit > 0), "Invalid replay worker/limit setting")
    repo = Path(__file__).resolve().parents[1]
    assets = load_assets(args.source_root, repo)
    source = repo / "extractor_reconstruction/visual/extract_visual.py"
    provenance = {"schema": "frozen_v0_geometry_replay_v1", "base_commit": "3a94eb112ae40c26fb183f85b199325e9dc98f52",
        "geometry_code_sha256": file_sha(__file__), "frozen_video_utilities_sha256": file_sha(source),
        "matcher_source_sha256": file_sha(matcher.__file__),
        "configuration_sha256": {name: file_sha(assets["paths"][name]) for name in
            ("matcher_protocol", "matcher_config", "video_config", "templates", "yunet", "sface")},
        "allowed_splits": list(SPLITS), "decoded_geometry": {"fps": 8, "width": 512, "height": 288},
        "test_accessed_by_replay": False, "denseface_or_asd_executed": False,
        "historical_features_modified": False, "human_review_status": "PENDING_HUMAN_REVIEW"}
    _write_once(args.private / "v0_geometry/PROVENANCE.json", provenance)
    jobs, selected_rows = [], []
    for split in SPLITS:
        for row, valid in zip(assets["rows"][split], assets["baseline"][split]["v0_valid"], strict=True):
            if valid and (args.limit is None or dialogue_group(split, row["dialogue_id"]) == "development"):
                selected_rows.append(row)
    if args.limit is not None:
        selected_rows.sort(key=lambda row: sha256(_bytes(["v0-geometry-technical", row["split"], row_key(row)])).hexdigest())
        selected_rows = selected_rows[:args.limit]
    for row in selected_rows:
        reference = assets["crops"][row["split"]]["v0"][row_key(row)]
        signature, path = _signature(row, reference, provenance), _case_path(args.private, row)
        if path.exists():
            cached = json.loads(path.read_bytes())
            require(cached["geometry_signature"] == signature, "Existing geometry cache has another frozen replay signature")
        else:
            jobs.append((row, reference, signature, path))
    started = time.time()
    print(f"V0 geometry: {len(selected_rows)} selected, {len(jobs)} new; workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(assets["paths"], repo)) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            ok, elapsed = future.result()
            if count % 100 == 0 or args.limit is not None:
                print(f"V0 geometry {count}/{len(jobs)} exact={ok} {elapsed:.2f}s", flush=True)
    records = load_verified(args.private, assets, require_complete=args.limit is None)
    totals = {split: {"replayed": len(records[split]), "verified": sum(r["historical_geometry_verified"] for r in records[split].values())}
              for split in SPLITS}
    if args.limit is None:
        require(sum(r["replayed"] for r in totals.values()) == 4457, "Full geometry replay does not cover every V0-valid row")
    receipt = {"phase": "full" if args.limit is None else "development_technical", "limit": args.limit,
        "selected": len(selected_rows), "new": len(jobs), "workers": args.workers, "elapsed_seconds": time.time() - started,
        "totals": totals, "completed_at": datetime.now(timezone.utc).isoformat(),
        "provenance_sha256": file_sha(args.private / "v0_geometry/PROVENANCE.json"),
        "ordered_record_sha256": sha256(_bytes([file_sha(_case_path(args.private, row)) for row in selected_rows])).hexdigest(),
        "human_review_status": "PENDING_HUMAN_REVIEW"}
    name = "receipt_full.json" if args.limit is None else f"receipt_limit{args.limit}_workers{args.workers}.json"
    receipt_path = args.private / "v0_geometry" / name
    if not receipt_path.exists():
        _write_once(receipt_path, receipt)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
