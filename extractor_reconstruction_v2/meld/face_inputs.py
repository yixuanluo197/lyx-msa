"""Create a small held-out MELD Track→Gray input package for V2 DenseFace."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


REPO = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("config.json")
OUTPUT_ROOT = REPO / "features_reconstructed_v2/meld"
MATCHING_SOURCE = REPO / "extractor_reconstruction/visual/extract_visual.py"
ROLES = ("train", "validation")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_matching_contract(expected):
    if sha256_file(MATCHING_SOURCE) != expected:
        raise ValueError("Speaker matching source differs from the pinned V1 utilities")
    spec = importlib.util.spec_from_file_location("lyx_pinned_v1_video_utils", MATCHING_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pick_rows(manifest, count, expected):
    if sha256_file(manifest) != expected:
        raise ValueError("Expected the frozen Canonical Train/Validation smoke manifest")
    by_role = defaultdict(list)
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            role = row["split"]
            if role not in ROLES:
                raise ValueError("V2 small-sample extraction accepts only Train and Validation")
            if row["dataset"] == "MELD" and len(by_role[role]) < count:
                by_role[role].append(row)
    if any(len(by_role[role]) != count for role in ROLES):
        raise ValueError("The pinned manifest has fewer MELD rows than requested")
    return [row for role in ROLES for row in by_role[role]]


def selected_faces(row, config, matcher, detector, ffmpeg):
    meta = {name: row[name] for name in ("split", "dialogue_id", "utterance_id", "utterance_index", "video_sha256")}
    path = row.get("video_path")
    if not path:
        return [], {**meta, "missing_reason": "MISSING_VIDEO"}
    if sha256_file(path) != row["video_sha256"]:
        raise ValueError("Canonical video does not match pinned source hash")
    segment = row["media_start_seconds"], row["media_end_seconds"]
    video = config["video"]
    speaker = config["speaker"]
    try:
        frames = matcher.video_frames(ffmpeg, path, segment, video)
        if not len(frames):
            return [], {**meta, "missing_reason": "NO_SAMPLEABLE_FRAMES"}
        tracks = matcher.face_tracks(frames, detector, video)
        if not tracks:
            return [], {**meta, "missing_reason": "NO_DETECTED_FACE", "sampled_frames": len(frames)}
        envelope = matcher.audio_envelope(ffmpeg, path, segment, speaker["sample_rate"], video["fps"])
    except matcher.DecodeError:
        return [], {**meta, "missing_reason": "MP4_OR_AUDIO_DECODE_FAILURE"}
    index, decision, scores = matcher.choose_track(tracks, envelope, len(frames), speaker)
    selected = tracks[index] if index is not None else []
    return [face.gray for face in selected], {
        **meta, "speaker": row["speaker"], "speaker_match": decision,
        "selected_relative_frame_indices": [face.frame for face in selected],
        "speaker_track_evidence": scores, "sampled_frames": len(frames), "tracked_faces": len(tracks),
        "missing_reason": "" if selected else decision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--count-per-split", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("V2 face inputs must be written below features_reconstructed_v2/meld")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if sha256_file(args.detector) != config["detector_sha256"]:
        raise ValueError("Unexpected YuNet detector bytes")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if sha256_file(ffmpeg) != config["ffmpeg_sha256"]:
        raise ValueError("Unexpected FFmpeg executable")
    matcher = import_matching_contract(config["matching_source_sha256"])
    rows = pick_rows(args.manifest, args.count_per_split, config["canonical_smoke_manifest_sha256"])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    video = config["video"]
    detector = cv2.FaceDetectorYN.create(str(args.detector), "", (video["width"], video["height"]),
                                        video["face_score"], video["nms_threshold"], 100)
    faces, claims, offsets = [], [], [0]
    for row in rows:
        selected, claim = selected_faces(row, config, matcher, detector, ffmpeg)
        faces.extend(selected)
        offsets.append(len(faces))
        claims.append(claim)
    crops = np.stack(faces) if faces else np.empty((0, 64, 64), dtype=np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, gray_frames=crops, offsets=np.asarray(offsets, dtype=np.int64))
    receipt = {
        "scope": "canonical_train_validation_only",
        "config_sha256": sha256_file(CONFIG),
        "face_inputs_sha256": sha256_file(args.output),
        "manifest_sha256": config["canonical_smoke_manifest_sha256"],
        "detector_sha256": config["detector_sha256"],
        "matcher_sha256": config["matching_source_sha256"],
        "row_count": len(rows), "frame_count": len(faces), "rows": claims,
    }
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "rows"}))


if __name__ == "__main__":
    main()
