"""Extract ordered, provenance-checked 342d visual features from the LYX manifest."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feature_store import authorize_test, read_rows  # noqa: E402


@lru_cache(maxsize=None)
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DecodeError(RuntimeError):
    """An input clip could not be decoded within the fixed resource limit."""


def decode(ffmpeg, path, segment, output):
    start, end = segment
    command = [ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1"]
    if start is not None:
        command += ["-ss", f"{start:.6f}"]
    command += ["-i", str(path)]
    if end is not None:
        command += ["-t", f"{end - start:.6f}"]
    command.extend(output)
    command.append("pipe:1")
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise DecodeError(type(error).__name__) from error
    return result.stdout


def video_frames(ffmpeg, path, segment, config):
    width, height, fps = (config[key] for key in ("width", "height", "fps"))
    filters = (f"fps={fps}:start_time=0:round=near,"
               f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bilinear,"
               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    output = ["-map", "0:v:0", "-an", "-vf", filters, "-pix_fmt", "bgr24", "-f", "rawvideo"]
    raw = decode(ffmpeg, path, segment, output)
    if len(raw) % (width * height * 3):
        raise DecodeError("truncated_rawvideo")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def audio_envelope(ffmpeg, path, segment, sample_rate, fps):
    output = ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le"]
    raw = decode(ffmpeg, path, segment, output)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    block = sample_rate // fps
    if samples.size == 0:
        return np.empty(0)
    padded = np.pad(samples, (0, (-len(samples)) % block))
    return np.sqrt(np.mean(padded.reshape(-1, block) ** 2, axis=1))


@dataclass
class Face:
    frame: int
    box: np.ndarray
    gray: np.ndarray
    appearance: np.ndarray


def align_face(frame, observation, frame_index, config):
    x, y, width, height = observation[:4]
    if min(width, height) < config["minimum_face_pixels"]:
        return None
    eyes = sorted((observation[4:6], observation[6:8]), key=lambda point: point[0])
    mouth = (observation[10:12] + observation[12:14]) / 2
    source = np.asarray([*eyes, mouth], dtype=np.float32)
    target = np.asarray([config["eye_left_target"], config["eye_right_target"],
                         config["mouth_target"]], dtype=np.float32)
    if source[1, 0] - source[0, 0] < width * 0.15 or mouth[1] - source[:2, 1].mean() < height * 0.15:
        return None
    transform = cv2.getAffineTransform(source, target)
    crop_size = config["fer_crop_size"]
    gray = cv2.warpAffine(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), transform, (crop_size, crop_size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    appearance = cv2.resize(gray[16:36, 18:46], (8, 6), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    appearance -= appearance.mean()
    appearance /= max(float(np.linalg.norm(appearance)), 1e-8)
    return Face(frame_index, np.asarray([x, y, width, height]), gray, appearance)


def iou(a, b):
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def detect_faces(frame, detector, config, panel_search):
    if panel_search:
        height, width = frame.shape[:2]
        crop_top, crop_end = (int(value * height) for value in config["iemocap_panel_crop"])
        left_width = width // 2
        projected = []
        for left, right in ((0, left_width), (left_width, width)):
            cropped = frame[crop_top:crop_end, left:right]
            panel = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
            _, rows = detector.detect(panel)
            if rows is None:
                continue
            for row in rows:
                translated = row.copy()
                translated[:14:2] *= (right - left) / width
                translated[1:14:2] *= (crop_end - crop_top) / height
                translated[[0, 4, 6, 8, 10, 12]] += left
                translated[[1, 5, 7, 9, 11, 13]] += crop_top
                projected.append(translated)
        if projected:
            return projected
    _, detections = detector.detect(frame)
    return [] if detections is None else detections


def face_tracks(frames, detector, config, panel_search=False):
    tracks = []
    for index, frame in enumerate(frames):
        detections = detect_faces(frame, detector, config, panel_search)
        faces = [align_face(frame, row, index, config) for row in sorted(detections, key=lambda row: tuple(row[:4]))]
        faces = [face for face in faces if face is not None]
        candidates = []
        for track_index, track in enumerate(tracks):
            previous = track[-1]
            if index - previous.frame > config["tracking_max_frame_gap"]:
                continue
            for face_index, face in enumerate(faces):
                overlap = iou(previous.box, face.box)
                appear = float(np.dot(previous.appearance, face.appearance))
                if overlap >= config["tracking_min_iou"] and appear >= config["tracking_min_appearance"]:
                    candidates.append((-(overlap + 0.15 * appear), track_index, face_index))
        used_tracks, used_faces = set(), set()
        for _, track_index, face_index in sorted(candidates):
            if track_index not in used_tracks and face_index not in used_faces:
                tracks[track_index].append(faces[face_index])
                used_tracks.add(track_index)
                used_faces.add(face_index)
        tracks.extend([face] for face_index, face in enumerate(faces) if face_index not in used_faces)
    return tracks


def speech_motion(track):
    times, values = [], []
    for before, after in zip(track, track[1:]):
        if after.frame - before.frame != 1:
            continue
        difference = np.abs(after.gray.astype(np.int16) - before.gray)
        mouth = difference[36:55, 21:43].mean()
        upper_face = difference[20:34, 21:43].mean()
        times.append(after.frame)
        values.append(max(0.0, mouth - 0.55 * upper_face))
    return np.asarray(times, dtype=np.int64), np.asarray(values, dtype=np.float64)


def choose_track(tracks, envelope, frame_count, config):
    eligible = [index for index, track in enumerate(tracks)
                if len(track) >= max(2, frame_count * config["minimum_coverage"])]
    if not eligible:
        return None, "NO_STABLE_FACE", []
    if envelope.size == 0 or float(envelope.max()) < 1e-4:
        return None, "NO_USABLE_AUDIO_FOR_SPEAKER_MATCH", []
    scores = []
    for index in eligible:
        times, motion = speech_motion(tracks[index])
        activity = float(motion.mean()) if motion.size else 0.0
        correlations = []
        for lag in (-1, 0, 1):
            matching_times = times + lag
            keep = (matching_times >= 0) & (matching_times < len(envelope))
            if int(keep.sum()) < config["multi_track_min_pairs"]:
                continue
            av = np.log(np.maximum(envelope[matching_times[keep]], 1e-4))
            mv = motion[keep]
            if av.std() > 1e-4 and mv.std() > 1e-4:
                correlation = float(np.corrcoef(av, mv)[0, 1]) - abs(lag) * 0.04
                correlations.append(correlation)
        scores.append({"index": index, "frames": len(tracks[index]), "activity": activity,
                       "sync": max(correlations) if correlations else None})
    if len(scores) == 1:
        score = scores[0]
        if score["activity"] < config["minimum_activity"]:
            return None, "SINGLE_FACE_WITHOUT_SPEECH_MOTION", scores
        return score["index"], "SINGLE_ACTIVE_TRACK_HEURISTIC", scores
    ranked = sorted((s for s in scores if s["sync"] is not None and s["activity"] >= config["minimum_activity"]),
                    key=lambda s: (-s["sync"], s["index"]))
    if not ranked or ranked[0]["sync"] < config["min_av_correlation"]:
        return None, "MULTI_FACE_NO_SYNCHRONY", scores
    if len(ranked) > 1 and ranked[0]["sync"] - ranked[1]["sync"] < config["min_track_margin"]:
        return None, "MULTI_FACE_AMBIGUOUS", scores
    return ranked[0]["index"], "AUDIOVISUAL_SYNCHRONY_HEURISTIC", scores


def choose_iemocap_track(frames, tracks, row, config):
    marker = re.fullmatch(r"Ses0[1-5]([FM])_.+", row["dialogue_id"])
    talker = row.get("speaker")
    utterance = re.fullmatch(re.escape(row["dialogue_id"]) + r"_([FM])\d+", row["utterance_id"])
    if marker is None or utterance is None or talker != utterance[1]:
        return None, "IEMOCAP_SPEAKER_METADATA_MISMATCH", {}
    panel = config["iemocap_panel"]
    _, height, width, _ = frames.shape
    middle = width // 2
    vertical = frames[:, height // 3: 2 * height // 3]
    center = np.median(vertical[:, :, middle - 1:middle + 2], axis=(1, 2, 3))
    left = np.median(vertical[:, :, middle - 20:middle - 12], axis=(1, 2, 3))
    right = np.median(vertical[:, :, middle + 12:middle + 20], axis=(1, 2, 3))
    seam = (center <= panel["seam_max_intensity"]) & (
        np.minimum(left, right) - center >= panel["seam_min_contrast"])
    seam_share = float(seam.mean())
    side = panel["marked_side"]
    if talker != marker[1]:
        side = "right" if side == "left" else "left"
    evidence = {"marked_role": marker[1], "talker_role": talker,
                "expected_panel": side, "seam_frame_share": seam_share, "candidates": []}
    if seam_share < panel["seam_min_frame_share"]:
        return None, "IEMOCAP_PANEL_GEOMETRY_UNVERIFIED", evidence
    for index, track in enumerate(tracks):
        if len(track) < max(2, len(frames) * config["minimum_coverage"]):
            continue
        boxes = np.stack([face.box for face in track])
        centers = (boxes[:, 0] + boxes[:, 2] / 2) / width
        margin = panel["panel_margin_fraction"]
        matches = centers < 0.5 - margin if side == "left" else centers > 0.5 + margin
        if matches.all():
            area = float(np.median(boxes[:, 2] * boxes[:, 3]))
            evidence["candidates"].append({"index": index, "frames": len(track), "median_box_area": area})
    ranked = sorted(evidence["candidates"], key=lambda item: (-item["median_box_area"], -item["frames"], item["index"]))
    if not ranked:
        return None, "IEMOCAP_TARGET_PANEL_NO_STABLE_FACE", evidence
    if len(ranked) > 1 and ranked[0]["median_box_area"] < panel["min_foreground_area_ratio"] * ranked[1]["median_box_area"]:
        return None, "IEMOCAP_TARGET_PANEL_AMBIGUOUS", evidence
    return ranked[0]["index"], "IEMOCAP_CORPUS_PANEL", evidence


class Extractor:
    def __init__(self, config_path):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if not self.config["weights_frozen"]:
            raise ValueError("The visual extractor must have frozen assets")
        for package, version in self.config["environment"].items():
            current = sys.version.split()[0] if package == "python" else importlib.metadata.version(package)
            if current != version:
                raise ValueError(f"Frozen visual environment differs: {package} {current} != {version}")
        directory = config_path.parent
        for filename, metadata in self.config["assets"].items():
            if sha256(directory / filename) != metadata["sha256"]:
                raise ValueError(f"Visual asset SHA-256 mismatch: {filename}")
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        if sha256(self.ffmpeg) != self.config["ffmpeg"]["sha256"]:
            raise ValueError("FFmpeg executable SHA-256 mismatch")
        self.projection = np.load(directory / "ferplus-342-projection.npy", allow_pickle=False)
        expected = (self.config["projection"]["source_dim"], 342)
        if self.projection.shape != expected or self.projection.dtype != np.float32:
            raise ValueError("Invalid frozen projection shape or dtype")
        self.video = self.config["video"]
        self.speaker = self.config["speaker"]
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self.detector = cv2.FaceDetectorYN.create(str(directory / "face_detection_yunet_2023mar.onnx"), "",
                                                  (self.video["width"], self.video["height"]),
                                                  self.video["face_score"], self.video["nms_threshold"], 100)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.model = ort.InferenceSession(str(directory / "ferplus-preclassifier.onnx"), options,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.model.get_inputs()[0].name
        self.embedding_name = self.config["embedding"]["name"]
        self.config_sha256 = sha256(config_path)

    def extract(self, row):
        path = row.get("video_path")
        start, end = row.get("media_start_seconds"), row.get("media_end_seconds")
        meta = {"dataset": row["dataset"], "split": row["split"], "dialogue_id": row["dialogue_id"],
                "utterance_id": row["utterance_id"], "utterance_index": row["utterance_index"],
                "speaker": row.get("speaker"), "video_path": path, "time_bounds": [start, end],
                "config_sha256": self.config_sha256}
        if not path or not Path(path).is_file():
            return None, "MISSING_VIDEO", meta
        if (start is None) != (end is None) or (start is not None and not (0 <= start < end)):
            return None, "INVALID_TIME_BOUNDS", meta
        if row["dataset"] == "IEMOCAP" and start is None:
            return None, "MISSING_IEMOCAP_TIME_BOUNDS", meta
        meta["video_sha256"] = sha256(path)
        if row.get("video_sha256") and row["video_sha256"] != meta["video_sha256"]:
            raise ValueError(f"Canonical manifest video SHA-256 mismatch: {path}")
        try:
            frames = video_frames(self.ffmpeg, path, (start, end), self.video)
        except DecodeError as error:
            meta["decode_failure"] = str(error)
            return None, "VIDEO_DECODE_FAILURE", meta
        meta["sampled_frames"] = len(frames)
        if not len(frames):
            return None, "NO_SAMPLEABLE_FRAMES", meta
        tracks = face_tracks(frames, self.detector, self.video, panel_search=row["dataset"] == "IEMOCAP")
        meta["tracked_faces"] = len(tracks)
        if not tracks:
            return None, "NO_DETECTED_FACE", meta
        if row["dataset"] == "IEMOCAP":
            selected, match, evidence = choose_iemocap_track(frames, tracks, row, self.speaker)
        else:
            meta["speaker_audio_path"] = path
            meta["speaker_audio_sha256"] = meta["video_sha256"]
            try:
                envelope = audio_envelope(self.ffmpeg, path, (start, end),
                                          self.speaker["sample_rate"], self.video["fps"])
            except DecodeError as error:
                meta["speaker_audio_failure"] = str(error)
                return None, "SPEAKER_AUDIO_DECODE_FAILURE", meta
            selected, match, evidence = choose_track(tracks, envelope, len(frames), self.speaker)
        meta["speaker_match"] = match
        meta["speaker_track_evidence"] = evidence
        if selected is None:
            return None, match, meta
        chosen = tracks[selected]
        meta["selected_relative_frame_indices"] = [face.frame for face in chosen]
        embeddings = [self.model.run([self.embedding_name],
                                     {self.input_name: face.gray.astype(np.float32)[None, None, :, :]})[0].reshape(-1)
                      for face in chosen]
        pooled = np.mean(np.stack(embeddings), axis=0, dtype=np.float64).astype(np.float32)
        feature = pooled @ self.projection
        if feature.shape != (342,) or not np.isfinite(feature).all() or not np.any(feature):
            raise ValueError(f"Degenerate FER+ embedding for {row['dialogue_id']}/{row['utterance_id']}")
        return feature, "", meta


def authorize_generation(root, input_manifest, dataset, config_path):
    authorize_test(root, input_manifest, "test")
    shared = json.loads((root / "extractor_config.json").read_bytes())
    catalog = json.loads((root / "asset_hash_manifest.json").read_bytes())["assets"]
    frozen_keys = set(shared["extractors"][f"{dataset}/visual"]["full_asset_keys"])
    config = json.loads(config_path.read_bytes())
    assets = {
        "visual/configuration": config_path,
        "visual/code/extract_visual.py": Path(__file__),
        **{f"visual/{name}": config_path.parent / name for name in config["assets"]},
    }
    for key, filename in assets.items():
        pinned = catalog.get(key)
        if (key not in frozen_keys or pinned is None or Path(pinned["path"]).resolve() != filename.resolve()
                or pinned["sha256"] != sha256(filename)):
            raise ValueError(f"{dataset}/visual: active asset differs from the full manifest: {key}")
    ffmpeg_digest = sha256(imageio_ffmpeg.get_ffmpeg_exe())
    if not any(catalog[key]["sha256"] == ffmpeg_digest and "ffmpeg" in key for key in frozen_keys):
        raise ValueError(f"{dataset}/visual: FFmpeg differs from the full manifest")


def dialogue_boundaries(rows):
    starts = [0]
    seen = {rows[0]["dialogue_id"]}
    for i in range(1, len(rows)):
        dialogue = rows[i]["dialogue_id"]
        if dialogue != rows[i - 1]["dialogue_id"]:
            if dialogue in seen:
                raise ValueError(f"Noncontiguous dialogue in input: {dialogue}")
            seen.add(dialogue)
            starts.append(i)
    return [*starts, len(rows)]


def select_dialogue_range(rows, bounds, dialogue_range):
    lo, hi = dialogue_range
    if not 0 <= lo < hi < len(bounds):
        raise ValueError("Invalid half-open dialogue range")
    return rows[bounds[lo]:bounds[hi]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-frozen-test", action="store_true")
    parser.add_argument("--generation-root", type=Path)
    parser.add_argument("--dialogue-range", type=int, nargs=2, metavar=("START", "END"))
    args = parser.parse_args()
    if args.split == "test" and (not args.allow_frozen_test or args.generation_root is None):
        parser.error("Test extraction requires --allow-frozen-test and --generation-root")
    if args.generation_root is not None:
        authorize_generation(args.generation_root, args.manifest, args.dataset, args.config)
    elif args.manifest.name == "raw_input_manifest.jsonl":
        parser.error("Full input manifest requires --generation-root")
    if args.output.suffix != ".npz":
        parser.error("The output must be a .npz file")
    if args.output.exists():
        parser.error(f"Will not replace a feature artifact: {args.output}")
    rows = read_rows(args.manifest, args.dataset, args.split)
    if args.dialogue_range is not None:
        rows = select_dialogue_range(rows, dialogue_boundaries(rows), args.dialogue_range)
    extractor = Extractor(args.config)
    features = np.zeros((len(rows), 342), dtype=np.float32)
    valid = np.zeros(len(rows), dtype=bool)
    reasons, provenance = [], []
    start_time = time.monotonic()
    for index, row in enumerate(rows):
        value, reason, meta = extractor.extract(row)
        if value is not None:
            features[index] = value
            valid[index] = True
        reasons.append(reason)
        provenance.append({**meta, "valid": bool(valid[index]), "missing_reason": reason})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    npz = args.output.with_suffix(f".{os.getpid()}.tmp")
    sidecar = args.output.with_suffix(".rows.jsonl")
    pending_sidecar = sidecar.with_suffix(f".{os.getpid()}.tmp")
    try:
        with npz.open("xb") as handle:
            ids_type = np.int64 if args.dataset == "MELD" else np.str_
            np.savez(handle, dialogue_id=np.asarray([r["dialogue_id"] for r in rows], dtype=ids_type),
                     utterance_id=np.asarray([r["utterance_id"] for r in rows], dtype=ids_type),
                     utterance_index=np.asarray([r["utterance_index"] for r in rows], dtype=np.int64),
                     features=features, valid=valid, missing_reason=np.asarray(reasons, dtype=np.str_))
        with pending_sidecar.open("x", encoding="utf-8") as handle:
            for record in provenance:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        pending_sidecar.replace(sidecar)
        npz.replace(args.output)
    finally:
        npz.unlink(missing_ok=True)
        pending_sidecar.unlink(missing_ok=True)
    print(json.dumps({"dataset": args.dataset, "split": args.split, "utterances": len(rows),
                      "dialogue_range": args.dialogue_range,
                      "valid": int(valid.sum()), "missing_reasons": dict(Counter(r for r in reasons if r)),
                      "seconds": time.monotonic() - start_time, "asset_config_sha256": extractor.config_sha256,
                      "input_manifest_sha256": sha256(args.manifest), "feature_sha256": sha256(args.output),
                      "row_provenance_sha256": sha256(sidecar)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
