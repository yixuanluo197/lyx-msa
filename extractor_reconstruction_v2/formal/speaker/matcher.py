"""Match Canonical MELD speakers using shot-local tracks and independent identity evidence."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import imageio_ffmpeg
import numpy as np


REPO = Path(__file__).resolve().parents[3]
RUNTIME = REPO / "features_reconstructed_v2/formal/speaker"
V1 = REPO / "features_reconstructed"
PROTOCOL = Path(__file__).with_name("protocol.json")
ROLES = ("train", "validation")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_digest(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Source SHA-256 differs for {Path(path).name}")


def load_json(path):
    return json.loads(Path(path).read_bytes())


def normalized(vector):
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(value)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid SFace vector")
    return value / norm


def canonical_rows():
    path = V1 / "train_validation_input_manifest.jsonl"
    require_digest(path, load_json(PROTOCOL)["canonical_train_validation_sha256"])
    result = {}
    with path.open(encoding="utf-8") as reader:
        for line in reader:
            row = json.loads(line)
            if row["split"] not in ROLES:
                raise ValueError("Expected only Train/Validation identities")
            if row["dataset"] != "MELD":
                continue
            key = (row["split"], row["dialogue_id"], row["utterance_id"])
            if key in result:
                raise ValueError(f"Duplicate Canonical MELD row: {key}")
            result[key] = {name: row[name] for name in (
                "dataset", "split", "dialogue_id", "utterance_id", "utterance_index", "speaker",
                "video_path", "video_sha256", "media_start_seconds", "media_end_seconds",
                "utterance_start_seconds", "utterance_end_seconds",
            )}
    return result


@dataclass
class Observation:
    face: object
    landmarks: np.ndarray


def shot_boundaries(frames, config):
    """Return the first frame index of each new shot without pooling across cuts."""
    cuts = []
    previous_image, previous_histogram = None, None
    for index, frame in enumerate(frames):
        resized = cv2.resize(frame, tuple(config["comparison_size_wh"]), interpolation=cv2.INTER_AREA)
        lightness = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hist = np.histogram(lightness, config["histogram_bins"], (0, 256))[0] / lightness.size
        if previous_image is not None:
            difference = float(cv2.absdiff(resized, previous_image).mean() / 255)
            hist_difference = float(np.abs(hist - previous_histogram).sum() / 2)
            if difference >= config["high_bgr_min"] or (
                    difference >= config["mean_bgr_min"] and hist_difference >= config["luminance_histogram_half_l1_min"]):
                cuts.append(index)
        previous_image, previous_histogram = resized, hist
    return cuts


class VisualEvidence:
    """Frozen V1 face alignment plus an external identity embedding for the matcher."""

    def __init__(self, sface_path, detector_path=None):
        self.protocol = load_json(PROTOCOL)
        v1_config = V1 / "assets/visual/visual_extractor_config.json"
        require_digest(v1_config, self.protocol["pinned_video_config_sha256"])
        self.video_config = load_json(v1_config)
        self.video = self.video_config["video"]
        self.speaker = self.video_config["speaker"]
        source = REPO / "extractor_reconstruction/visual/extract_visual.py"
        require_digest(source, self.protocol["pinned_video_utilities_sha256"])
        spec = importlib.util.spec_from_file_location("lyx_formal_pinned_video_utils", source)
        self.utils = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.utils
        spec.loader.exec_module(self.utils)

        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        require_digest(self.ffmpeg, self.video_config["ffmpeg"]["sha256"])
        if detector_path is None:
            detector_path = v1_config.parent / "face_detection_yunet_2023mar.onnx"
        require_digest(detector_path, self.video_config["assets"]["face_detection_yunet_2023mar.onnx"]["sha256"])
        require_digest(sface_path, self.protocol["model"]["sha256"])
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (self.video["width"], self.video["height"]),
            self.video["face_score"], self.video["nms_threshold"], 100)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")

    def observations(self, frame, index):
        detections = self.utils.detect_faces(frame, self.detector, self.video, False)
        result = []
        for landmarks in sorted(detections, key=lambda row: tuple(row[:4])):
            face = self.utils.align_face(frame, landmarks, index, self.video)
            if face is not None:
                result.append(Observation(face, landmarks))
        return result

    def embed(self, frame, observation):
        crop = self.recognizer.alignCrop(frame, observation.landmarks)
        return normalized(self.recognizer.feature(crop))

    def tracks(self, observations, start, stop):
        tracks = []
        for index in range(start, stop):
            faces = observations[index]
            pairs = []
            for track_id, track in enumerate(tracks):
                previous = track[-1].face
                if index - previous.frame > self.video["tracking_max_frame_gap"]:
                    continue
                for face_id, observation in enumerate(faces):
                    face = observation.face
                    overlap = self.utils.iou(previous.box, face.box)
                    appearance = float(np.dot(previous.appearance, face.appearance))
                    if overlap >= self.video["tracking_min_iou"] and appearance >= self.video["tracking_min_appearance"]:
                        pairs.append((-(overlap + 0.15 * appearance), track_id, face_id))
            used_tracks, used_faces = set(), set()
            for _, track_id, face_id in sorted(pairs):
                if track_id not in used_tracks and face_id not in used_faces:
                    tracks[track_id].append(faces[face_id])
                    used_tracks.add(track_id)
                    used_faces.add(face_id)
            tracks.extend([face] for i, face in enumerate(faces) if i not in used_faces)
        return tracks

    def video_frames(self, row):
        path = row.get("video_path")
        if not path or not Path(path).is_file():
            return []
        self.require_video(row)
        return self.utils.video_frames(self.ffmpeg, path, (row["media_start_seconds"], row["media_end_seconds"]), self.video)

    def require_video(self, row):
        require_digest(row["video_path"], row["video_sha256"])

    def sync(self, track, envelope, start, stop):
        times, motion = self.utils.speech_motion([item.face for item in track])
        scores = []
        for lag in (-1, 0, 1):
            hit = times + lag
            keep = (hit >= start) & (hit < min(stop, len(envelope)))
            n = int(keep.sum())
            if n < self.protocol["track_verification"]["minimum_sync_pairs"]:
                continue
            sampled_audio = np.log(np.maximum(envelope[hit[keep]], 1e-4))
            sampled_motion = motion[keep]
            if sampled_audio.std() > 1e-4 and sampled_motion.std() > 1e-4:
                value = float(np.corrcoef(sampled_audio, sampled_motion)[0, 1] - abs(lag) * .04)
                scores.append((value, n, lag))
        best = max(scores) if scores else (None, 0, None)
        return (float(motion.mean()) if motion.size else 0.0), best

    def observe_clip(self, row):
        try:
            frames = self.video_frames(row)
            if not len(frames):
                return 0, [], [], "MISSING_OR_EMPTY_VIDEO"
            path = row["video_path"]
            bounds = (row["media_start_seconds"], row["media_end_seconds"])
            envelope = self.utils.audio_envelope(self.ffmpeg, path, bounds, self.speaker["sample_rate"], self.video["fps"])
            if not len(envelope) or float(envelope.max()) < 1e-4:
                return len(frames), [], [], "NO_USABLE_AUDIO"
        except self.utils.DecodeError:
            return 0, [], [], "MP4_OR_AUDIO_DECODE_FAILURE"

        cuts = shot_boundaries(frames, self.protocol["scene_detection"])
        observations = [self.observations(frame, index) for index, frame in enumerate(frames)]
        bounds = [0, *cuts, len(frames)]
        cfg = self.protocol["track_verification"]
        candidates = []
        for shot, (start, stop) in enumerate(zip(bounds, bounds[1:])):
            for track in self.tracks(observations, start, stop):
                if len(track) < max(2, (stop - start) * cfg["minimum_track_fraction_of_shot"]):
                    continue
                indices = np.linspace(0, len(track) - 1, min(len(track), cfg["maximum_identity_frames_per_track"]),
                                      dtype=np.int64)
                vectors = [self.embed(frames[track[i].face.frame], track[i]) for i in indices]
                activity, (sync, pairs, lag) = self.sync(track, envelope, start, stop)
                candidates.append({"shot": shot, "track": track, "vectors": np.stack(vectors), "activity": activity,
                                   "sync": sync, "sync_pairs": pairs, "lag": lag})
        return len(frames), cuts, candidates, None


def role_scores(vectors, templates, k):
    result = {}
    for role, reference in templates.items():
        similarity = vectors @ reference.T
        top = np.sort(similarity, axis=1)[:, -k:]
        result[role] = top.mean(axis=1)
    return result


def evaluate(candidates, templates, role, policy, thresholds):
    if role not in templates:
        return [], "CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES", []
    verified_by_shot = {}
    evidence = []
    for index, candidate in enumerate(candidates):
        scores = role_scores(candidate["vectors"], templates, policy["identity_score_top_prototypes"])
        target = scores[role]
        competitor = np.max(np.stack([v for name, v in scores.items() if name != role]), axis=0)
        share = float(np.mean((target >= thresholds["minimum_target_cosine"])
                              & (target - competitor >= thresholds["minimum_role_margin"])))
        medians = {name: float(np.median(values)) for name, values in scores.items()}
        detail = {
            "track": index, "shot": candidate["shot"], "frames": len(candidate["track"]),
            "expected_role": role, "nearest_role": max(medians, key=medians.get), "target_cosine": medians[role],
            "target_margin": float(np.median(target - competitor)), "identity_agreement": share,
            "mouth_activity": candidate["activity"], "av_sync": candidate["sync"],
            "av_sync_pairs": candidate["sync_pairs"], "av_lag_frames": candidate["lag"],
        }
        if len(target) < policy["minimum_identity_frames_per_track"] or share < policy["minimum_identity_agreement"]:
            detail["decision"] = "ROLE_NOT_VERIFIED"
        elif candidate["activity"] < policy["minimum_mouth_activity"]:
            detail["decision"] = "INSUFFICIENT_MOUTH_ACTIVITY"
        elif candidate["sync"] is None or candidate["sync"] < thresholds["minimum_av_correlation"]:
            detail["decision"] = "INSUFFICIENT_AUDIOVISUAL_SYNC"
        else:
            detail["decision"] = "ROLE_MOTION_AND_SYNC_VERIFIED"
            verified_by_shot.setdefault(candidate["shot"], []).append(detail)
        evidence.append(detail)

    selected = []
    for ready in verified_by_shot.values():
        ready.sort(key=lambda item: (-item["av_sync"], -item["target_cosine"], item["track"]))
        if len(ready) > 1 and ready[0]["av_sync"] - ready[1]["av_sync"] < policy["same_role_multi_track_sync_margin"]:
            for item in ready:
                item["decision"] = "AMBIGUOUS_TRACK_IN_SHOT"
            continue
        selected.extend(item.face for item in candidates[ready[0]["track"]]["track"])
        ready[0]["decision"] = "ACCEPTED"
    if selected:
        return selected, "SHOT_ROLE_AND_AUDIOVISUAL_SYNC", evidence
    return [], ("NO_STABLE_FACE" if not candidates else "NO_VERIFIED_SPEAKER_SHOT"), evidence


class MeldSpeakerMatcher:
    """Frozen matcher that returns the grayscale crops consumed by DenseFace."""

    def __init__(self, templates_path, sface_path, detector_path=None, config_path=None):
        self.evidence = VisualEvidence(sface_path, detector_path)
        freeze_path = config_path or RUNTIME / "frozen_matching.json"
        self.freeze = load_json(freeze_path)
        require_digest(templates_path, self.freeze["templates_sha256"])
        if self.freeze["matcher_sha256"] != sha256_file(__file__) or self.freeze["protocol_sha256"] != sha256_file(PROTOCOL):
            raise ValueError("Speaker matcher code or protocol drift")
        with np.load(templates_path, allow_pickle=False) as stored:
            self.templates = {role: stored[role].copy() for role in self.evidence.protocol["role_ids"] if role in stored}
        self.rows = canonical_rows()

    def selected_faces(self, row):
        key = (row["split"], row["dialogue_id"], row["utterance_id"])
        expected = self.rows.get(key)
        if expected is None or any(row[name] != expected[name] for name in (
                "dataset", "speaker", "video_sha256", "video_path", "media_start_seconds", "media_end_seconds")):
            raise ValueError(f"Non-Canonical input or speaker metadata drift at {key}")
        frames, cuts, tracks, error = self.evidence.observe_clip(expected)
        if error is None:
            selected, reason, evidence = evaluate(tracks, self.templates, expected["speaker"],
                                                  self.evidence.protocol["track_verification"], self.freeze["thresholds"])
        else:
            selected, reason, evidence = [], error, []
        receipt = {name: expected[name] for name in (
            "split", "dialogue_id", "utterance_id", "utterance_index", "video_sha256", "speaker",
        )}
        receipt.update(speaker_match=reason, missing_reason="" if selected else reason,
                       selected_relative_frame_indices=[face.frame for face in selected],
                       speaker_track_evidence=evidence, sampled_frames=frames, shot_boundaries=cuts)
        return [face.gray for face in selected], receipt
