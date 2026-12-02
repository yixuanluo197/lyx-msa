"""Track and align only the Canonical speaker's own IEMOCAP video panel."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import cv2
import numpy as np

from extractor_reconstruction_v2.iemocap.native_3dcnn import clip_indices, speaker_panel


DETECTOR_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SETTINGS = {
    "score_threshold": 0.60,
    "nms_threshold": 0.30,
    "detector_upscale": 2,
    "maximum_gap_frames": 2,
    "minimum_track_share": 0.55,
    "minimum_short_track_score": 0.80,
    "maximum_link_center_displacement_in_face_heights_per_frame": 0.44,
    "maximum_link_scale_ratio": 1.65,
    "maximum_link_roll_change_degrees": 28.0,
    "minimum_eyes_over_box_width": 0.16,
    "minimum_box_size_in_source_pixels": [14, 18],
    "maximum_roll_degrees": 43.0,
    "minimum_continuous_track_direct_frames": 3,
    "B_side_multiplier": 1.60,
    "B_center_shift_in_face_heights": -0.05,
    "C_side_multiplier": 2.55,
    "C_center_shift_in_face_heights": 0.38,
}


def new_detector(path: Path):
    """Construct the same CPU YuNet detector in each worker process."""
    cv2.setNumThreads(1)
    return cv2.FaceDetectorYN.create(
        str(path), "", (320, 320), SETTINGS["score_threshold"],
        SETTINGS["nms_threshold"], 64,
    )


@dataclass
class Observation:
    bbox: np.ndarray
    landmarks: np.ndarray
    score: float
    roll: float

    @property
    def center(self):
        return self.bbox[:2] + self.bbox[2:] * .5

    @property
    def height(self):
        return float(self.bbox[3])


@dataclass
class Track:
    frames: dict = field(default_factory=dict)

    @property
    def last(self):
        return next(reversed(self.frames))


def box_inside(box, bounds):
    left, top, right, bottom = bounds
    x, y, width, height = box
    return (
        left <= x and top <= y
        and x + width <= right and y + height <= bottom
    )


def validate_observation(data, panel):
    bbox = data[:4].copy()
    landmarks = data[4:14].reshape(5, 2).copy()
    score = float(data[14])
    if not np.isfinite(data).all():
        return None
    if not (np.all(bbox[2:] >= SETTINGS["minimum_box_size_in_source_pixels"]) and box_inside(bbox, panel)):
        return None
    eyes = landmarks[:2][np.argsort(landmarks[:2, 0])]
    mouths = landmarks[-2:]
    delta = eyes[1] - eyes[0]
    roll = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
    if (
        np.linalg.norm(delta) < SETTINGS["minimum_eyes_over_box_width"] * bbox[2]
        or abs(roll) > SETTINGS["maximum_roll_degrees"]
        or mouths[:, 1].mean() <= eyes[:, 1].mean() + .12 * bbox[3]
        or not np.all(landmarks >= bbox[:2] - .12 * bbox[2:])
        or not np.all(landmarks <= bbox[:2] + 1.12 * bbox[2:])
    ):
        return None
    return Observation(bbox, landmarks, score, roll)


def detector_candidates(detector, frame, panel):
    left, top, right, bottom = panel
    scale = SETTINGS["detector_upscale"]
    src = frame[top:bottom, left:right]
    scaled = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR)
    detector.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, detections = detector.detect(bgr)
    if detections is None:
        return 0, []
    good = []
    for source in detections:
        raw = source.astype(np.float64)
        raw[:14] /= scale
        raw[[0, 4, 6, 8, 10, 12]] += left
        raw[[1, 5, 7, 9, 11, 13]] += top
        observation = validate_observation(raw, panel)
        if observation is not None:
            good.append(observation)
    return len(detections), good


def link_distance(a, b, elapsed):
    normalized_move = np.linalg.norm(a.center - b.center) / min(a.height, b.height)
    scale_ratio = max(a.height, b.height) / min(a.height, b.height)
    if (
        normalized_move > SETTINGS["maximum_link_center_displacement_in_face_heights_per_frame"] * min(elapsed, 2)
        or scale_ratio > SETTINGS["maximum_link_scale_ratio"]
        or abs(a.roll - b.roll) > SETTINGS["maximum_link_roll_change_degrees"]
    ):
        return None
    return normalized_move + abs(math.log(scale_ratio)) + .15 * (elapsed - 1)


def build_tracks(candidates):
    tracks = []
    for frame_index, observed in enumerate(candidates):
        edges = []
        for track_index, track in enumerate(tracks):
            elapsed = frame_index - track.last
            if elapsed > SETTINGS["maximum_gap_frames"] + 1:
                continue
            earlier = track.frames[track.last]
            for obs_index, observation in enumerate(observed):
                distance = link_distance(earlier, observation, elapsed)
                if distance is not None:
                    edges.append((distance, track_index, obs_index))
        linked_tracks, linked_observations = set(), set()
        for _, track_index, obs_index in sorted(edges):
            if track_index not in linked_tracks and obs_index not in linked_observations:
                tracks[track_index].frames[frame_index] = observed[obs_index]
                linked_tracks.add(track_index)
                linked_observations.add(obs_index)
        for obs_index, observation in enumerate(observed):
            if obs_index not in linked_observations:
                tracks.append(Track({frame_index: observation}))
    return sorted(
        tracks, key=lambda track: (len(track.frames), sum(o.score for o in track.frames.values())),
        reverse=True,
    )


def choose_track(tracks, count):
    if not tracks:
        return None, "NO_PLAUSIBLE_TARGET_FACE"
    winner = tracks[0]
    minimum_direct = min(count, SETTINGS["minimum_continuous_track_direct_frames"])
    if (
        len(winner.frames) < max(minimum_direct, math.ceil(count * SETTINGS["minimum_track_share"]))
        or (count < 3 and any(obs.score < SETTINGS["minimum_short_track_score"] for obs in winner.frames.values()))
    ):
        return None, "INSUFFICIENT_TARGET_TRACK_SUPPORT"
    for rival in tracks[1:]:
        coexist = len(set(winner.frames).intersection(rival.frames))
        if coexist >= min(count, 3):
            return None, "AMBIGUOUS_PANEL_FACE_TRACKS"
    return winner, ""


def interpolate_track(track, candidates):
    output = dict(track.frames)
    directly_detected = sorted(track.frames)
    limit = SETTINGS["maximum_gap_frames"]
    for a, b in zip(directly_detected, directly_detected[1:]):
        if not (1 < b - a <= limit + 1) or any(candidates[i] for i in range(a + 1, b)):
            continue
        first, last = track.frames[a], track.frames[b]
        if link_distance(first, last, 1) is None:
            continue
        for i in range(a + 1, b):
            share = (i - a) / (b - a)
            mix = lambda x, y: (1 - share) * x + share * y
            output[i] = Observation(
                mix(first.bbox, last.bbox), mix(first.landmarks, last.landmarks),
                min(first.score, last.score), mix(first.roll, last.roll),
            )
    return output


def transformations(observation, size):
    x, y, width, height = observation.bbox
    center = observation.center
    rotate = cv2.getRotationMatrix2D(tuple(center), observation.roll, 1.0)
    corners = np.array([[x, y], [x+width, y], [x+width, y+height], [x, y+height]])
    upright = corners @ rotate[:, :2].T + rotate[:, 2]
    box_side = float(np.ptp(upright, axis=0).max())
    matrices = {}
    for view in ("B", "C"):
        factor = size / (box_side * SETTINGS[f"{view}_side_multiplier"])
        shift = SETTINGS[f"{view}_center_shift_in_face_heights"] * height
        transform = rotate * factor
        transform[:, 2] += size / 2 - factor * (center + [0, shift])
        points = corners @ transform[:, :2].T + transform[:, 2]
        if np.any(points < 1) or np.any(points > size - 2):
            return None
        matrices[view] = transform
    return matrices


def track_clip(raw, row, reference, detector):
    """Return a record in full-frame coordinates, without decoding or altering timing."""
    if not len(raw):
        return {"missing_reason": "NO_SAMPLEABLE_FRAMES", "frames": [], "window_count": 0}
    _, geometry_reason, panel_record = speaker_panel(raw, row, reference["panel"])
    if geometry_reason:
        return {
            "missing_reason": geometry_reason,
            "frames": [dict(frame_index=i, candidate_count=0, plausible_count=0, frame_state="invalid",
                            reason=geometry_reason) for i in range(len(raw))],
            "window_count": 0,
            **panel_record,
        }

    # Restrict detections and resampled pixels to the target actor's own side.
    left, _, right, _ = panel_record["crop_xyxy"]
    panel = (left, 0, right, raw.shape[1])
    detected = [detector_candidates(detector, frame, panel) for frame in raw]
    candidates = [items for _, items in detected]
    track, track_reason = choose_track(build_tracks(candidates), len(raw))
    repaired = interpolate_track(track, candidates) if track else {}
    size = reference["video"]["crop_size"]
    evidence = []
    for frame_index, (num_raw, eligible) in enumerate(detected):
        row_data = dict(
            frame_index=frame_index, candidate_count=num_raw, plausible_count=len(eligible),
            frame_state="invalid", panel_xyxy=list(panel), reason=track_reason or "NO_VERIFIED_TRACK_OBSERVATION",
        )
        observation = repaired.get(frame_index)
        if observation is not None:
            matrices = transformations(observation, size)
            if matrices is None:
                row_data["reason"] = "ALIGNMENT_OUTSIDE_FACE_MARGINS"
            else:
                row_data.update(
                    bbox_xywh=observation.bbox.tolist(), landmarks=observation.landmarks.tolist(),
                    B_affine=matrices["B"].tolist(), C_affine=matrices["C"].tolist(), score=observation.score,
                    roll_degrees=observation.roll,
                    frame_state="direct" if frame_index in track.frames else "interpolated", reason="",
                )
        evidence.append(row_data)
    mask = np.asarray([item["frame_state"] != "invalid" for item in evidence], dtype=bool)
    video = reference["video"]
    windows = clip_indices(len(raw), video["clip_frames"], video["clip_stride_frames"])
    eligible = sum(bool(np.all(mask[indices])) for indices in windows)
    if eligible:
        reason = ""
    else:
        reason = track_reason or "NO_ALIGNED_CONTIGUOUS_WINDOW"
    return {"missing_reason": reason, "frames": evidence, "window_count": eligible, **panel_record}


def crop_frame(raw_frame, evidence, variant, size=48):
    """Return aligned RGB pixels without borrowing from the adjacent speaker."""
    if variant not in ("B", "C") or evidence["frame_state"] == "invalid":
        raise ValueError("Expected a reliable frame and a face view")
    left, top, right, bottom = evidence["panel_xyxy"]
    matrix = np.asarray(evidence[f"{variant}_affine"], dtype=np.float64).copy()
    matrix[:, 2] += matrix[:, :2] @ np.asarray([left, top])
    rgb = cv2.warpAffine(
        raw_frame[top:bottom, left:right], matrix, (size, size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return rgb
