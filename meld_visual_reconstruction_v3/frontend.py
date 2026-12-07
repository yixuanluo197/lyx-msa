"""25-FPS detection/tracking and separate ASD/DenseFace crops, no model training."""

from hashlib import sha256
import ast
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import types

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import medfilt

from extractor_reconstruction_v2.formal.speaker.matcher import normalized, role_scores, shot_boundaries


def frozen_video_utilities(source):
    """Compile unchanged utility definitions, excluding unrelated ONNX/Test globals.

    The caller authenticates the complete original source first. This executes
    the exact original decode/alignment bodies, without importing its unused
    historical FER+ ONNX encoder or feature-store Test authorization helpers.
    """
    wanted = {"DecodeError", "Face", "decode", "video_frames", "align_face", "iou"}
    parsed = ast.parse(Path(source).read_text())
    body = [node for node in parsed.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    if {node.name for node in body} != wanted:
        raise ValueError("Frozen video utility definitions are incomplete")
    module = types.ModuleType("_meld_v3_pinned_video_utilities")
    module.__dict__.update(np=np, cv2=cv2, dataclass=dataclass, subprocess=subprocess)
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), module.__dict__)
    return module


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def associate(detections, cuts, cfg, utils):
    """Shot-local tracks; improved assignment uses appearance and Hungarian matching."""
    tracks = []
    for shot, (start, stop) in enumerate(zip([0, *cuts], [*cuts, len(detections)], strict=True)):
        current = []
        for index in range(start, stop):
            faces = detections[index]
            active = [(i, t) for i, t in enumerate(current) if index - t[-1]["frame"] <= cfg["maximum_gap"]]
            pairs = []
            if active and faces:
                cost = np.full((len(active), len(faces)), 1000.)
                for ai, (track_id, track) in enumerate(active):
                    before = track[-1]
                    for face_id, face in enumerate(faces):
                        overlap = utils.iou(before["box"], face["box"])
                        appearance = float(np.dot(before["appearance"], face["appearance"]))
                        if overlap >= cfg["iou_threshold"] and (not cfg["hungarian"] or appearance >= .1):
                            cost[ai, face_id] = 1 - overlap - (.15 * appearance if cfg["hungarian"] else 0.)
                if cfg["hungarian"]:
                    a, b = linear_sum_assignment(cost)
                    pairs = [(float(cost[x, y]), active[x][0], int(y)) for x, y in zip(a, b) if cost[x, y] < 100]
                else:
                    pairs = sorted((float(cost[x, y]), active[x][0], y) for x in range(len(active))
                                   for y in range(len(faces)) if cost[x, y] < 100)
            used_tracks, used_faces = set(), set()
            for _, track_id, face_id in pairs:
                if track_id not in used_tracks and face_id not in used_faces:
                    current[track_id].append(faces[face_id])
                    used_tracks.add(track_id)
                    used_faces.add(face_id)
            current.extend([f] for i, f in enumerate(faces) if i not in used_faces)
        tracks.extend({"shot": shot, "observations": track} for track in current)
    return tracks


def asd_crops(frames, observations, geometry="demo"):
    """Official TalkNet demo crop geometry; interpolate only inside an observed track.

    Short tracks use the largest available odd median kernel, up to the official
    13, rather than zero-padding a short sequence into degenerate empty boxes.
    """
    indices = np.asarray([o["frame"] for o in observations])
    times = np.arange(indices[0], indices[-1] + 1)
    boxes = np.asarray([o["box"] for o in observations])
    x, y, w, h = boxes.T
    if geometry == "ava_bbox":
        boxes = np.column_stack([np.interp(times, indices, value) for value in (x, y, w, h)])
        result = []
        height, width = frames.shape[1:3]
        for t, (left, top, bw, bh) in zip(times, boxes, strict=True):
            x1, y1 = max(0, int(left)), max(0, int(top))
            x2, y2 = min(width, int(left + bw)), min(height, int(top + bh))
            crop = frames[t, y1:y2, x1:x2]
            if not crop.size:
                raise ValueError("Empty AVA-style source rectangle")
            result.append(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (112, 112)))
        return times, np.stack(result)
    if geometry != "demo":
        raise ValueError("Unknown ASD crop geometry")
    fields = (x + w / 2, y + h / 2, np.maximum(w, h) / 2)
    kernel = min(13, len(times) if len(times) % 2 else len(times) - 1)
    cx, cy, size = [medfilt(np.interp(times, indices, field), max(kernel, 1)) for field in fields]
    result = []
    for t, mx, my, s in zip(times, cx, cy, size, strict=True):
        if s <= 1:
            raise ValueError("Degenerate ASD face box")
        border = int(s * 1.8)
        image = np.pad(frames[t], ((border, border), (border, border), (0, 0)), constant_values=110)
        mx, my = mx + border, my + border
        crop = image[int(my - s):int(my + s * 1.8), int(mx - s * 1.4):int(mx + s * 1.4)]
        if not crop.size:
            raise ValueError("Empty padded ASD crop")
        crop = cv2.resize(crop, (224, 224))
        result.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[56:168, 56:168])
    return times, np.stack(result)


class Frontend:
    def __init__(self, paths, repo, protocol):
        self.protocol = protocol
        self.video = __import__("json").loads(Path(paths["video_config"]).read_text())["video"]
        matcher = __import__("json").loads(Path(paths["matcher_protocol"]).read_text())
        self.scene = matcher["scene_detection"]
        source = Path(repo) / "extractor_reconstruction/visual/extract_visual.py"
        if file_sha(source) != matcher["pinned_video_utilities_sha256"]:
            raise ValueError("Frozen video utilities differ")
        self.utils = frozen_video_utilities(source)
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        config = __import__("json").loads(Path(paths["video_config"]).read_text())
        if file_sha(self.ffmpeg) != config["ffmpeg"]["sha256"]:
            raise ValueError("Expected frozen FFmpeg binary")
        self.detectors = {}
        for name in ("standard", "improved"):
            cfg = protocol[f"{name}_frontend"]
            self.detectors[name] = cv2.FaceDetectorYN.create(str(paths["yunet"]), "", tuple(cfg["detector_size"]), cfg["score"], .3, 100)
        self.recognizer = cv2.FaceRecognizerSF.create(str(paths["sface"]), "")
        with np.load(paths["templates"], allow_pickle=False) as f:
            self.templates = {name: f[name].copy() for name in f.files}

    def decode(self, row):
        if row["split"] not in ("train", "validation"):
            raise ValueError("Only explicit Train/Validation clips are allowed")
        if not row["video_path"]:
            return None, None, "MISSING_VIDEO"
        if file_sha(row["video_path"]) != row["video_sha256"]:
            raise ValueError("Original media SHA-256 mismatch")
        bounds = (row["media_start_seconds"], row["media_end_seconds"])
        cfg = {"width": self.protocol["decode_size"][0], "height": self.protocol["decode_size"][1], "fps": 25}
        try:
            frames = self.utils.video_frames(self.ffmpeg, row["video_path"], bounds, cfg)
            raw = self.utils.decode(self.ffmpeg, row["video_path"], bounds,
                                    ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le"])
        except self.utils.DecodeError as exc:
            return None, None, "MEDIA_DECODE_FAILURE:" + str(exc)
        audio = np.frombuffer(raw, dtype="<i2")
        if not len(frames):
            return None, None, "EMPTY_VIDEO"
        if not audio.size or np.max(np.abs(audio.astype(np.int32))) < 4:
            return frames, None, "NO_USABLE_AUDIO"
        # Retain only frames with original audio support; never create audio for
        # a missing interval. The MFCC adapter handles only its official edge pad.
        n = min(len(frames), int(np.ceil(len(audio) / 640)))
        return frames[:n], audio[:n * 640], None

    def tracks(self, frames, role, mode):
        cfg = self.protocol[f"{mode}_frontend"]
        cuts = shot_boundaries(frames, self.scene)
        sample_indices = set(range(0, len(frames), cfg["stride"]))
        for start, stop in zip([0, *cuts], [*cuts, len(frames)], strict=True):
            sample_indices.update((start, stop - 1))
        observations = [[] for _ in frames]
        failures = {"detections": 0, "alignment_failed": 0, "small_face": 0, "alignment_fallback": 0}
        dw, dh = cfg["detector_size"]
        h, w = frames.shape[1:3]
        for index in sorted(sample_indices):
            image = cv2.resize(frames[index], (dw, dh))
            _, found = self.detectors[mode].detect(image)
            if found is None:
                continue
            for detection in sorted(found, key=lambda d: tuple(d[:4])):
                failures["detections"] += 1
                if min(detection[2:4]) < cfg["minimum_face_pixels"]:
                    failures["small_face"] += 1
                    continue
                landmarks = detection.copy()
                landmarks[:14:2] *= w / dw
                landmarks[1:14:2] *= h / dh
                face = self.utils.align_face(frames[index], landmarks, index,
                                             {**self.video, "minimum_face_pixels": cfg["minimum_face_pixels"] * w / dw})
                fallback = False
                if face is None and mode == "improved":
                    try:
                        crop = self.recognizer.alignCrop(frames[index], landmarks)
                        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64))
                        appearance = cv2.resize(gray[16:36, 18:46], (8, 6)).astype(np.float32).ravel()
                        appearance -= appearance.mean()
                        appearance /= max(float(np.linalg.norm(appearance)), 1e-8)
                        face = self.utils.Face(index, landmarks[:4], gray, appearance)
                        fallback = True
                        failures["alignment_fallback"] += 1
                    except cv2.error:
                        pass
                if face is None:
                    failures["alignment_failed"] += 1
                    continue
                observations[index].append({"frame": index, "box": face.box, "gray": face.gray,
                                            "appearance": face.appearance, "landmarks": landmarks,
                                            "fallback": fallback})
        raw_tracks = associate(observations, cuts, cfg, self.utils)
        tracks = []
        diagnostics = []
        short = 0
        for raw_id, raw in enumerate(raw_tracks):
            obs = raw["observations"]
            detail = {"raw_track": raw_id, "shot": raw["shot"], "start": int(obs[0]["frame"]),
                      "stop": int(obs[-1]["frame"]) + 1, "observed_frames": len(obs)}
            if len(obs) < cfg["minimum_detections"] or obs[-1]["frame"] - obs[0]["frame"] + 1 < cfg["minimum_track_frames"]:
                short += 1
                diagnostics.append({**detail, "reason": "SHORT_OR_FRAGMENTED_TRACK"})
                continue
            try:
                times, pixels = asd_crops(frames, obs, cfg.get("asd_geometry", "demo"))
                vectors = []
                for i in np.unique(np.linspace(0, len(obs) - 1, min(5, len(obs)), dtype=int)):
                    o = obs[i]
                    crop = self.recognizer.alignCrop(frames[o["frame"]], o["landmarks"])
                    vectors.append(normalized(self.recognizer.feature(crop)))
            except (cv2.error, ValueError):
                failures["alignment_failed"] += 1
                diagnostics.append({**detail, "reason": "CROP_OR_IDENTITY_ALIGNMENT_FAILED"})
                continue
            identity = normalized(np.mean(vectors, axis=0))
            scores = {name: float(values.mean()) for name, values in role_scores(np.stack(vectors), self.templates, 2).items()}
            target = scores.get(role)
            other = max((s for name, s in scores.items() if name != role), default=-1.)
            conflict = target is not None and other >= .52 and other - target >= .12
            diagnostics.append({**detail, "usable_track": len(tracks),
                                "reason": "IDENTITY_CONFLICT" if conflict else "ASD_CANDIDATE_TRACK",
                                "target_has_template": role in self.templates})
            chosen = np.unique(np.linspace(0, len(obs) - 1, min(32, len(obs)), dtype=int))
            tracks.append({"shot": raw["shot"], "start": int(times[0]), "stop": int(times[-1]) + 1,
                           "observed_frames": len(obs), "interpolated_frames": len(times) - len(obs),
                           "identity": identity, "identity_scores": scores, "identity_conflict": conflict,
                           "target_has_template": role in self.templates,
                           "asd_pixels": pixels, "gray64": np.stack([obs[i]["gray"] for i in chosen]),
                           "frame_boxes": [[int(o["frame"]), *map(float, o["box"])] for o in obs],
                           "alignment_fallback_count": sum(o["fallback"] for o in obs), "scores": {}})
        return tracks, {"shots": len(cuts) + 1, "cut_frames": list(map(int, cuts)),
                        "decoded_frames_25fps": len(frames), "detection_frames": len(sample_indices),
                        "detected_frames": sum(bool(o) for o in observations), "raw_tracks": len(raw_tracks),
                        "short_tracks": short, "usable_tracks": len(tracks),
                        "track_diagnostics": diagnostics, **failures}
