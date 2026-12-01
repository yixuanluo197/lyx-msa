"""Check frozen MELD matching against fixed raw clips and simple rejection cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit import case_key, old_cases, write_json
from matcher import MeldSpeakerMatcher, RUNTIME, evaluate, load_json, sha256_file, shot_boundaries


def face_digest(crops):
    digest = hashlib.sha256()
    for crop in crops:
        if crop.shape != (64, 64) or crop.dtype != np.uint8:
            raise ValueError("Unexpected model face input")
        digest.update(crop.tobytes())
    return digest.hexdigest() if crops else None


def verify(args):
    matcher = MeldSpeakerMatcher(args.run / "identity_templates.npz", args.sface,
                                 config_path=args.run / "frozen_matching.json")
    policy = matcher.evidence.protocol["track_verification"]
    thresholds = matcher.freeze["thresholds"]
    scene = matcher.evidence.protocol["scene_detection"]
    black = np.zeros((8, 8, 3), dtype=np.uint8)
    white = np.full_like(black, 255)
    if shot_boundaries([black, black, white, white], scene) != [2]:
        raise ValueError("Expected exactly one synthetic cut")
    if shot_boundaries([black, black], scene):
        raise ValueError("Identical frames must stay in the same shot")
    synthetic_templates = {"Alice": np.array([[1., 0.]]), "Bob": np.array([[0., 1.]])}
    for vectors, motion, sync, expected in (
        ([[0., 1.], [0., 1.]], 4., .9, "ROLE_NOT_VERIFIED"),
        ([[1., 0.], [1., 0.]], .1, .9, "INSUFFICIENT_MOUTH_ACTIVITY"),
        ([[1., 0.], [1., 0.]], 4., .01, "INSUFFICIENT_AUDIOVISUAL_SYNC"),
    ):
        track = {"shot": 0, "vectors": np.array(vectors), "track": [None, None],
                 "activity": motion, "sync": sync, "sync_pairs": 6, "lag": 0}
        chosen, _, detail = evaluate([track], synthetic_templates, "Alice", policy, thresholds)
        if chosen or detail[0]["decision"] != expected:
            raise ValueError(f"Single-track input bypassed {expected}")

    data = load_json(args.run / "matching_audit.json")
    development = {row["case"]: row["shot_boundaries"] for row in data["development_selected"]["cases"]}
    annotation_path = Path(__file__).with_name("shot_intervals.json")
    references = load_json(annotation_path)
    interval_results = {}
    for category in ("distinct_shots", "continuous_shot"):
        interval_results[category] = []
        for case, (start, stop) in references[category].items():
            cuts = [cut for cut in development[case] if start < cut <= stop]
            interval_results[category].append({"case": case, "cuts": cuts,
                                               "correct": bool(cuts) == (category == "distinct_shots")})
    if not all(r["correct"] for subset in interval_results.values() for r in subset):
        raise ValueError("Shot gate missed a pre-specified Validation boundary or continuous interval")

    annotated = old_cases()
    recorded = {row["case"]: row for split in data["historical_blind"].values() for row in split["cases"]}
    repeat = []
    for case in sorted(recorded):
        row = matcher.rows[case_key(annotated[case])]
        first, detail = matcher.selected_faces(row)
        second, repeated = matcher.selected_faces(row)
        original = recorded[case]
        hash_first = face_digest(first)
        if detail != repeated or hash_first != face_digest(second):
            raise ValueError(f"Repeat raw extraction differs for {case}")
        if original["selected_frames"] != detail["selected_relative_frame_indices"]:
            raise ValueError(f"Frozen matcher differs from held-out audit for {case}")
        repeat.append({"case": case, "video_sha256": row["video_sha256"], "accepted": bool(first),
                       "face_crop_count": len(first), "face_crop_sha256": hash_first,
                       "missing_reason": detail["missing_reason"]})
    first_case = annotated[min(annotated)]
    row = matcher.rows[case_key(first_case)]
    try:
        matcher.selected_faces({**row, "speaker": "__wrong_role__"})
    except ValueError:
        pass
    else:
        raise ValueError("Canonical speaker substitution was accepted")
    write_json(args.output, {"opencv_version": matcher.evidence.utils.cv2.__version__,
                             "numpy_version": np.__version__,
                             "role_verification_synthetic_cases": 3,
                             "synthetic_cut_cases": 2,
                             "speaker_metadata_substitution_rejected": True,
                             "validation_cut_intervals": interval_results,
                             "shot_reference_sha256": sha256_file(annotation_path),
                             "matching_audit_sha256": sha256_file(args.run / "matching_audit.json"),
                             "frozen_matching_sha256": sha256_file(args.run / "frozen_matching.json"),
                             "heldout_raw_repeat": repeat})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sface", type=Path, required=True)
    arguments = parser.parse_args()
    if not arguments.output.resolve().is_relative_to(RUNTIME.resolve()):
        parser.error("Use a new receipt path under features_reconstructed_v2/formal/speaker")
    verify(arguments)
