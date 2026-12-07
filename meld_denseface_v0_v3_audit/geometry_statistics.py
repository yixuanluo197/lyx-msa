"""Paired temporal box proxies; never infer human identity accuracy from IoU."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from meld_visual_reconstruction_v3.assets import file_sha, require, row_key

from .geometry import SPLITS, _bytes, _case_path, load_verified
from .statistics import _summary, cohort_masks


def _prefix(data, prefix):
    return {prefix + key: value for key, value in data.items()}


def v3_frames(case):
    """Recover only actual DenseFace observation frames, excluding interpolated ASD frames."""
    output = []
    selections = case.get("selected", {}).get("combined", [])
    entries = case.get("selected_denseface_frames", [])
    require([item["track"] for item in entries] == selections, "V3 DenseFace selection namespace differs")
    for item in entries:
        track = case["tracks"][item["track"]]
        boxes = track["frame_boxes"]
        require(len(boxes) == track["observed_frames"], "V3 observation count differs")
        positions = np.unique(np.linspace(0, len(boxes) - 1, min(32, len(boxes)), dtype=int))
        expected = [int(boxes[i][0]) for i in positions]
        require(item["frames"] == expected and len(expected) == track["feature_frames"],
                "V3 encoded frames are not the declared observed-frame subsample")
        lookup = {int(box[0]): box[1:] for box in boxes}
        require(len(lookup) == len(boxes), "V3 observation frame repeated within a track")
        for frame in item["frames"]:
            box = np.asarray(lookup[frame], dtype=float)
            require(box.shape == (4,) and np.isfinite(box).all() and np.all(box[2:] > 0), "Invalid V3 face box")
            output.append({"frame": frame, "time_seconds": frame / 25,
                           "box_normalized_xywh": (box / np.array([768., 432., 768., 432.])).tolist(),
                           "track": item["track"]})
    return output


def box_iou(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    require(a.shape == b.shape == (4,) and np.isfinite(a).all() and np.isfinite(b).all()
            and np.all(a[2:] > 0) and np.all(b[2:] > 0), "Invalid normalized boxes")
    size = np.maximum(0., np.minimum(a[:2] + a[2:], b[:2] + b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(size))
    return float(np.clip(intersection / float(np.prod(a[2:]) + np.prod(b[2:]) - intersection), 0., 1.))


def match_frames(old, new, maximum_seconds=.125):
    """Stable greedy one-to-one matching on exact 8-Hz/25-Hz clock differences.

    Comparing the integer numerator avoids a floating-point boundary accident at
    exactly 0.125 seconds. Detection/track identifiers do not enter the ranking.
    """
    require(np.isfinite(maximum_seconds) and maximum_seconds >= 0, "Invalid matching tolerance")
    pairs = []
    for i, left in enumerate(old):
        for j, right in enumerate(new):
            numerator = abs(int(left["frame"]) * 25 - int(right["frame"]) * 8)
            if numerator <= maximum_seconds * 200:
                pairs.append((numerator, i, j))
    selected, used_old, used_new = [], set(), set()
    for numerator, i, j in sorted(pairs):
        if i not in used_old and j not in used_new:
            selected.append({"old_index": i, "new_index": j, "time_difference_seconds": numerator / 200.,
                             "iou": box_iou(old[i]["box_normalized_xywh"], new[j]["box_normalized_xywh"])})
            used_old.add(i)
            used_new.add(j)
    return selected


def compare_geometry(assets, v3result, old_records, protocol):
    """Pure aggregation on four separate V0/V3 availability cohorts."""
    require(set(v3result["records"]) == set(v3result["valid"]) == set(old_records) == set(SPLITS),
            "Geometry inputs must explicitly be Train/Validation")
    tolerance = protocol["geometry"]["maximum_time_difference_seconds"]
    threshold = protocol["geometry"]["overlap_proxy_threshold"]
    require(tolerance == .125 and threshold == .5, "Geometry proxy protocol changed")
    alignment, feature_rows = [], []
    for split in SPLITS:
        rows, current = assets["rows"][split], v3result["records"][split]
        old_valid = np.asarray(assets["baseline"][split]["v0_valid"])
        new_valid = np.asarray(v3result["valid"][split])
        require(len(rows) == len(current), "Geometry Canonical row count differs")
        require(all(case["split"] == split and row_key(case) == row_key(row)
                    for case, row in zip(current, rows, strict=True)), "Geometry row order differs")
        for cohort, mask in cohort_masks(old_valid, new_valid).items():
            reasons = Counter()
            old_counts, new_counts, old_track_counts, new_track_counts = [], [], [], []
            all_iou, all_time, utterance_iou, utterance_time = [], [], [], []
            old_pair_denominator = new_pair_denominator = verified = compared = no_temporal_match = 0
            selected_fallback_tracks = selected_fallback_observations = 0
            for index in np.flatnonzero(mask):
                row, case = rows[index], current[index]
                key = row_key(row)
                reference = assets["crops"][split]["v0"][key]
                old_count = reference["stop"] - reference["start"]
                frames = v3_frames(case)
                require(bool(frames) == bool(new_valid[index]), "V3 technical validity and DenseFace selected frames differ")
                old_counts.append(old_count)
                new_counts.append(len(frames))
                new_track_counts.append(len(case["selected"]["combined"]))
                for item in case.get("selected_denseface_frames", []):
                    events = case["tracks"][item["track"]].get("alignment_fallback_count", 0)
                    require(type(events) is int and events >= 0, "Invalid SFace fallback observation count")
                    selected_fallback_tracks += events > 0
                    selected_fallback_observations += events
                old = old_records[split].get(key)
                if old_valid[index]:
                    require(old is not None, "Missing replay result for V0-valid geometry")
                    if not old["historical_geometry_verified"]:
                        reasons["HISTORICAL_V0_GRAY_REPLAY_UNVERIFIED"] += 1
                        continue
                    verified += 1
                    require(old["historical_gray_count"] == old_count == len(old["selected_frames"]),
                            "Verified old gray count and selected geometry disagree")
                    old_track_counts.append(sum(track["selected"] for track in old["tracks"]))
                if not old_valid[index]:
                    reasons["V0_INVALID_NO_SELECTED_GEOMETRY"] += 1
                    continue
                if not new_valid[index]:
                    reasons["V3_INVALID_NO_SELECTED_GEOMETRY"] += 1
                    continue
                compared += 1
                old_frames = old["selected_frames"]
                old_pair_denominator += len(old_frames)
                new_pair_denominator += len(frames)
                pairs = match_frames(old_frames, frames, tolerance)
                if not pairs:
                    no_temporal_match += 1
                    reasons["NO_FRAME_WITHIN_TIME_TOLERANCE"] += 1
                    continue
                values_iou = [pair["iou"] for pair in pairs]
                values_time = [pair["time_difference_seconds"] for pair in pairs]
                all_iou.extend(values_iou)
                all_time.extend(values_time)
                utterance_iou.append(float(np.mean(values_iou)))
                utterance_time.append(float(np.mean(values_time)))
            tags = {"split": split, "cohort": cohort, "left": "v0", "right": "v3",
                    "human_review_status": "PENDING_HUMAN_REVIEW"}
            shared = {**tags, "n_cases": int(mask.sum()), "v0_geometry_verified_cases": verified,
                "geometry_comparable_cases": compared, "uncomparable_cases": int(mask.sum()) - compared,
                "comparable_cases_without_time_match": no_temporal_match, "comparison_unavailable_reasons": dict(reasons),
                "maximum_time_difference_seconds": tolerance, "matched_frames": len(all_iou),
                "v0_frame_matching_denominator": old_pair_denominator,
                "v3_frame_matching_denominator": new_pair_denominator,
                "v0_unmatched_frames": old_pair_denominator - len(all_iou),
                "v3_unmatched_frames": new_pair_denominator - len(all_iou),
                "v0_frame_matched_fraction": len(all_iou) / old_pair_denominator if old_pair_denominator else None,
                "v3_frame_matched_fraction": len(all_iou) / new_pair_denominator if new_pair_denominator else None,
                "box_iou_frame_weighted_mean": float(np.mean(all_iou)) if all_iou else None,
                "box_iou_utterance_mean": float(np.mean(utterance_iou)) if utterance_iou else None,
                "matched_frame_iou_at_least_0_5_fraction": float(np.mean(np.asarray(all_iou) >= threshold)) if all_iou else None,
                "matching_rule": "Greedy one-to-one smallest absolute frame timestamp difference, stable Canonical frame indices; no track-ID equality",
                "interpretation": "Geometric overlap on nearby source times is a selection proxy, not human speaker identity accuracy; unmatched or invalid cases never receive zero IoU as an estimate"}
            alignment.append({**shared, "record_type": "geometry_alignment_summary",
                "selected_v3_tracks_with_any_sface_fallback": selected_fallback_tracks,
                "selected_v3_track_observation_sface_fallback_events": selected_fallback_observations,
                "fallback_event_scope": "All observations in selected tracks; not exact counts among at-most-32 encoded observations",
                "alignment_pixel_error_status": "not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned",
                "alignment_implementation": "V0 and V3 standard reuse frozen three-point gray64 alignment; improved may use logged SFace fallback"})
            feature_rows.append({**shared, "record_type": "selected_frame_track_comparison",
                **_prefix(_summary(old_counts), "v0_frame_count_"),
                **_prefix(_summary(new_counts), "v3_frame_count_"),
                **_prefix(_summary(old_track_counts), "v0_selected_track_count_"),
                **_prefix(_summary(new_track_counts), "v3_selected_track_count_"),
                **_prefix(_summary(all_iou), "frame_iou_"),
                **_prefix(_summary(utterance_iou), "utterance_mean_iou_"),
                **_prefix(_summary(all_time), "frame_time_difference_"),
                **_prefix(_summary(utterance_time), "utterance_mean_time_difference_")})
    return alignment, feature_rows


def geometry_tables(assets, v3result, private):
    """Read authenticated complete replay outputs and return aggregate tables/proof."""
    private = Path(private)
    records = load_verified(private, assets)
    root = private / "v0_geometry"
    receipt_path, provenance_path = root / "receipt_full.json", root / "PROVENANCE.json"
    receipt = json.loads(receipt_path.read_bytes())
    provenance = json.loads(provenance_path.read_bytes())
    require(receipt["phase"] == "full" and receipt["limit"] is None
            and receipt["provenance_sha256"] == file_sha(provenance_path), "Incomplete or mismatched V0 geometry replay receipt")
    expected = {split: int(np.sum(assets["baseline"][split]["v0_valid"])) for split in SPLITS}
    require(all(receipt["totals"][split]["replayed"] == expected[split] == len(records[split]) for split in SPLITS),
            "V0 geometry replay completeness differs")
    paths = [_case_path(private, row) for split in SPLITS for row, valid in
             zip(assets["rows"][split], assets["baseline"][split]["v0_valid"], strict=True) if valid]
    require(sha256(_bytes([file_sha(path) for path in paths])).hexdigest() == receipt["ordered_record_sha256"],
            "V0 geometry record SHA-256 inventory differs from completed receipt")
    protocol_path = Path(__file__).with_name("PROTOCOL.json")
    protocol = json.loads(protocol_path.read_bytes())
    alignment, feature_rows = compare_geometry(assets, v3result, records, protocol)
    ordered = [records[split][row_key(row)] for split in SPLITS for row, valid in
               zip(assets["rows"][split], assets["baseline"][split]["v0_valid"], strict=True) if valid]
    digest = sha256(json.dumps(ordered, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
    proof = {"status": "completed", "historical_metadata_replayed_only": True, "denseface_recomputed_for_v0": False,
        "replay_source": provenance, "receipt_sha256": file_sha(receipt_path),
        "provenance_sha256": file_sha(provenance_path), "protocol_sha256": file_sha(protocol_path),
        "ordered_private_records_digest": digest, "expected_v0_valid_by_split": expected,
        "verified_historical_geometry_by_split": {split: sum(r["historical_geometry_verified"] for r in records[split].values()) for split in SPLITS},
        "unverified_replays_excluded_from_box_comparison": True,
        "all_frame_comparisons_are_paired_within_same_utterance": True,
        "frame_iou_is_human_identity_accuracy": False,
        "source_crops_or_case_geometry_uploaded": False,
        "human_review_status": "PENDING_HUMAN_REVIEW"}
    return alignment, feature_rows, proof
