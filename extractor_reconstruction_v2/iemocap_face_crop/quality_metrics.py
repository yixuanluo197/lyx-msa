"""Compare A/B/C geometry and measure face tracking coverage on Canonical caches."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.iemocap.native_3dcnn import file_sha256
from extractor_reconstruction_v2.iemocap_face_crop.prepare_caches import BASE, RUNTIME


CLASSES = ("hap", "sad", "neu", "ang", "exc", "fru")
QUANTILES = (0, 5, 25, 50, 75, 95, 100)


def read(path):
    return json.loads(path.read_bytes())


def distribution(values):
    if not len(values):
        return {}
    data = np.asarray(values)
    return {f"p{q:02d}": float(value) for q, value in zip(QUANTILES, np.percentile(data, QUANTILES))}


def image_box(entry, view, legacy_crop, size):
    x, y, width, height = entry["bbox_xywh"]
    if view == "A":
        left, top, right, bottom = legacy_crop
        rw, rh = right - left, bottom - top
        resized = [round(size * size_ / max(rw, rh)) for size_ in (rw, rh)]
        return width * resized[0] / rw, height * resized[1] / rh
    matrix = np.asarray(entry[f"{view}_affine"])
    corners = np.asarray([[x, y], [x+width, y], [x+width, y+height], [x, y+height]])
    mapped = corners @ matrix[:, :2].T + matrix[:, 2]
    return np.ptp(mapped, axis=0).tolist()


def summarize_role(cache, entries, size):
    totals, reasons, frame_failures = Counter(), Counter(), Counter()
    frame_count, usable_count, window_count, uninterrupted, uninterrupted_share = [], [], [], [], []
    direct_uninterrupted, direct_share = [], []
    bbox_native = []
    subtotals = {view: [] for view in ("A", "B", "C")}
    per_class = {}
    for item in entries:
        path = cache / item["evidence_path"]
        if file_sha256(path) != item["evidence_sha256"]:
            raise ValueError(f"Evidence SHA failure: {path}")
        records = []
        with path.open(encoding="utf-8") as fd:
            for line in fd:
                records.append(json.loads(line))
        if len(records) != item["rows"] or sum(row["offset_count"] for row in records) != item["frames"]:
            raise ValueError(f"Evidence does not preserve Canonical counts: {path}")
        for record in records:
            frames = record["frames"]
            if len(frames) != record["offset_count"]:
                raise ValueError(f"Bad frame offsets in {path}")
            flags = [frame["frame_state"] != "invalid" for frame in frames]
            detected = [frame["frame_state"] == "direct" for frame in frames]
            eligible = sum(flags)
            longest = max((sum(1 for _ in run) for flag, run in groupby(flags) if flag), default=0)
            longest_direct = max((sum(1 for _ in run) for flag, run in groupby(detected) if flag), default=0)
            reason = record["missing_reason"]
            if record["valid"] != (not reason) or record["valid"] != bool(record["window_count"]):
                raise ValueError(f"Invalid item validity or reason in {path}")
            totals.update(
                dialogues=0, utterances=1, raw_frames=len(frames), utterances_with_eligible_windows=int(record["valid"]),
                face_detector_nonempty_frames=sum(frame["candidate_count"] > 0 for frame in frames),
                face_detector_multiface_frames=sum(frame["candidate_count"] > 1 for frame in frames),
                plausible_target_candidate_frames=sum(frame["plausible_count"] > 0 for frame in frames),
                direct_aligned_frames=sum(detected), interpolated_aligned_frames=eligible-sum(detected),
                rejected_frames=len(frames)-eligible, reliable_aligned_frames=eligible,
                face_window_count=record["window_count"], longest_reliable_run_frames=longest,
                longest_direct_run_frames=longest_direct, alignment_attempts=eligible + sum(
                    frame["reason"] == "ALIGNMENT_OUTSIDE_FACE_MARGINS" for frame in frames),
                alignment_failures=sum(frame["reason"] == "ALIGNMENT_OUTSIDE_FACE_MARGINS" for frame in frames),
            )
            if reason:
                reasons[reason] += 1
            frame_failures.update(frame["reason"] for frame in frames if frame["reason"])
            frame_count.append(len(frames))
            usable_count.append(eligible)
            window_count.append(record["window_count"])
            uninterrupted.append(longest)
            direct_uninterrupted.append(longest_direct)
            if frames:
                uninterrupted_share.append(longest / len(frames))
                direct_share.append(longest_direct / len(frames))
            label = record["label"]
            emotion = CLASSES[label] if label >= 0 else "unknown"
            class_stat = per_class.setdefault(emotion, Counter())
            class_stat.update(
                utterances=1, eligible_utterances=int(record["valid"]), frames=len(frames),
                aligned_frames=eligible, windows=record["window_count"],
            )
            for frame in frames:
                if frame["frame_state"] == "invalid":
                    continue
                bbox_native.append(frame["bbox_xywh"][2:])
                for view, values in subtotals.items():
                    values.append(image_box(frame, view, record["crop_xyxy"], size))
    totals["dialogues"] = len(entries)
    if totals["utterances_with_eligible_windows"] != sum(item["valid_utterances"] for item in entries):
        raise ValueError("Unexpected surviving utterance count")
    if totals["reliable_aligned_frames"] != sum(item["valid_frames"] for item in entries):
        raise ValueError("Unexpected reliable frame count")
    shape_metrics = {}
    for view, boxes in dict(source_512x288=bbox_native, **subtotals).items():
        dimensions = np.asarray(boxes)
        shape_metrics[view] = {
            "bbox_width_px": distribution(dimensions[:, 0]),
            "bbox_height_px": distribution(dimensions[:, 1]),
            "bbox_area_px2": distribution(dimensions.prod(axis=1)),
        }
        if view != "source_512x288":
            shape_metrics[view]["bbox_area_fraction_of_input"] = distribution(dimensions.prod(axis=1) / (size * size))
    return {
        "counts": dict(totals),
        "utterance_missing_reasons": dict(reasons),
        "frame_missing_reasons": dict(frame_failures),
        "ratios": {
            "detector_frame_nonempty_over_raw": totals["face_detector_nonempty_frames"] / totals["raw_frames"],
            "reliable_aligned_over_raw_frames": totals["reliable_aligned_frames"] / totals["raw_frames"],
            "longest_reliable_window_pooled_frame_fraction": totals["longest_reliable_run_frames"] / totals["raw_frames"],
            "longest_direct_window_pooled_frame_fraction": totals["longest_direct_run_frames"] / totals["raw_frames"],
            "alignment_failures_over_attempted": totals["alignment_failures"] / max(1, totals["alignment_attempts"]),
            "usable_utterances_over_raw": totals["utterances_with_eligible_windows"] / totals["utterances"],
        },
        "per_utterance": {
            "raw_frame_count": distribution(frame_count), "reliable_aligned_frame_count": distribution(usable_count),
            "original_grid_windows_with_no_missing_frame": distribution(window_count),
            "longest_reliable_contiguous_frame_count": distribution(uninterrupted),
            "longest_direct_contiguous_frame_count": distribution(direct_uninterrupted),
            "longest_reliable_contiguous_frame_share": distribution(uninterrupted_share),
            "longest_direct_contiguous_frame_share": distribution(direct_share),
        },
        "geometric_box_projection_same_reliable_frames": shape_metrics,
        "by_emotion": {label: dict(counts) for label, counts in sorted(per_class.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=RUNTIME / "cache")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b, c = [read(args.cache / view / "receipt.json") for view in ("B", "C")]
    if b["pilot"] or c["pilot"] or b["test_used"] or c["test_used"]:
        raise ValueError("Expected complete Train/Validation caches")
    base = read(BASE / "receipt.json")
    if [(p["role"], p["dialogue_id"], p["rows"], p["frames"], p["source_video_sha256"])
            for p in b["dialogues"]] != [(p["role"], p["dialogue_id"], p["rows"], p["frames"], p["source_video_sha256"])
                                        for p in base["dialogues"]]:
        raise ValueError("Expected the previous Canonical A baseline time grid")
    if any({k: v for k, v in one.items() if k != "sha256"} != {k: v for k, v in two.items() if k != "sha256"}
           for one, two in zip(b["dialogues"], c["dialogues"], strict=True)):
        raise ValueError("B/C input quality receipts differ")
    roles = {}
    for role in ("train", "validation"):
        entries = [entry for entry in b["dialogues"] if entry["role"] == role]
        roles[role] = summarize_role(args.cache, entries, b["video"]["crop_size"])
    result = {
        "test_used": False,
        "point_projection_notes": "A/B/C face box projections use the same reliable observations; "
          "sizes are the axis-aligned box extent after the actual pixel transform.",
        "automatic_actor_identity_metric": None,
        "automatic_actor_identity_note": "Track continuity and camera side are localization proxies. "
          "Blinded manual raw-frame labels independently audit actor correctness.",
        "A_cache_sha256": file_sha256(BASE / "receipt.json"),
        "B_cache_sha256": file_sha256(args.cache / "B/receipt.json"),
        "C_cache_sha256": file_sha256(args.cache / "C/receipt.json"),
        "face_pipeline_sha256": b["face_pipeline_sha256"], "cache_code_sha256": b["implementation_sha256"],
        "detector_sha256": b["detector_sha256"], "settings": b["detector_settings"], "video": b["video"],
        "production": b.get("production"), "quality_source_sha256": file_sha256(__file__),
        "roles": roles,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
