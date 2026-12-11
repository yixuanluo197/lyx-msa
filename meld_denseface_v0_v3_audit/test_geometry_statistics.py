"""Synthetic clock, box and cohort tests; no raw media or feature arrays."""

import numpy as np
import pytest

from .geometry_statistics import box_iou, compare_geometry, match_frames, v3_frames


def frame(i, box=(.1, .1, .2, .2)):
    return {"frame": i, "box_normalized_xywh": list(box)}


def test_greedy_clock_matching_is_one_to_one_inclusive_and_not_track_id_based():
    old = [frame(0), frame(1), frame(8)]
    new = [frame(0), frame(3), frame(28)]
    pairs = match_frames(old, new)
    assert [(p["old_index"], p["new_index"]) for p in pairs] == [(0, 0), (1, 1), (2, 2)]
    assert pairs[-1]["time_difference_seconds"] == .12
    assert not match_frames([frame(0)], [frame(4)])
    assert len(match_frames([frame(0), frame(1)], [frame(0)])) == 1
    assert match_frames([frame(1)], [frame(0)])[0]["time_difference_seconds"] == .125


def test_normalized_iou_distinguishes_extent_without_inventing_identity_truth():
    assert box_iou([.1, .1, .2, .2], [.1, .1, .2, .2]) == pytest.approx(1.)
    assert box_iou([0., 0., .1, .1], [.5, .5, .1, .1]) == 0.
    with pytest.raises(ValueError, match="boxes"):
        box_iou([0., 0., 0., .1], [.5, .5, .1, .1])


def case(split, index, frames=(0, 3), accepted=True, fallback=0):
    selected = [0] if accepted else []
    track = {"frame_boxes": [[f, 76.8, 43.2, 153.6, 86.4] for f in frames],
             "observed_frames": len(frames), "feature_frames": len(frames), "alignment_fallback_count": fallback}
    return {"split": split, "dialogue_id": index + (10 if split == "validation" else 0),
        "utterance_id": 0, "source_utterance_index": 0,
        "selected": {"combined": selected}, "tracks": [track],
        "selected_denseface_frames": [{"track": 0, "frames": list(frames)}] if accepted else []}


def fixtures():
    assets = {"rows": {}, "baseline": {}, "crops": {}}
    new = {"records": {}, "valid": {}}
    old = {}
    for split in ("train", "validation"):
        rows = [case(split, i, accepted=i in (0, 2)) for i in range(4)]
        assets["rows"][split] = rows
        assets["baseline"][split] = {"v0_valid": np.array([True, True, False, False])}
        assets["crops"][split] = {"v0": {}}
        old[split] = {}
        for i, row in enumerate(rows):
            key = row["dialogue_id"], 0, 0
            assets["crops"][split]["v0"][key] = {"start": 0, "stop": 2 if i < 2 else 0}
            if i < 2:
                old[split][key] = {"historical_geometry_verified": True, "historical_gray_count": 2,
                                   "selected_frames": [frame(0), frame(1)], "tracks": [{"selected": True}]}
        new["records"][split] = rows
        new["valid"][split] = np.array([True, False, True, False])
    return assets, new, old, {"geometry": {"maximum_time_difference_seconds": .125, "overlap_proxy_threshold": .5}}


def test_only_common_cohort_gets_box_overlap_old_new_only_remain_unavailable():
    args = fixtures()
    alignment, features = compare_geometry(*args)
    assert len(alignment) == len(features) == 8
    common = next(r for r in alignment if r["split"] == "train" and r["cohort"] == "common")
    assert common["matched_frames"] == 2 and common["geometry_comparable_cases"] == 1
    assert common["box_iou_frame_weighted_mean"] == pytest.approx(1.)
    for row in alignment:
        if row["cohort"] != "common":
            assert row["box_iou_frame_weighted_mean"] is None and row["matched_frames"] == 0
    old_only = next(r for r in alignment if r["split"] == "train" and r["cohort"] == "old_only")
    assert old_only["comparison_unavailable_reasons"] == {"V3_INVALID_NO_SELECTED_GEOMETRY": 1}


def test_unverified_historical_pixels_are_excluded_instead_of_zero_overlap():
    args = fixtures()
    args[2]["train"][(0, 0, 0)]["historical_geometry_verified"] = False
    rows, _ = compare_geometry(*args)
    common = next(r for r in rows if r["split"] == "train" and r["cohort"] == "common")
    assert common["geometry_comparable_cases"] == 0 and common["box_iou_frame_weighted_mean"] is None
    assert common["comparison_unavailable_reasons"] == {"HISTORICAL_V0_GRAY_REPLAY_UNVERIFIED": 1}


def test_frame_weighted_overlap_and_equal_utterance_overlap_have_distinct_denominators():
    assets, new, old, protocol = fixtures()
    for split in ("train", "validation"):
        new["valid"][split][1] = True
        for i, old_frames, new_frames in ((0, (0,), (0,)), (1, (0, 1, 2), (0, 3, 6))):
            updated = case(split, i, frames=new_frames)
            if i == 1:
                for box in updated["tracks"][0]["frame_boxes"]:
                    box[1:3] = [384., 216.]
            new["records"][split][i] = updated
            assets["rows"][split][i] = updated
            key = updated["dialogue_id"], 0, 0
            assets["crops"][split]["v0"][key]["stop"] = len(old_frames)
            old[split][key]["historical_gray_count"] = len(old_frames)
            old[split][key]["selected_frames"] = [frame(f) for f in old_frames]
    rows, features = compare_geometry(assets, new, old, protocol)
    row = next(r for r in rows if r["split"] == "train" and r["cohort"] == "common")
    assert row["matched_frames"] == 4
    assert row["box_iou_frame_weighted_mean"] == pytest.approx(.25)
    assert row["box_iou_utterance_mean"] == pytest.approx(.5)
    detail = next(r for r in features if r["split"] == "train" and r["cohort"] == "common")
    assert detail["frame_iou_n"] == 4 and detail["utterance_mean_iou_n"] == 2


def test_v3_frame_selection_rejects_interpolated_or_malformed_observation_indices():
    row = case("train", 0)
    assert len(v3_frames(row)) == 2
    row["selected_denseface_frames"][0]["frames"] = [0, 1]
    with pytest.raises(ValueError, match="observed-frame"):
        v3_frames(row)
