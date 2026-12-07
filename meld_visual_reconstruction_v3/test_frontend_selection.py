"""Synthetic tracking, exact crop geometry and fail-closed identity selection."""

from pathlib import Path

import cv2
import numpy as np

from .frontend import associate, asd_crops, frozen_video_utilities
from .selection import anonymous_rescue, select, summarize_scores


def utilities():
    return frozen_video_utilities(Path(__file__).resolve().parents[1] / "extractor_reconstruction/visual/extract_visual.py")


def track(mean, active=.8, identity=(1., 0.), shot=0, conflict=False):
    return {"shot": shot, "identity": identity, "identity_conflict": conflict,
            "scores": {name: {"mean": mean, "active_fraction": active} for name in ("talknet", "light_asd")}}


RULES = {"minimum_active_fraction": .5, "minimum_track_margin": .5, "minimum_cross_shot_identity_cosine": .5}


def test_speaking_selection_and_consensus_do_not_use_face_size():
    a, b = track(2), track(-1)
    a["box"] = [0, 0, 10, 10]
    b["box"] = [0, 0, 1000, 1000]
    chosen, _, _ = select([a, b], "talknet", RULES)
    assert chosen == [0]
    chosen, _, _ = select([a, b], None, RULES, combined=True)
    assert chosen == [0]
    b["scores"]["light_asd"]["mean"] = 4
    chosen, why, _ = select([a, b], None, RULES, combined=True)
    assert not chosen and why == "ASD_MODELS_DISAGREE"


def test_identity_conflicts_ambiguity_and_cross_shot_switches_fail_closed():
    assert not select([track(2, conflict=True)], "talknet", RULES)[0]
    assert not select([track(2), track(1.8)], "talknet", RULES)[0]
    chosen, why, _ = select([track(2), track(2, identity=(0., 1.), shot=1)], "talknet", RULES)
    assert not chosen and why == "CROSS_SHOT_IDENTITY_AMBIGUOUS"
    assert summarize_scores(np.array([-1., 1.]))["active_fraction"] == .5


def test_ava_bbox_geometry_is_direct_rectangular_source_crop():
    frames = np.arange(6 * 30 * 40 * 3, dtype=np.uint8).reshape(6, 30, 40, 3)
    obs = [{"frame": i, "box": np.array([5., 7., 12., 8.])} for i in (1, 5)]
    times, crops = asd_crops(frames, obs, "ava_bbox")
    assert times.tolist() == [1, 2, 3, 4, 5] and crops.shape == (5, 112, 112)
    expected = cv2.resize(cv2.cvtColor(frames[1, 7:15, 5:17], cv2.COLOR_BGR2GRAY), (112, 112))
    np.testing.assert_array_equal(crops[0], expected)


def test_short_demo_track_has_no_zero_median_box_and_dense_frames_stay_native():
    frames = np.full((5, 30, 40, 3), 75, dtype=np.uint8)
    obs = [{"frame": i, "box": np.array([5., 7., 12., 8.])} for i in (0, 4)]
    times, crop = asd_crops(frames, obs)
    assert len(times) == 5 and crop.dtype == np.uint8
    assert crop.shape == (5, 112, 112)


def test_tracking_never_bridges_shot_cuts_and_interpolates_only_observed_endpoints():
    def face(i):
        return {"frame": i, "box": np.array([0., 0., 10., 10.]), "appearance": np.array([1., 0.])}
    frames = [[face(i)] if i in (0, 2, 3, 5) else [] for i in range(6)]
    cfg = {"maximum_gap": 5, "hungarian": True, "iou_threshold": .15}
    tracks = associate(frames, [3], cfg, utilities())
    assert len(tracks) == 2
    assert [[o["frame"] for o in t["observations"]] for t in tracks] == [[0, 2], [3, 5]]


def test_anonymous_links_require_other_utterances_in_same_dialogue_and_speaker():
    cfg = {"minimum_distinct_other_utterances": 2, "minimum_either_model_active_fraction": .3,
           "minimum_cosine": .62, "minimum_other_speaker_margin": .1}
    case = {"split": "validation", "dialogue_id": 1, "utterance_id": 10, "speaker": "anonymous",
            "tracks": [track(.1)]}
    donor = {"split": "validation", "dialogue_id": 1, "utterance_id": 10, "speaker": "anonymous", "identity": [1., 0.]}
    assert anonymous_rescue(case, [donor, {**donor, "utterance_id": 11}], cfg)[0] is None
    assert anonymous_rescue(case, [{**donor, "utterance_id": 11}, {**donor, "utterance_id": 12}], cfg)[0] == 0
    assert anonymous_rescue(case, [{**donor, "utterance_id": 11, "dialogue_id": 2}, {**donor, "utterance_id": 12}], cfg)[0] is None
