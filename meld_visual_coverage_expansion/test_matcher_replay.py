import numpy as np
import pytest

from meld_visual_coverage_expansion.matcher_replay import (
    ARCHIVES, STRATA, blind_select, read_arm, summarize_diagnostics,
)


def test_blind_packet_excludes_history_and_does_not_resample_dialogue():
    values = {}
    for i, group in enumerate(STRATA):
        for j in range(20):
            ident = (j + i * 20, 0, 0)
            values[ident] = (group, {"video_path": "registered", "speaker": f"role{j % 3}"})
    for j in range(12):
        values[(j, 1, 1)] = ("originally_accepted", {"video_path": "registered", "speaker": "role0"})
    rows = {ident: row for ident, (_, row) in values.items()}
    mask = {ident: arm for ident, (arm, _) in values.items()}
    result = blind_select(rows, mask, {0, 1, 20, 21, 40, 41})
    assert result == blind_select(rows, mask, {0, 1, 20, 21, 40, 41})
    assert len(result) == 36
    assert len(result) == len({key[0] for key in result})
    assert all(key[0] not in {0, 1, 20, 21, 40, 41} for key in result)
    assert all(list(result.values()).count(stratum) == 12 for stratum in STRATA)


def test_threshold_receipt_may_change_finite_sync_only(tmp_path):
    path = {arm: dict(minimum_av_correlation=0.15 if arm == "v0" else 0.10, other=1)
            for arm in ARCHIVES}
    receipt = {"chunks": [], "matcher_thresholds": {ARCHIVES[arm]: config for arm, config in path.items()}}
    assert read_arm(tmp_path, receipt, ARCHIVES["v0"], {}) == {}
    receipt["matcher_thresholds"][ARCHIVES["v2"]]["other"] = 2
    with pytest.raises(ValueError, match="threshold replay differs"):
        read_arm(tmp_path, receipt, ARCHIVES["v0"], {})


def test_new_sync_tracks_must_be_in_changed_interval():
    row = {"arms": {"v0": {"tracks": [{"decision": "INSUFFICIENT_AUDIOVISUAL_SYNC"}]},
                    "v2": {"tracks": [{"decision": "ACCEPTED", "av_sync": 0.125, "av_lag_frames": -1}]}}}
    counts = summarize_diagnostics({(10, 1, 1): row}, {(10, 1, 1)}, set())
    assert counts["added_selected_tracks"] == 1
    assert counts["added_track_lag_frames"] == {-1: 1}
    assert counts["added_track_min_sync"] == 0.125
    row["arms"]["v2"]["tracks"][0]["av_sync"] = np.nextafter(0.15, 1.0)
    with pytest.raises(ValueError, match="outside the threshold"):
        summarize_diagnostics({(10, 1, 1): row}, {(10, 1, 1)}, set())
