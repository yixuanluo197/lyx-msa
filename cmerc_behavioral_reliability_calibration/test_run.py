import numpy as np
import pytest

from .run import aggregate_behavior, collect_metrics, methods_for


def version(utterance, name, mu, k=1):
    return {
        "dialogue_id": "dialogue-a", "utterance_id": utterance, "source_utterance_index": 0,
        "condition": name, "k": k, "c0": .7, "r0": 1, "e1": .66,
        "mu": mu, "delta": .1, "js": .15, "drop": .11,
    }


def test_condition_then_modality_aggregation_and_true_k():
    rows = [version("one", name, mu, k) for name, mu, k in
            (("mild", .4, 3), ("pitch_p1", 0., 1), ("pitch_m1", .6, 1), ("occlusion_20", .2, 1))]
    rows += [version("one", cond, .1) for cond in ("TA", "TV", "AV", "TAV")]
    rows += [version("two", "mild", .2)]
    cohorts, notes = aggregate_behavior(rows, "IEMOCAP", 20261203, "primary")
    assert len(cohorts["text"].endpoints) == 2
    assert len(cohorts["common"].endpoints) == len(cohorts["joint"].endpoints) == 1
    assert np.isclose(cohorts["common"].values[0, 1, 0], .3)
    assert cohorts["joint"].channels == ("text", "audio", "visual", "joint")
    text = next(r for r in notes if r["level"] == "modality" and r["name"] == "text")
    assert text["k1_count"] == text["k_gt1_count"] == 1 and text["max_condition_k"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_behavior([*rows, rows[0]], "IEMOCAP", 20261203, "primary")


def test_fixed_e0_bin_groups_distinguish_bidirectional_calibration():
    y = np.array([1, 0, 0, 1])
    c0 = np.array([.1, .1, .9, .9])
    q = np.full(4, .5)
    data = collect_metrics(y, c0, q)
    assert data["up_rate"] == data["down_rate"] == .5
    assert data["e0_over_bin_abs_error"] == data["e0_under_bin_abs_error"] == 0
    assert data["over_gap"] == data["under_gap"] == 0


def test_joint_ablations_keep_the_same_four_channels():
    configs = {method: (kind, channels, inds) for method, kind, channels, inds in methods_for("joint", 4)}
    assert configs["bidirectional_joint"][1] == (3,)
    assert configs["bidirectional_shared"][1] == (0, 1, 2)
    for method in ("bidirectional_fusion", "bidirectional_mu_delta", "bidirectional_mu_delta_js",
                   "bidirectional_mu_delta_d"):
        assert configs[method][1] == (0, 1, 2, 3)
