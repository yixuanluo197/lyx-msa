from pathlib import Path

import numpy as np
import pytest

from .six_weight_run import common_primary, old_artifacts, verify_baseline


def condition(utt, name, value, k=1):
    return {
        "dialogue_id": "group", "utterance_id": utt, "source_utterance_index": 0,
        "condition": name, "k": k, "role": "primary", "c0": .7, "r0": 1,
        "js": value, "drop": -value / 2, "mu": 0., "delta": .08,
    }


def test_common_primary_pools_conditions_without_counting_k_as_condition_weight():
    rows = [condition("u1", "mild", .40, 4), condition("u1", "pitch_p1", .10),
            condition("u1", "pitch_m1", .20), condition("u1", "timbre_mild", .30),
            condition("u1", "occlusion_20", .80), condition("u1", "blur_sigma2", .60),
            condition("u1", "strong", .99), condition("u1", "TAV", .99), condition("u2", "mild", .2)]
    cohort = common_primary(rows)
    assert [key[1] for key in cohort.keys] == ["u1"]
    np.testing.assert_allclose(cohort.features, [[.4, -.2, .2, -.1, .7, -.35]])
    np.testing.assert_allclose(cohort.instability, [[0., .08]])
    with pytest.raises(ValueError, match="E1 outputs"):
        common_primary([*rows, dict(rows[0], e1=.6)])
    with pytest.raises(ValueError, match="Duplicate"):
        common_primary([*rows, rows[0]])


def test_frozen_historical_reproduction_has_untouched_condition_results():
    root = Path(__file__).resolve().parents[1]
    table, fits, proof = old_artifacts(root)
    assert len(table) == 600
    assert {key[2] for key in fits} == {"calidist_signed", "calidist_absolute"}
    assert len(fits) == 810  # 12 IEMOCAP and 69 MELD common-cohort groups, each 5 Seeds and 2 variants.
    assert "PER_SEED_METRICS.csv" in proof["source_sha256"]
    assert any(row["cohort"] == "condition:TAV" and row["method"] == "calidist_signed" for row in table.values())
    first = table["MELD", 20261203, "common", "e0"]
    assert verify_baseline(first, first) == 0.
    with pytest.raises(ValueError, match="replay mismatch"):
        verify_baseline({**first, "brier": first["brier"] + .001}, first)
