import numpy as np
import pytest

from cmerc_behavioral_reliability_calibration.six_weight_run import Cohort
from cmerc_behavioral_reliability_calibration.test_six_weight_run import condition

from .run import METHODS, NAMES, evaluate_job, modality_cohort, signed_artifacts


def test_exact_predeclared_features_and_absolute_after_aggregation():
    assert len(METHODS) == 16
    assert all(len(indices) == 1 for name, (_, indices) in METHODS.items() if name.startswith("A_"))
    assert METHODS["D_mu_delta_absolute"][1] == (6, 8)
    assert "e1" not in NAMES and "c0" not in NAMES
    rows = [dict(condition("u1", "pitch_p1", .2), delta=-.3),
            dict(condition("u1", "pitch_m1", .4), delta=.1),
            condition("u2", "mild", .5)]
    cohort = modality_cohort(rows, "audio")
    assert len(cohort.keys) == 1
    np.testing.assert_allclose(cohort.features, [[.3, -.15]])
    assert cohort.instability[0, 1] == pytest.approx(-.1)
    assert abs(cohort.instability[0, 1]) == pytest.approx(.1)  # not mean(abs(delta))=.2
    with pytest.raises(ValueError, match="E1"):
        modality_cohort([dict(rows[0], e1=.7)], "audio")
    with pytest.raises(ValueError, match="filled with zero"):
        modality_cohort([dict(rows[0], js=np.nan)], "audio")


def test_missing_class_keeps_models_marked_without_changing_protocol():
    n = 12
    cohort = Cohort(tuple((str(i // 3), str(i), i) for i in range(n)),
                    np.full(n, .7), np.ones(n), np.full((n, 6), .1), np.full((n, 2), .1))
    metrics, folds = evaluate_job(("IEMOCAP", 20261203, "common", cohort))
    assert len(metrics) == 16 and not folds
    assert all(r["status"] == "not_estimable" and r["brier"] is None for r in metrics)


def test_reused_parameters_are_authenticated_at_base_commit():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    _, objects, _ = signed_artifacts(root, "bidirectional_calidist", ("FOLD_PARAMETERS.json",))
    assert len(objects["FOLD_PARAMETERS.json"]["folds"]) == 810
