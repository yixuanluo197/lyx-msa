import json

import numpy as np
import pytest

from confidence_calibration.clean_e1 import core, experiment
from confidence_calibration.clean_e1.audit_metrics import independent, logistic_objective_gap


CONFIG = json.loads(experiment.CONFIG.read_text())


def test_right_closed_bins_and_binary_endpoints():
    boundary = np.linspace(0., 1., 16)[1]
    c = np.array([0., boundary, np.nextafter(boundary, 1.), 1.])
    r = np.array([1, 0, 1, 0])
    result = core.score_correctness(c, r)
    assert [(b["index"], b["count"]) for b in result["bins"]] == [(0, 2), (1, 1), (14, 1)]
    assert np.isfinite(result["binary_nll"])
    assert result["binary_brier"] == pytest.approx(np.mean((c - r)**2))
    for name, value in independent(r, c, 1e-15).items():
        assert result[name] == pytest.approx(value, abs=1e-14)


def test_grouped_oof_does_not_fit_the_held_dialogue():
    c = np.array([0.4, 0.9, 0.3, 0.8, 0.5, 0.7, 0.6, 0.9])
    r = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    group = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    config = CONFIG["logistic_regression"]
    q, rows = core.grouped_oof(c, r, group, config)
    changed = r.copy()
    changed[:2] = 1 - changed[:2]
    alternate_q, _ = core.grouped_oof(c, changed, group, config)
    np.testing.assert_array_equal(q[:2], alternate_q[:2])
    assert len(rows) == 4
    assert all(row["training_rows"] == 6 and row["holdout_rows"] == 2 for row in rows)
    for row in rows:
        held = group == row["dialogue_id"]
        assert logistic_objective_gap(c[~held], r[~held], row["a"], row["b"], 1.) < 1e-10


def test_single_correctness_class_fold_is_recorded_without_predictions():
    c = [0.8, 0.35, 0.4, 0.45, 0.55]
    r = [1, 0, 0, 0, 0]
    q, rows = core.grouped_oof(c, r, ["a", "b", "b", "c", "c"], CONFIG["logistic_regression"])
    assert np.isnan(q[0])
    assert np.isfinite(q[1:]).all()
    assert rows[0]["status"] == "missing_correctness_class"
    assert [row["status"] for row in rows[1:]] == ["success", "success"]


def test_portable_e1_binds_the_checkpoint_and_retains_top1_and_ranking():
    probabilities = np.array([[0.2, 0.8], [0.6, 0.4], [0.75, 0.25], [0.3, 0.7]])
    labels = np.array([1, 1, 0, 0])
    predicted, c, r = experiment.calibration_arrays({"probabilities": probabilities, "labels": labels})
    digest = "0" * 64
    seed = 20261203
    calibrators = {
        f"MELD/m3net/{seed}": {
            "dataset": "MELD", "model": "m3net", "seed": seed, "checkpoint_sha256": digest,
            "fit_status": "success", "a": -2.5, "b": 3.,
        }
    }
    bundle = {"schema": "lyx_clean_e1_logistic_v1", "fit_split": "validation", "calibrators": calibrators}
    q = experiment.apply_e1(bundle, "MELD", "m3net", seed, digest, c)
    np.testing.assert_array_equal(predicted, probabilities.argmax(axis=1))
    np.testing.assert_array_equal(r, predicted == labels)
    np.testing.assert_allclose(q, 1 / (1 + np.exp(2.5 - 3 * c)))
    raw, mapped = (core.score_correctness(x, r) for x in (c, q))
    assert (raw["auroc"], raw["auprc"]) == (mapped["auroc"], mapped["auprc"])
    with pytest.raises(ValueError, match="checkpoint"):
        experiment.apply_e1(bundle, "MELD", "m3net", seed, "1" * 64, c)


def test_test_cannot_read_sources_with_unsealed_parameters(tmp_path, monkeypatch):
    lock = {"test_arrays_opened": False, "complete_records": 20, "parameters_sha256": "invalid"}
    (tmp_path / "FIT_LOCK.json").write_text(json.dumps(lock))
    parameters = tmp_path / "parameters.json"
    parameters.write_text("{}")

    def fail(*_args):
        pytest.fail("Test prediction was opened before the fit lock was validated")

    monkeypatch.setattr(experiment.sources, "load_predictions", fail)
    with pytest.raises(ValueError, match="sealed Clean Validation"):
        experiment.evaluate_test(tmp_path, parameters, {}, {}, CONFIG)
