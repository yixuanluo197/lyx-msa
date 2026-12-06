import csv
from hashlib import sha256
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from cmerc_behavior_indicator_screening.protocol import DATASETS, SEEDS

from .six_weight_report import PAPER_ORDER, fold_summarize, pack_parameters, publish


def sample_weights():
    for seed in SEEDS:
        for fold, weight, held in ((1, -.3, 3), (2, .9, 1)):
            shared = {"dataset": "IEMOCAP", "cohort": "common", "severity": "primary",
                      "modality": "text", "seed": seed, "fold": fold, "n_holdout": held,
                      "mean_abs_logit_contribution": abs(weight), "mean_logit_contribution": weight}
            yield {**shared, "record_type": "coefficient_fold",
                   "indicator": "JS", "feature": "js_text", "weight": weight}
            yield {**shared, "record_type": "modality_contribution_fold",
                   "indicator": "JS+D", "feature": "modality_total", "weight": None}


def test_fold_stability_and_held_utterance_weighting():
    rows = fold_summarize(list(sample_weights()))
    coefficient = next(r for r in rows if r["record_type"] == "coefficient_five_seed_summary")
    modality = next(r for r in rows if r["record_type"] == "modality_contribution_five_seed_summary")
    assert coefficient["weight_mean"] == pytest.approx(.3)
    assert coefficient["weight_sd_seed_means"] == 0
    assert coefficient["mean_weight_sd_within_seed"] == pytest.approx(np.std([-.3, .9], ddof=1))
    assert coefficient["weight_positive_folds"] == coefficient["weight_negative_folds"] == len(SEEDS)
    assert modality["mean_abs_logit_contribution_mean"] == pytest.approx(.45)
    assert modality["mean_logit_contribution_mean"] == pytest.approx(0)
    assert "weight_mean" not in modality


def test_parameters_only_publish_registered_features_and_no_private_keys():
    row = {"dataset": "IEMOCAP", "method": "proposed_six_weight", "intercept": .1,
           "held_dialogue": "private dialogue", "e1": .2,
           "coefficients": [1.] * 6, "feature_mean": [0.] * 6, "feature_scale": [1.] * 6}
    packed = pack_parameters([row])
    assert packed["folds"][0]["coefficients"] == row["coefficients"]
    assert len(packed["feature_order"]) == 6
    assert "held_dialogue" not in packed["folds"][0] and "e1" not in packed["folds"][0]
    assert not packed["has_second_layer_modality_weights"]
    with pytest.raises(ValueError, match="preregistered model"):
        pack_parameters([{**row, "coefficients": [1.] * 7}])


def sample_metrics():
    for dataset in DATASETS:
        for cohort in ("common", "condition:TA"):
            for seed in SEEDS:
                for method in (PAPER_ORDER if cohort == "common" else PAPER_ORDER[:4]):
                    delta = -.02 if method == "proposed_six_weight" else 0.
                    yield {"dataset": dataset, "cohort": cohort, "severity": "primary", "seed": seed,
                           "method": method, "n_utterances": 3, "n_dialogues": 2, "brier": .2 + delta,
                           "nll": .6 + delta, "ece": .03, "auroc": .8, "auprc": .7,
                           "e0_over_bin_abs_error": .03 + delta, "e0_under_bin_abs_error": .01 + abs(delta),
                           "up_rate": .3, "down_rate": .5, "unchanged_rate": .2}


def test_publication_separates_scopes_and_verifies_hashes(tmp_path):
    curves = {(dataset, "common"): [
        (np.array([0., 1., 1.]), {m: np.array([.3, .7, .8]) for m in PAPER_ORDER})
        for _ in SEEDS] for dataset in DATASETS}
    publish(tmp_path, list(sample_metrics()), [], list(sample_weights()), curves, {"validation_only": True})
    assert len(list(tmp_path.iterdir())) == 9
    manifest = json.loads((tmp_path / "DATA_SOURCE_MANIFEST.json").read_text())
    assert len(manifest["output_sha256"]) == 8
    for name, digest in manifest["output_sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    with (tmp_path / "CALIDIST_COMPARISON.csv").open() as f:
        assert {r["cohort"] for r in csv.DictReader(f)} == {"common", "condition:TA"}
    with (tmp_path / "SIX_WEIGHT_RESULTS.csv").open() as f:
        output = list(csv.DictReader(f))
    assert all(r["cohort"] == "common" for r in output)
    assert next(r for r in output if r["method"] == "proposed_six_weight")["brier_better_seeds_vs_logit_bias"] == "5"
    assert "PRIMARY_MODEL=CMERC" in " ".join(ElementTree.parse(tmp_path / "RELIABILITY_DIAGRAM.svg").getroot().itertext())
    assert "没有观察到两类误差同时下降" in (tmp_path / "E2_DESIGN_DECISION.md").read_text()
