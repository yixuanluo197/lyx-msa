from hashlib import sha256
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from cmerc_behavior_indicator_screening.protocol import SEEDS

from .report import pack_parameters, publish, summarize, summarize_weights


def rows():
    for dataset in ("IEMOCAP", "MELD"):
        for cohort in ("common", "joint"):
            for seed in SEEDS:
                baseline = 0.2 + (seed - SEEDS[0]) * .01
                for method, delta in (
                    ("e0", 0), ("e1_existing_oof", -.02), ("logit_bias", -.01),
                    ("calidist_absolute", -.01), ("calidist_signed", .01),
                    ("bidirectional_shared", -.03), ("bidirectional_fusion", -.025),
                    ("bidirectional_mu_delta", -.022), ("bidirectional_mu_delta_js", -.023),
                ):
                    yield {
                        "dataset": dataset, "cohort": cohort, "severity": "primary", "seed": seed,
                        "method": method, "n_utterances": 3, "n_dialogues": 2,
                        "brier": baseline + delta, "nll": 0.6 + 2 * delta, "ece": .03,
                        "auroc": .7, "auprc": .76, "up_rate": .3, "down_rate": .5,
                        "unchanged_rate": .2, "over_gap": .01, "under_gap": .02,
                        "e0_over_bin_abs_error": .1, "e0_under_bin_abs_error": .12,
                    }


def test_same_cohort_paired_deltas_and_seed_stability():
    sample = list(rows())
    result = next(r for r in summarize(sample)
                  if r["method"] == "bidirectional_shared" and r["dataset"] == "IEMOCAP"
                  and r["cohort"] == "common")
    assert result["brier_delta_vs_e0_mean"] == pytest.approx(-.03)
    assert result["brier_delta_vs_e0_sd"] == pytest.approx(0)
    assert result["brier_better_seeds_vs_logit_bias"] == 5
    sample[1] = {**sample[1], "n_utterances": 4}
    with pytest.raises(ValueError, match="same cohort"):
        summarize(sample)


def test_weights_summarize_held_folds_before_seed_group():
    source = [
        {"dataset": "MELD", "cohort": "common", "severity": "primary", "method": "bidirectional_shared",
         "modality": "vision", "seed": seed, "fold": fold, "weight": weight}
        for seed in SEEDS
        for fold, weight in enumerate((.3, .6))
    ]
    result = next(row for row in summarize_weights(source) if row["record_type"] == "five_seed_summary")
    assert result["weight_mean"] == pytest.approx(.45)
    assert result["weight_sd_seed_means"] == pytest.approx(0)
    assert result["mean_weight_sd_within_seed"] == pytest.approx(np.std([.3, .6], ddof=1))


def test_publish_contains_only_expected_lightweight_artifacts(tmp_path):
    curves = {
        (dataset, cohort): [
            (np.array([0, 1, 1]), {"e0": np.array([.4, .7, .6]), "bidirectional_shared": np.array([.3, .8, .65])})
            for _ in SEEDS
        ]
        for dataset in ("IEMOCAP", "MELD") for cohort in ("common", "joint")
    }
    publish(tmp_path, list(rows()), [], [], [], curves, {"validation_only": True})
    manifest = json.loads((tmp_path / "DATA_SOURCE_MANIFEST.json").read_text())
    assert len(list(tmp_path.iterdir())) == 10
    assert manifest["PRIMARY_MODEL"] == "CMERC"
    for name, digest in manifest["output_sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    xml = ElementTree.parse(tmp_path / "RELIABILITY_DIAGRAM.svg")
    assert "PRIMARY_MODEL=CMERC" in " ".join(xml.getroot().itertext())
    assert "绝对值" in (tmp_path / "FINAL_REPORT.md").read_text()

def test_parameters_preserve_scalers_weights_and_fold_digests():
    row = {
        "dataset": "MELD", "cohort": "common", "severity": "primary", "fold": 3, "seed": SEEDS[0],
        "method": "bidirectional_shared", "kind": "shared", "held_dialogue_sha256": "1" * 64,
        "training_dialogues_sha256": "2" * 64, "inner_held_dialogues_sha256": ["3" * 64],
        "modalities": ["vision"], "indicators": ["js"], "feature_mean": [[.12345678901234567]],
        "feature_scale": [[.1]], "intercept": -.2, "modality_weights": [1],
        "indicator_coefficients": [-.3], "l2_penalty": .01, "equal_weight_shrink": .4,
    }
    fixed = {**row, "method": "calidist_absolute", "cohort": "condition:mild"}
    auxiliary = {**row, "cohort": "text", "severity": "auxiliary"}
    packed = pack_parameters([row, {**row, "method": "bidirectional_equal"}, fixed, auxiliary])
    assert len(packed["folds"]) == len(packed["transforms"]) == 1
    assert packed["omitted_fixed_condition_calidist_fits"] == 1
    assert packed["omitted_auxiliary_single_modality_fits"] == 1
    restored = {}
    for name, values in (("folds", packed["folds"][0]), ("variants", packed["variants"][0]),
                         ("transforms", packed["transforms"][0]), ("behavior", packed["behavior"][0])):
        restored.update(zip(packed["schema"][name], values, strict=True))
    assert all(restored[key] == value for key, value in row.items())
