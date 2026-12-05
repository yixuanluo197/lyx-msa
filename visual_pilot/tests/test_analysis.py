import csv
from itertools import product
import json
import math
import xml.etree.ElementTree as ET

import pytest

from visual_pilot.analysis import (
    CLASSES, CONDITIONS, MODELS, SEEDS, display_cohort, frozen_e1,
    grouped_runs, read_pairs, run, summarise,
)


def row(dataset="IEMOCAP", model="m3net", seed=SEEDS[0], condition="occlusion_10", utterance=1):
    p, q = [.55, .3, .15], [.55, .15, .3]
    return {
        "dataset": dataset, "model": model, "seed": seed, "split": "validation",
        "condition": condition, "version_id": condition, "dialogue_id": "private-fixture-dialogue",
        "utterance_id": f"private-fixture-{utterance}", "source_utterance_index": utterance, "label": 0,
        "clean_probs": p + [0.] * (CLASSES[dataset] - len(p)),
        "corrupted_probs": q + [0.] * (CLASSES[dataset] - len(q)),
        "clean_e1": .7, "corrupted_e1": .7,
    }


def fixture(tmp_path, records):
    path = tmp_path / "local.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_full_distribution_changes_with_unchanged_top1_and_confidence(tmp_path):
    pairs, dropped = read_pairs(fixture(tmp_path, [row()]))
    metrics = pairs[0].metrics
    assert dropped == 0
    assert metrics["flip_rate"] == metrics["confidence_change"] == metrics["accuracy_change"] == 0
    assert metrics["js_divergence"] > .001
    assert metrics["no_flip_at_least_0p001_with_stable_confidence_rate"] == 1
    assert metrics["margin_change"] == 0


@pytest.mark.parametrize("change", [{"split": "test"}, {"role": "test"}, {"label": False}, {"seed": 5},
                                   {"condition": "noise"}, {"corrupted_e1": float("inf")},
                                   {"corrupted_probs": [.5, .5]}, {"clean_probs": [.8] * 6}])
def test_invalid_records_fail_closed(tmp_path, change):
    with pytest.raises(ValueError):
        read_pairs(fixture(tmp_path, [{**row(), **change}]))


def test_single_condition_does_not_allow_a_duplicate(tmp_path):
    versions = [row(condition="blur_sigma1"), row(condition="blur_sigma1")]
    with pytest.raises(ValueError, match="Repeated"):
        read_pairs(fixture(tmp_path, versions))


def test_condition_roster_and_common_paired_denominators(tmp_path):
    cases = [
        row(condition="occlusion_10", utterance=1),
        row(condition="occlusion_10", utterance=2),
        row(condition="occlusion_20", utterance=2),
        row(condition="occlusion_30", utterance=2),
        {**row(condition="occlusion_30", utterance=1), "valid": False},
    ]
    pairs, dropped = read_pairs(fixture(tmp_path, cases))
    per_seed, contrasts, sweeps = summarise(grouped_runs(pairs))
    assert dropped == 1
    assert len(contrasts) == 3 and all(r["utterances"] == 1 for r in contrasts)
    assert {r["utterances"] for r in per_seed if r["cohort"] == "common_family"} == {1}
    assert all(r["cohort"] != "common_all_conditions" for r in per_seed)
    assert sweeps[0]["utterances"] == 1 and sweeps[0]["views"] == 3
    assert sweeps[0]["mu_sweep"] == sweeps[0]["delta_sweep"] == pytest.approx(0)


def test_frozen_e1_replay_and_checkpoint_binding(tmp_path):
    calibrators = frozen_e1()
    fit = calibrators["IEMOCAP/m3net/20261203"]
    original = row()
    calibrated = 1 / (1 + math.exp(-fit["a"] - fit["b"] * max(original["clean_probs"])))
    signed = {**original, "checkpoint_sha256": fit["checkpoint_sha256"], "clean_e1": calibrated,
              "corrupted_e1": calibrated}
    assert len(read_pairs(fixture(tmp_path, [signed]), e1=calibrators)[0]) == 1
    with pytest.raises(ValueError, match="checkpoints"):
        read_pairs(fixture(tmp_path, [{**signed, "checkpoint_sha256": "fake"}]), e1=calibrators)
    with pytest.raises(ValueError, match="does not replay"):
        read_pairs(fixture(tmp_path, [{**signed, "corrupted_e1": .25}]), e1=calibrators)


def test_five_seed_replay_publishes_aggregates_only(tmp_path):
    rows = [row(d, m, s, c) for d, m, s, c in product(CLASSES, MODELS, SEEDS, CONDITIONS)]
    source = fixture(tmp_path, rows)
    published = tmp_path / "reports"
    summary, contrast, sweeps = run(source, published, require_complete=True)
    assert len(summary) == 72 and len(contrast) == 24 and len(sweeps) == 8
    assert all(r["seed_count"] == 5 and r["utterances_per_seed"] == 1 for r in summary)
    assert set(display_cohort(summary)[1].values()) == {"common_all_conditions"}
    for file in published.iterdir():
        assert "private-fixture" not in file.read_text(encoding="utf-8")
    assert len(list(csv.DictReader((published / "VISUAL_RESPONSE_PER_SEED.csv").open()))) == 360
    softmax = list(csv.DictReader((published / "VISUAL_SOFTMAX_CLASS_SUMMARY.csv").open()))
    for dataset, model, condition in product(CLASSES, MODELS, CONDITIONS):
        cohort_rows = [r for r in softmax if (r["dataset"], r["model"], r["condition"], r["cohort"])
                       == (dataset, model, condition, "common_all_conditions")]
        assert len(cohort_rows) == CLASSES[dataset]
        assert sum(float(r["clean_probability_mean"]) for r in cohort_rows) == pytest.approx(1.)
        assert sum(float(r["corrupted_probability_mean"]) for r in cohort_rows) == pytest.approx(1.)
        assert sum(float(r["probability_change_mean"]) for r in cohort_rows) == pytest.approx(0.)
    assert "异质三视图" in (published / "VISUAL_PAIRED_RESPONSE.md").read_text()
    assert len(ET.parse(published / "VISUAL_PAIRED_RESPONSE.svg").getroot()) > 0
    bad, _ = read_pairs(fixture(tmp_path, rows[:-1]))
    with pytest.raises(ValueError, match="rosters differ"):
        grouped_runs(bad, complete=True)


def test_all_flip_reports_no_conditional_no_flip_statistics(tmp_path):
    flipped = {**row(), "corrupted_probs": [.15, .7, .15, 0., 0., 0.]}
    pairs, _ = read_pairs(fixture(tmp_path, [flipped]))
    per_seed, _, _ = summarise(grouped_runs(pairs))
    assert per_seed[0]["no_flip_utterances"] == 0
    assert per_seed[0]["no_flip_js_mean"] is None
    assert per_seed[0]["js_at_least_0p001_among_no_flip"] is None
