import csv
from itertools import product
import json
import xml.etree.ElementTree as ET

import pytest

from audio_pilot.analysis import (
    BASELINE_TOLERANCE, CLASSES, CONDITIONS, MODELS, SEEDS, across_seeds, grouped_runs, read_pairs,
    run, scalar_replay, summarise_conditions, summarise_contrasts,
)


def example(dataset="IEMOCAP", model="m3net", seed=20261203, condition="pitch_p1", utterance=1):
    p = [.6, .4] + [0.] * (CLASSES[dataset] - 2)
    q = [.4, .6] + [0.] * (CLASSES[dataset] - 2)
    return {
        "role": "validation", "dataset": dataset, "model": model, "seed": seed,
        "condition": condition, **{k: CONDITIONS[condition][k] for k in ("kind", "strength", "direction", "parameter")},
        "dialogue_id": "example", "utterance_id": f"fixture-{utterance}",
        "source_utterance_index": utterance, "version_id": f"v-{condition}",
        "label": 0, "clean_probs": p, "corrupted_probs": q, "clean_e1": .7, "corrupted_e1": .65,
    }


def fixture_records(tmp_path, rows):
    file = tmp_path / "predictions.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return file


def test_independent_scalar_ties_flips_and_zero_probabilities():
    a = scalar_replay([.5, .5, 0.], [.5, .5, 0.], 0)
    assert a["flip_rate"] == 0 and a["clean_accuracy"] == 1
    assert a["js_divergence"] == 0 and a["margin_change"] == 0
    b = scalar_replay([.5, .5, 0.], [0., 1., 0.], 0)
    assert b["flip_rate"] == 1 and b["corrupted_accuracy"] == 0
    assert b["confidence_change"] == .5 and b["original_class_probability_drop"] == .5
    assert b["entropy_change"] < 0 and b["margin_change"] == 1


@pytest.mark.parametrize("fields", [{"role": "test"}, {"split": "test"}, {"clean_e1": float("nan")},
                                    {"label": True}, {"clean_probs": [.2, .2, 0, 0, 0, 0]},
                                    {"corrupted_probs": [0., 1.]}, {"condition": "pitch_m1", "kind": "timbre"},
                                    {"parameter": 2}, {"direction": "lower"}])
def test_invalid_pair_metadata_fails(tmp_path, fields):
    with pytest.raises(ValueError):
        read_pairs(fixture_records(tmp_path, [{**example(), **fields}]))


def test_duplicate_physical_draw_is_rejected(tmp_path):
    row = example()
    with pytest.raises(ValueError, match="single-draw"):
        read_pairs(fixture_records(tmp_path, [row, {**row, "version_id": "duplicate"}]))


def test_clean_baseline_tolerance_and_altered_label_rejection(tmp_path):
    row = example()
    alternate = example(condition="pitch_p2")
    shift = BASELINE_TOLERANCE / 2
    alternate["clean_probs"] = [.6 + shift, .4 - shift, 0., 0., 0., 0.]
    assert len(read_pairs(fixture_records(tmp_path, [row, alternate]))[0]) == 2
    alternate["label"] = 1
    with pytest.raises(ValueError, match="same frozen Clean"):
        read_pairs(fixture_records(tmp_path, [row, alternate]))


def test_common_cohort_and_direction_specific_contrasts(tmp_path):
    valid = [
        example(condition="pitch_p1", utterance=1),
        example(condition="pitch_p1", utterance=2),
        example(condition="pitch_p2", utterance=2),
        example(condition="pitch_m1", utterance=2),
    ]
    invalid = {**example(condition="pitch_m1", utterance=1), "valid": False}
    pairs, metadata, excluded = read_pairs(fixture_records(tmp_path, [*valid, invalid]))
    grouped = grouped_runs(pairs)
    rows = summarise_conditions(grouped, metadata)
    assert excluded == 1
    assert all(r["utterances"] == 1 for r in rows if r["cohort"] == "common_all_conditions")
    assert next(r for r in rows if r["condition"] == "pitch_p1" and r["cohort"] == "all_valid")["utterances"] == 2
    matches = summarise_contrasts(grouped, metadata)
    assert {(r["condition_left"], r["condition_right"], r["utterances"]) for r in matches} == {
        ("pitch_m1", "pitch_p1", 1), ("pitch_p1", "pitch_p2", 1),
    }


def test_frozen_roster_and_publish_only_aggregates(tmp_path):
    rows = [example(d, m, s, c) for d, m, s, c in product(CLASSES, MODELS, SEEDS, ("pitch_m1", "pitch_p1"))]
    source = fixture_records(tmp_path, rows)
    summary, _ = run(source, tmp_path / "public", require_complete=True)
    assert all(r["seed_count"] == 5 and r["utterances_per_seed"] == 1 for r in summary)
    assert len(list(csv.DictReader((tmp_path / "public/AUDIO_RESPONSE_PER_SEED.csv").open()))) == 80
    assert "fixture-1" not in (tmp_path / "public/AUDIO_PAIRED_RESPONSE.md").read_text()
    assert (tmp_path / "public/AUDIO_RESPONSE_SUMMARY.csv").read_text().find("fixture-1") == -1
    ET.parse(tmp_path / "public/AUDIO_PAIRED_RESPONSE.svg")
    truncated, _, _ = read_pairs(fixture_records(tmp_path, rows[:-1]))
    with pytest.raises(ValueError, match="rosters differ"):
        grouped_runs(truncated, complete=True)


def test_standard_deviation_across_seeds_uses_n_minus_one(tmp_path):
    rows = [example(seed=s) for s in SEEDS[:2]]
    rows[1]["corrupted_probs"] = [.7, .3, 0., 0., 0., 0.]
    pairs, conditions, _ = read_pairs(fixture_records(tmp_path, rows))
    per_seed = summarise_conditions(grouped_runs(pairs), conditions)
    summary = across_seeds(per_seed, ("dataset", "model", "cohort"))
    assert summary[0]["flip_rate_mean"] == .5
    assert summary[0]["flip_rate_seed_sd"] == pytest.approx(2 ** -.5)
