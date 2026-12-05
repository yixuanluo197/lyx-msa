import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from text_adjective_masking_pilot.analysis import (
    by_utterance, concordance, contrasts, load_responses, response, run, summarize_utterance,
)


def test_full_response_catches_same_top1_and_confidence_when_other_probabilities_move():
    outcome = response([.55, .38, .07], [.55, .07, .38], 0)
    assert outcome["response_category"] == "same_top1_js_change"
    assert outcome["clean"]["top1"] == outcome["corrupted"]["top1"] == 0
    assert outcome["js_divergence"] > .01
    assert outcome["original_class_probability_drop"] == outcome["confidence_change"] == 0
    assert outcome["entropy_change"] == pytest.approx(0.)
    assert outcome["margin_change"] == pytest.approx(0.)


def test_flip_records_clean_class_support_and_margin_both_directions():
    high = response([.50, .45, .05], [.39, .61, .00], 0)
    low = response([.50, .45, .05], [.32, .41, .27], 0)
    assert high["response_category"] == "flip_confidence_up"
    assert low["response_category"] == "flip_confidence_down"
    assert high["clean"]["correct"] and not high["corrupted"]["correct"]
    assert low["corrupted"]["original_class_probability"] == .32
    assert low["original_class_probability_drop"] == pytest.approx(.18)
    assert low["corrupted"]["margin"] == pytest.approx(.09)


def test_mu_delta_use_actual_k_and_absolute_difference_of_mean():
    p = [.55, .42, .03]
    rows = [
        {"key": "sample", "condition": "mild", "clean_e1": None, **response(p, q, 0)}
        for q in ([.30, .65, .05], [.46, .42, .12], [.40, .52, .08])
    ]
    summary = summarize_utterance(rows)
    assert summary["k"] == 3
    assert summary["mu"] == pytest.approx((.65 + .52) / 3)
    assert summary["delta"] == pytest.approx(abs(.55 - (.65 + .46 + .52) / 3))


def record(condition, version, paired=None, matched=None, split="validation"):
    return {
        "dataset": "IEMOCAP", "model": "M3Net", "seed": 20261203, "dialogue_id": "dialogue",
        "utterance_id": "utterance", "label": 0, "clean_probs": [.50, .30, .14, .03, .02, .01],
        "corrupted_probs": [.47, .39, .07, .03, .03, .01], "condition": condition, "version_id": version,
        "paired_version_id": paired, "matched_bpe": matched, "role": split,
        "clean_e1": .63, "corrupted_e1": .58,
    }


def jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_controls_aliases_do_not_inflate_unique_k_but_keep_exact_pairs(tmp_path):
    path = jsonl(tmp_path / "prediction.jsonl", [
        record("mild", "first"), record("mild", "second"), record("strong", "first"),
        record("random_mild", "control", "first", True),
        record("random_mild", "control", "second", False),
    ])
    responses = load_responses(path)
    summary = {row["condition"]: row for row in by_utterance(responses)}
    assert summary["mild"]["k"] == 2
    assert summary["random_mild"]["k"] == 1
    assert summary["random_mild"]["e1_confidence_change"] == pytest.approx(-.05)
    matched = {(r["comparison"], r["cohort"]): r for r in contrasts(responses) if r["metric"] == "delta"}
    assert matched["mild_minus_random", "all"]["right_valid_versions"] == 2
    assert matched["mild_minus_random", "exact_bpe"]["right_valid_versions"] == 1
    assert ("strong_minus_mild", "distinct_only") not in matched


def test_concordance_matches_same_bins_and_counts_ties_half():
    correct = [True, False, True, False]
    risk = [.05, .08, .07, .07]
    probs = [.55, .53, .76, .75]
    score, n = concordance(correct, risk, probs, within_bin=True)
    assert n == 2
    assert score == .75
    assert concordance([True], [.1], [.7], within_bin=True) == (None, 0)


def test_invalid_role_and_pair_are_rejected(tmp_path):
    path = jsonl(tmp_path / "prediction.jsonl", [record("mild", "first", split="test")])
    with pytest.raises(ValueError, match="Validation"):
        load_responses(path)
    path = jsonl(path, [record("mild", "first"), record("random_mild", "control", "missing")])
    with pytest.raises(ValueError, match="unique adjective"):
        contrasts(load_responses(path))


def test_render_never_uses_private_transcripts_or_utterance_ids(tmp_path):
    row = record("mild", "first")
    row.update({"dialogue_id": "SECRET_DIALOGUE_NAME", "transcript": "SECRET_TRANSCRIPT", "true_label_name": "SECRET_LABEL"})
    path = jsonl(tmp_path / "prediction.jsonl", [row, record("strong", "different")])
    report = tmp_path / "public"
    run(path, report, tmp_path / "local")
    for item in report.iterdir():
        assert "SECRET_" not in item.read_text()
    assert (tmp_path / "local/utterance_behavior.jsonl").is_file()
    ET.parse(report / "PILOT_INSTABILITY.svg")


def test_nonfinite_vectors_rejected_and_one_hot_stable():
    with pytest.raises(ValueError, match="Softmax"):
        response([float("nan"), 0], [.4, .6], 0)
    changed = response([1, 0], [0, 1], 0)
    assert changed["js_divergence"] == pytest.approx(np.log(2))
    assert changed["response_category"] == "flip_confidence_tied"
