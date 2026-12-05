"""Regression checks for cross-modal metrics and exact identity pairing."""

import numpy as np
import pytest

from analyze import concordance, identity, response, summarize_versions, unique_events


def test_same_class_and_confidence_can_hide_distribution_change():
    x = response([.6, .3, .1], [.6, .1, .3], 0, 0, 1)
    assert x["flip_rate"] == x["confidence_change"] == x["original_class_probability_drop"] == 0
    assert x["delta"] == x["mu"] == 0
    assert x["js_divergence"] > .05
    assert x["nonflip_js_ge_0p001_stable_confidence"] == 1


def test_high_confidence_flip_and_changes_have_expected_signs():
    x = response([.55, .35, .1], [.04, .95, .01], 0, 0, 1)
    assert x["flip_up_edited_conf_ge_0p8"] == 1
    assert x["mu"] == .95
    assert x["delta"] == pytest.approx(.4)
    assert x["original_class_probability_drop"] == pytest.approx(.51)
    assert x["confidence_change"] > 0
    assert x["e1_confidence_change"] > 0
    assert x["accuracy_change"] == -1


def test_delta_takes_absolute_after_averaging_signed_changes():
    x = response([.6, .3, .1], [.7, .2, .1], 0, 0, 1)
    y = response([.6, .3, .1], [.5, .35, .15], 0, 0, 1)
    u = summarize_versions([x, y])
    assert u["k"] == 2
    assert u["delta"] == pytest.approx(0.)
    assert u["clean_accuracy"] == 1


def test_concordance_is_local_to_clean_confidence_and_splits_ties():
    result = concordance([.7, .2, .4, .4, 1], [True, False, True, False, True],
                         [.41, .42, .63, .62, .95], [1, 1, 1, 1, 1], 10)
    assert result == (.75, 2, 2)
    assert concordance([1, 0], [True, False], [.2, .8], [1, 1], 10) == ("", 0, 0)
    assert concordance([0, 1], [True, False], [.99, 1.], [1, 1], 10) == (0, 1, 1)


def test_source_index_is_required_for_exact_pairing():
    base = {"dialogue_id": 22, "utterance_id": 4, "source_utterance_index": 4}
    equivalent = {"dialogue_id": "22", "utterance_id": "4", "source_utterance_index": 4}
    assert identity(base) == identity(equivalent)
    assert identity(base) != identity(dict(equivalent, source_utterance_index=5))


def test_physical_alias_is_deduplicated_without_collapsing_seeds():
    a = ("MELD", "m3net", 20261203, "text")
    u = ("1", "3", 3)
    x = response([.6, .4], [.5, .5], 0, 0, 1)
    rows = {(*a, "mild"): {u: {"same_hash": x}}, (*a, "strong"): {u: {"same_hash": x}},
            ("MELD", "m3net", 20261204, "text", "strong"): {u: {"same_hash": x}}}
    assert len(unique_events(rows)) == 2
    rows[(*a, "strong")][u]["same_hash"] = response([.6, .4], [.4, .6], 0, 0, 1)
    with pytest.raises(ValueError, match="Aliased physical edit"):
        unique_events(rows)


def test_rounded_probabilities_preserve_js_symmetry():
    p, q = [.60000002, .3, .1], [.6, .1, .30000004]
    assert np.isclose(response(p, q, 0, 0, 1)["js_divergence"],
                      response(q, p, 0, 0, 1)["js_divergence"], atol=1e-15)
