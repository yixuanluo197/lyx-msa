"""Synthetic cases for denominators, frozen protection, unions and count bins."""

import json
from types import SimpleNamespace

import pytest

from .audit import POS, observe, tables
from .run import keyed


def example(dataset, words, pos, *, label=0, deps=None, unavailable=()):
    text = " ".join(words)
    index, tokens = 0, []
    for i, (word, tag) in enumerate(zip(words, pos, strict=True)):
        tokens.append(dict(idx=index, text=word, pos_=tag, dep_=(deps or {}).get(i, "ROOT"), lemma_=word,
                           is_space=word.isspace(), is_punct=not any(ch.isalnum() for ch in word), is_stop=False, tag_=""))
        index += len(word) + 1
    blocked = set(unavailable)
    aligned = SimpleNamespace(ids=[1] * len(words),
                              piece_count=lambda source, start, end: None if source[start:end] in blocked else 1)
    return observe(dataset, ("synthetic_private_dialogue", "synthetic_private_utterance", len(words)), text, label, tokens, aligned)


def test_frozen_protections_and_exclusions_are_not_relaxed_for_new_pos():
    obs = example("IEMOCAP", ["not", "very", "calm", "run", "fast", "wow", "."],
                  ["PART", "ADJ", "ADJ", "VERB", "ADV", "INTJ", "PUNCT"],
                  deps={4: "advmod"}, unavailable={"calm"})
    assert obs["raw"]["ADJ"] == 2 and obs["technical"]["ADJ"] == 0
    assert obs["exclusions"]["ADJ", "protected_degree_tokens"] == 1
    assert obs["exclusions"]["ADJ", "bpe_unaligned_tokens"] == 1
    assert obs["exclusions"]["PART", "protected_negation_tokens"] == 1
    assert obs["technical"]["ADV"] == 0  # the original all-advmod protection
    assert obs["technical"]["VERB"] == obs["technical"]["INTJ"] == 1


def test_denominator_uses_flags_even_if_pos_tag_is_not_punct():
    i = example("IEMOCAP", ["calm", "!", "run"], ["ADJ", "ADJ", "VERB"], label=None)
    m = example("MELD", ["wow"], ["INTJ"])
    data = tables([i, m])
    adj = next(r for r in data["POS_COVERAGE_SUMMARY"] if (r["dataset"], r["pos"]) == ("IEMOCAP", "ADJ"))
    assert adj["pos_token_count"] == 2
    assert adj["nonpunct_nonspace_pos_tokens"] == 1
    assert adj["nonpunct_nonspace_total_tokens"] == 2
    assert adj["token_share_nonpunct_nonspace"] == .5
    assert adj["mean_pos_tokens_per_utterance"] == 2
    assert adj["technical_eligible_tokens"] == 1
    for dataset in ("IEMOCAP", "MELD"):
        assert sum(r["token_share_nonpunct_nonspace"] for r in data["POS_COVERAGE_SUMMARY"] if r["dataset"] == dataset) == 1
    unknown = next(r for r in data["POS_BY_EMOTION"] if (r["dataset"], r["pos"], r["emotion"]) == ("IEMOCAP", "ADJ", "unknown"))
    assert unknown["utterances"] == 1 and unknown["technical_utterance_coverage"] == 1


def test_unions_count_utterances_not_tokens_and_additions_use_set_difference():
    rows = [example("IEMOCAP", ["calm"], ["ADJ"]), example("IEMOCAP", ["run", "home"], ["VERB", "NOUN"]),
            example("MELD", ["hello"], ["INTJ"])]
    data = tables(rows)
    def combo(cohort, name):
        return next(r for r in data["POS_COMBINATION_COVERAGE"] if (r["dataset"], r["cohort"], r["pos_combination"]) == ("IEMOCAP", cohort, name))
    full = combo("all_validation", "ADJ+VERB+NOUN+ADV+INTJ")
    assert full["technical_union_utterances"] == 2 and full["technical_union_coverage"] == 1
    verb = combo("all_validation", "VERB")
    assert verb["technical_union_utterances"] == verb["additional_technical_utterances_vs_adj"] == 1
    assert verb["adj_plus_combination_technical_union_utterances"] == 2
    no_adj = combo("no_pos_adj", "VERB+NOUN")
    assert no_adj["cohort_utterances"] == no_adj["technical_union_utterances"] == 1
    assert len(data["POS_COMBINATION_COVERAGE"]) == 2 * 3 * 31
    assert len(data["POS_COVERAGE_SUMMARY"]) == 2 * len(POS)
    public = json.dumps(data)
    assert "synthetic_private" not in public and '"text"' not in public and '"tokens"' not in public


def test_zero_through_five_plus_bins_preserve_actual_mean_and_all_rows():
    rows = [example("IEMOCAP", ["calm"] * 6, ["ADJ"] * 6), example("IEMOCAP", ["hello"], ["INTJ"]),
            example("MELD", ["hello"], ["INTJ"])]
    data = tables(rows)
    distribution = [r for r in data["POS_K_DISTRIBUTION"] if (r["dataset"], r["pos"], r["count_type"]) == ("IEMOCAP", "ADJ", "raw_pos")]
    assert [r["utterances"] for r in distribution] == [1, 0, 0, 0, 0, 1]
    row = next(r for r in data["POS_COVERAGE_SUMMARY"] if (r["dataset"], r["pos"]) == ("IEMOCAP", "ADJ"))
    assert row["mean_pos_tokens_per_utterance"] == 3
    assert len(data["POS_K_DISTRIBUTION"]) == 2 * len(POS) * 3 * 6


def test_bad_source_offsets_missing_characters_and_duplicate_keys_fail_closed():
    row = {"dialogue_id": "d", "utterance_id": "u", "source_utterance_index": 0}
    with pytest.raises(ValueError, match="Duplicate"):
        keyed([row, row])
    t = dict(idx=0, text="wrong", pos_="ADJ", dep_="ROOT", lemma_="wrong", is_space=False, is_punct=False)
    with pytest.raises(ValueError, match="source token"):
        observe("IEMOCAP", ("d", "u", 0), "calm", 0, [t], SimpleNamespace(ids=[], piece_count=lambda *args: 1))


def test_negation_and_degree_take_precedence_over_other_rejection_reasons():
    obs = example("MELD", ["never", "most", "x-y"], ["ADV", "ADJ", "NOUN"], unavailable={"never", "most"})
    assert obs["exclusions"]["ADV", "protected_negation_tokens"] == 1
    assert obs["exclusions"]["ADJ", "protected_degree_tokens"] == 1
    assert obs["exclusions"]["NOUN", "nonalphabetic_tokens"] == 1
    assert not obs["exclusions"]["ADJ", "bpe_unaligned_tokens"]
