from itertools import combinations
from random import Random
from types import SimpleNamespace

import pytest

from text_adjective_masking_pilot.masking import Span, create_versions, match_control


class Doc(list):
    def __init__(self, text, annotations):
        super().__init__()
        self.text = text
        cursor = 0
        for word, pos, dep in annotations:
            start = text.index(word, cursor)
            self.append(SimpleNamespace(idx=start, text=word, pos_=pos, dep_=dep, lemma_=word))
            cursor = start + len(word)


def fixture(doc, widths=None, accept=lambda _edited, _positions: True):
    widths = widths or {}
    return create_versions(
        doc, mask_token="<mask>", seed=8513,
        piece_count=lambda text, start, end: widths.get(text[start:end], 1),
        retained_masks=accept,
    )


def test_single_adjective_has_one_record_and_keeps_negation_spacing_and_punctuation():
    doc = Doc("I'm not quite happy, the news arrived!", (
        ("not", "PART", "neg"), ("quite", "ADV", "advmod"), ("happy", "ADJ", "acomp"),
        ("news", "NOUN", "nsubj"), ("arrived", "VERB", "ROOT"),
    ))
    result = fixture(doc, {"happy": 2, "news": 1, "arrived": 2})
    adjective, control = result["versions"]
    assert adjective["kinds"] == ["mild", "strong"]
    assert adjective["text"] == "I'm not quite <mask>, the news arrived!"
    assert control["text"] == "I'm not quite happy, the news <mask>!"
    assert result["pairs"][0]["piece_distance"] == 0
    assert adjective["text_sha256"] != adjective["original_text_sha256"]
    start, end = adjective["replacement_spans"][0]
    assert adjective["text"][start:end] == "<mask>"
    assert result["counts"]["mild_strong_alias"]


def test_mild_cap_deduplication_offsets_and_no_control_without_enough_words():
    raw = "Lovely muted bright pale shiny glass, dull gray."
    doc = Doc(raw, (
        ("Lovely", "ADJ", "amod"), ("muted", "ADJ", "amod"), ("bright", "ADJ", "amod"),
        ("pale", "ADJ", "amod"), ("shiny", "ADJ", "amod"), ("glass", "NOUN", "ROOT"),
        ("dull", "ADJ", "amod"), ("gray", "ADJ", "amod"),
    ))
    result = fixture(doc)
    assert result == fixture(doc)
    assert result["counts"]["mild_unique_versions"] == 5
    assert not result["counts"]["mild_strong_alias"]
    assert len(set(row["text"] for row in result["versions"])) == len(result["versions"])
    strong, = [row for row in result["versions"] if "strong" in row["kinds"]]
    assert strong["text"] == "<mask> <mask> <mask> <mask> <mask> glass, <mask> <mask>."
    assert result["pairs"][-1]["status"] == "insufficient_content_words"
    for row in result["versions"]:
        assert all(row["text"][i:j] == "<mask>" for i, j in row["replacement_spans"])


def test_protected_nonalpha_and_truncation_exclusions_are_counted_separately():
    doc = Doc("No broken-down happy late thing.", (
        ("No", "ADJ", "neg"), ("broken-down", "ADJ", "amod"), ("happy", "ADJ", "amod"),
        ("late", "ADJ", "amod"), ("thing", "NOUN", "ROOT"),
    ))
    result = fixture(doc, {"late": None}, accept=lambda edited, _positions: "thing" not in edited)
    assert result["counts"]["adjective_occurrences"] == 4
    assert result["counts"]["protected_adjectives"] == 1
    assert result["counts"]["nonalphabetic_adjectives"] == 1
    assert result["counts"]["unobservable_adjectives"] == 1
    assert result["counts"]["rejected_mask_versions"] == 1
    assert result["versions"] == []
    assert result["pairs"] == []
    assert result["counts"]["mild_unique_versions"] == 0


def test_control_matching_globally_minimizes_piece_width_distance():
    targets = [Span(0, 1, "a", "ADJ", 1), Span(2, 3, "b", "ADJ", 3), Span(4, 5, "c", "ADJ", 8)]
    candidates = [Span(i, i + 1, "z", "NOUN", n) for i, n in enumerate([1, 2, 2, 4, 5, 6, 7])]
    selected, cost = match_control(targets, candidates, Random(16))
    optimal_cost = min(sum(abs(a.pieces - b) for a, b in zip(targets, sorted(t.pieces for t in pool)))
                       for pool in combinations(candidates, 3))
    assert len({token.start for token in selected}) == 3
    assert cost == optimal_cost


def test_rejects_offsets_that_do_not_align():
    doc = Doc("happy", (("happy", "ADJ", "amod"),))
    doc[0].idx += 1
    with pytest.raises(ValueError, match="offsets"):
        fixture(doc)


def test_degree_words_and_adverbial_tokens_survive_erroneous_adj_tags():
    from text_adjective_masking_pilot.fairseq_worker import RawDoc
    from text_adjective_masking_pilot.masking import create_versions

    sentence = "very real happy."
    tags = [
        dict(idx=0, text="very", pos_="ADJ", dep_="amod", lemma_="very"),
        dict(idx=5, text="real", pos_="ADJ", dep_="advmod", lemma_="real"),
        dict(idx=10, text="happy", pos_="ADJ", dep_="ROOT", lemma_="happy"),
    ]
    request = RawDoc(sentence, tags)
    result = create_versions(request, mask_token="<mask>", seed=1, piece_count=lambda *_: 1,
                             retained_masks=lambda *_: True)
    assert result["counts"]["protected_degree_or_adverbial_tagged_adjectives"] == 2
    assert [row["text"] for row in result["versions"]] == ["very real <mask>."]
