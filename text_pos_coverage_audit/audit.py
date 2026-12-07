"""Count existing POS annotations without creating any perturbed input."""

from collections import Counter
from itertools import combinations
from types import SimpleNamespace

from text_adjective_masking_pilot.masking import protected_degree, protected_negation, spans

POS = tuple(sorted({"ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
                    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SPACE", "SYM", "VERB", "X"}))
CONTENT = ("ADJ", "VERB", "NOUN", "ADV", "INTJ")
CLASS_NAMES = {
    "IEMOCAP": ("happy", "sad", "neutral", "angry", "excited", "frustrated"),
    "MELD": ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"),
}
REASONS = ("protected_negation_tokens", "protected_degree_tokens", "nonalphabetic_tokens", "bpe_unaligned_tokens")


def observe(dataset, key, text, label, tokens, aligned):
    """Return in-memory counts; never construct mask text or a mask ID sequence."""
    items = [SimpleNamespace(**t) for t in tokens]
    previous = 0
    for t in items:
        end = t.idx + len(t.text)
        if (t.pos_ not in POS or type(t.idx) is not int or not t.text or
                not previous <= t.idx < end <= len(text) or text[t.idx:end] != t.text or
                text[previous:t.idx].strip() or type(t.is_space) is not bool or type(t.is_punct) is not bool):
            raise ValueError("Invalid frozen POS tag, offset, flag or source token coverage")
        previous = end
    if text[previous:].strip():
        raise ValueError("Frozen POS tokens omit source characters")
    # Original spans() needs an iterable document with a .text attribute.
    class Doc:
        def __init__(self):
            self.text = text
        def __iter__(self):
            return iter(items)
    eligible = spans(Doc(), set(POS), aligned.piece_count)
    eligible_keys = {(s.start, s.end) for s in eligible}
    raw = Counter(t.pos_ for t in items)
    lexical = Counter(t.pos_ for t in items if not t.is_punct and not t.is_space)
    technical = Counter(s.pos for s in eligible)
    exclusions = Counter()
    for t in items:
        if protected_negation(t):
            reason = REASONS[0]
        elif protected_degree(t):
            reason = REASONS[1]
        elif not t.text.isalpha():
            reason = REASONS[2]
        elif (t.idx, t.idx + len(t.text)) not in eligible_keys:
            reason = REASONS[3]
        else:
            continue
        exclusions[t.pos_, reason] += 1
    if any(raw[pos] != technical[pos] + sum(exclusions[pos, reason] for reason in REASONS) for pos in POS):
        raise ValueError("Technical eligibility and mutually exclusive exclusions do not partition POS tokens")
    if label is not None and not 0 <= label < len(CLASS_NAMES[dataset]):
        raise ValueError("Unexpected frozen emotion label")
    emotion = "unknown" if label is None else CLASS_NAMES[dataset][label]
    adj = [t for t in items if t.pos_ == "ADJ"]
    eligible_adj = [s for s in eligible if s.pos == "ADJ"]
    historical = {
        "empty_text": not text.strip(), "adjective_occurrences": len(adj),
        "distinct_adjective_spellings": len({t.text.casefold() for t in adj}),
        "distinct_adjective_lemmas": len({(t.lemma_ or t.text).casefold() for t in adj}),
        "protected_adjectives": exclusions["ADJ", REASONS[0]] + exclusions["ADJ", REASONS[1]],
        "protected_negation_tagged_adjectives": exclusions["ADJ", REASONS[0]],
        "protected_degree_or_adverbial_tagged_adjectives": exclusions["ADJ", REASONS[1]],
        "nonalphabetic_adjectives": exclusions["ADJ", REASONS[2]],
        "unobservable_adjectives": exclusions["ADJ", REASONS[3]],
        "eligible_adjective_occurrences": len(eligible_adj),
        "distinct_eligible_adjective_spellings": len({s.text.casefold() for s in eligible_adj}),
        "eligible_content_occurrences": sum(technical[p] for p in ("NOUN", "PROPN", "VERB")),
    }
    return {"dataset": dataset, "key": key, "emotion": emotion, "raw": raw, "lexical": lexical,
            "technical": technical, "exclusions": exclusions, "source_bpe_tokens": len(aligned.ids),
            "historical": historical}


def summarize(dataset, rows, pos):
    n = len(rows)
    denominator = sum(sum(r["lexical"].values()) for r in rows)
    raw = sum(r["raw"][pos] for r in rows)
    lexical = sum(r["lexical"][pos] for r in rows)
    technical = sum(r["technical"][pos] for r in rows)
    presence = sum(r["raw"][pos] > 0 for r in rows)
    visible = sum(r["lexical"][pos] > 0 for r in rows)
    covered = sum(r["technical"][pos] > 0 for r in rows)
    return {"dataset": dataset, "pos": pos, "utterances": n,
            "nonpunct_nonspace_total_tokens": denominator, "pos_token_count": raw,
            "nonpunct_nonspace_pos_tokens": lexical,
            "token_share_nonpunct_nonspace": lexical / denominator if denominator else None,
            "utterances_with_pos": presence, "pos_utterance_coverage": presence / n if n else None,
            "utterances_with_nonpunct_nonspace_pos": visible,
            "nonpunct_nonspace_utterance_coverage": visible / n if n else None,
            "mean_pos_tokens_per_utterance": raw / n if n else None,
            "mean_nonpunct_nonspace_pos_tokens_per_utterance": lexical / n if n else None,
            "technical_eligible_tokens": technical, "technical_eligible_utterances": covered,
            "technical_utterance_coverage": covered / n if n else None,
            "mean_technical_tokens_per_utterance": technical / n if n else None,
            **{reason: sum(r["exclusions"][pos, reason] for r in rows) for reason in REASONS},
            "formal_interference_validity": "NOT_ASSESSED", "human_review_status": "PENDING_HUMAN_REVIEW"}


def tables(observations):
    result = {name: [] for name in ("POS_COVERAGE_SUMMARY", "POS_K_DISTRIBUTION", "POS_BY_EMOTION", "POS_COMBINATION_COVERAGE")}
    for dataset in CLASS_NAMES:
        rows = [r for r in observations if r["dataset"] == dataset]
        if not rows:
            raise ValueError("Both complete Validation datasets are required")
        for pos in POS:
            result["POS_COVERAGE_SUMMARY"].append(summarize(dataset, rows, pos))
            for count_type, field in (("raw_pos", "raw"), ("nonpunct_nonspace", "lexical"), ("technical_eligible", "technical")):
                counts = Counter(min(r[field][pos], 5) for r in rows)
                for k in range(6):
                    result["POS_K_DISTRIBUTION"].append({
                        "dataset": dataset, "pos": pos, "count_type": count_type,
                        "k_bucket": str(k) if k < 5 else "5+", "utterances": counts[k],
                        "total_utterances": len(rows), "utterance_fraction": counts[k] / len(rows),
                    })
            for emotion in (*CLASS_NAMES[dataset], "unknown"):
                group = [r for r in rows if r["emotion"] == emotion]
                result["POS_BY_EMOTION"].append({**summarize(dataset, group, pos), "emotion": emotion})
        cohorts = {"all_validation": rows,
                   "no_pos_adj": [r for r in rows if r["raw"]["ADJ"] == 0],
                   "no_eligible_adj": [r for r in rows if r["technical"]["ADJ"] == 0]}
        for cohort, group in cohorts.items():
            baseline = sum(r["technical"]["ADJ"] > 0 for r in group)
            for size in range(1, len(CONTENT) + 1):
                for combo in combinations(CONTENT, size):
                    raw_union = sum(any(r["raw"][p] for p in combo) for r in group)
                    tech_union = sum(any(r["technical"][p] for p in combo) for r in group)
                    # Count additions relative to ADJ as a set difference. For a
                    # combination excluding ADJ this is not tech_union - ADJ.
                    extra = sum(not r["technical"]["ADJ"] and any(r["technical"][p] for p in combo) for r in group)
                    result["POS_COMBINATION_COVERAGE"].append({
                        "dataset": dataset, "cohort": cohort, "pos_combination": "+".join(combo),
                        "n_pos_types": size, "cohort_utterances": len(group), "total_validation_utterances": len(rows),
                        "pos_union_utterances": raw_union, "pos_union_coverage": raw_union / len(group) if group else None,
                        "technical_union_utterances": tech_union,
                        "technical_union_coverage": tech_union / len(group) if group else None,
                        "technical_union_coverage_of_all_validation": tech_union / len(rows),
                        "adj_technical_utterances_in_cohort": baseline,
                        "additional_technical_utterances_vs_adj": extra,
                        "adj_plus_combination_technical_union_utterances": baseline + extra,
                        "mean_technical_tokens_per_utterance": sum(sum(r["technical"][p] for p in combo) for r in group) / len(group) if group else None,
                        "formal_interference_validity": "NOT_ASSESSED", "human_review_status": "PENDING_HUMAN_REVIEW",
                    })
    return result
