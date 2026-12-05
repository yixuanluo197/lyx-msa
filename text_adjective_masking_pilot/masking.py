"""Generate exact-span adjective masking and same-utterance lexical controls."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from numbers import Integral
from random import Random


CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB"})
PROTECTED_NEGATION = frozenset({
    "no", "not", "n't", "never", "neither", "nor", "cannot", "non",
    "none", "nobody", "nothing", "nowhere",
})


# Protect lexical intensifiers even when the small POS model tags them as ADJ.
# General adverbial dependency is also conservatively protected.
PROTECTED_DEGREE = frozenset({
    "absolutely", "almost", "barely", "completely", "enough", "especially", "extremely",
    "fairly", "hardly", "highly", "least", "less", "more", "most", "quite", "rather",
    "really", "slightly", "so", "somewhat", "too", "totally", "truly", "very",
})


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    pos: str
    pieces: int


def text_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def protected_negation(token):
    spelling = token.text.casefold().replace("’", "'")
    return token.dep_ == "neg" or spelling in PROTECTED_NEGATION


def protected_degree(token):
    return token.dep_ == "advmod" or token.text.casefold() in PROTECTED_DEGREE


def protected(token):
    return protected_negation(token) or protected_degree(token)


def spans(doc, allowed_pos, piece_count):
    """Keep whole alphabetic words with a complete observable BPE span."""
    result = []
    for token in doc:
        if token.pos_ not in allowed_pos or protected(token) or not token.text.isalpha():
            continue
        start, end = token.idx, token.idx + len(token.text)
        if start < 0 or end > len(doc.text) or doc.text[start:end] != token.text:
            raise ValueError("POS offsets do not match the signed transcript")
        pieces = piece_count(doc.text, start, end)
        if pieces is None:
            continue
        if isinstance(pieces, bool) or not isinstance(pieces, Integral) or pieces < 1:
            raise ValueError("Expected a positive BPE width or None for an unobservable span")
        result.append(Span(start, end, token.text, token.pos_, int(pieces)))
    return result


def adjective_spans(doc, piece_count):
    return spans(doc, {"ADJ"}, piece_count)


def content_spans(doc, piece_count):
    return spans(doc, CONTENT_POS, piece_count)


def replace_spans(raw, targets, mask_token):
    """Return text and exact offset pairs of the newly inserted tokenizer masks."""
    if not mask_token or any(ch.isspace() for ch in mask_token):
        raise ValueError("The tokenizer mask symbol must be one nonempty string without whitespace")
    chunks, replacements = [], []
    cursor, output_length = 0, 0
    for target in sorted(targets, key=lambda span: span.start):
        if (not cursor <= target.start < target.end <= len(raw)
                or raw[target.start:target.end] != target.text):
            raise ValueError("Mask positions overlap or cannot be traced to the signed transcript")
        prefix = raw[cursor:target.start]
        output_length += len(prefix)
        replacements.append([output_length, output_length + len(mask_token)])
        chunks.extend((prefix, mask_token))
        output_length += len(mask_token)
        cursor = target.end
    chunks.append(raw[cursor:])
    return "".join(chunks), replacements


def match_control(targets, candidates, rng):
    """Select the equal-length subset minimizing total paired BPE width error."""
    if len(candidates) < len(targets):
        return None
    wanted = sorted(target.pieces for target in targets)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    ranked = sorted(enumerate(shuffled), key=lambda item: item[1].pieces)
    # Sorted width matching minimizes L1 assignment cost. Reject position reuse by
    # updating the matched-target count in descending order for each new candidate.
    best = [(0, 0, ())] + [None] * len(wanted)
    for rank, candidate in ranked:
        for count in range(len(wanted), 0, -1):
            previous = best[count - 1]
            if previous is None:
                continue
            error = abs(wanted[count - 1] - candidate.pieces)
            option = (previous[0] + error, previous[1] + rank, (*previous[2], rank))
            if best[count] is None or option < best[count]:
                best[count] = option
    distance, _, selected = best[-1]
    return sorted((shuffled[rank] for rank in selected), key=lambda span: span.start), distance


def create_versions(doc, *, mask_token, seed, piece_count, retained_masks, max_mild=5):
    """Return unique Mild and Strong edits alongside BPE-matched controls.

    piece_count returns the width of a fully observable source span, or None.
    retained_masks checks that every designated edit survived the model cap.
    """
    if not 1 <= max_mild <= 5:
        raise ValueError("The Pilot admits at most five Mild edits")
    raw = doc.text
    raw_adj = [token for token in doc if token.pos_ == "ADJ"]
    negatives = [token for token in raw_adj if protected_negation(token)]
    degrees = [token for token in raw_adj if not protected_negation(token) and protected_degree(token)]
    alphabetic_adj = [token for token in raw_adj if not protected(token) and token.text.isalpha()]
    adj = adjective_spans(doc, piece_count)
    controls = content_spans(doc, piece_count)
    rng = Random(seed)
    versions, pairs, by_text = [], [], {}
    raw_sha = text_hash(raw)
    rejected = set()

    def register(targets, kind):
        edited, offsets = replace_spans(raw, targets, mask_token)
        record = by_text.get(edited)
        if record is None:
            if edited in rejected or not retained_masks(edited, offsets):
                rejected.add(edited)
                return None
            record = {
                "id": f"v{len(versions) + 1:02d}",
                "text": edited,
                "kinds": [],
                "masked": [asdict(target) for target in sorted(targets, key=lambda x: x.start)],
                "replacement_spans": offsets,
                "original_text_sha256": raw_sha,
                "text_sha256": text_hash(edited),
                "word_count": len(targets),
                "piece_count": sum(target.pieces for target in targets),
            }
            by_text[edited] = record
            versions.append(record)
        if kind not in record["kinds"]:
            record["kinds"].append(kind)
        return record

    mild_order = list(adj)
    rng.shuffle(mild_order)
    mild_count = 0
    for target in mild_order:
        if register([target], "mild") is not None:
            mild_count += 1
            if mild_count >= max_mild:
                break
    strong = register(adj, "strong") if adj else None
    adjective_versions = versions.copy()
    for record in adjective_versions:
        targets = [Span(**candidate) for candidate in record["masked"]]
        matching = match_control(targets, controls, rng)
        pair = {
            "adjective_id": record["id"], "control_id": None, "kinds": record["kinds"],
            "status": "insufficient_content_words", "word_count": len(targets),
            "piece_distance": None, "piece_delta": None,
        }
        if matching is not None:
            selected, distance = matching
            control = register(selected, "matched_random")
            if control is None:
                pair["status"] = "mask_not_retained"
            else:
                pair.update({
                    "status": "matched",
                    "control_id": control["id"],
                    "piece_distance": distance,
                    "piece_delta": control["piece_count"] - record["piece_count"],
                })
        pairs.append(pair)

    return {
        "versions": versions,
        "pairs": pairs,
        "counts": {
            "empty_text": not raw.strip(),
            "adjective_occurrences": len(raw_adj),
            "distinct_adjective_spellings": len({token.text.casefold() for token in raw_adj}),
            "distinct_adjective_lemmas": len({
                (token.lemma_ or token.text).casefold() for token in raw_adj
            }),
            "protected_adjectives": len(negatives) + len(degrees),
            "protected_negation_tagged_adjectives": len(negatives),
            "protected_degree_or_adverbial_tagged_adjectives": len(degrees),
            "nonalphabetic_adjectives": len(raw_adj) - len(negatives) - len(degrees) - len(alphabetic_adj),
            "unobservable_adjectives": len(alphabetic_adj) - len(adj),
            "eligible_adjective_occurrences": len(adj),
            "distinct_eligible_adjective_spellings": len({span.text.casefold() for span in adj}),
            "eligible_content_occurrences": len(controls),
            "mild_unique_versions": mild_count,
            "strong_available": strong is not None,
            "mild_strong_alias": strong is not None and "mild" in strong["kinds"],
            "control_unique_versions": sum("matched_random" in row["kinds"] for row in versions),
            "rejected_mask_versions": len(rejected),
        },
    }
