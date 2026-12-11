"""Predeclared active-speaker acceptance and anonymous, leave-one-utterance-out links."""

import numpy as np


def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def summarize_scores(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("ASD must return finite per-frame logits")
    return {"mean": float(scores.mean()), "active_fraction": float(np.mean(scores > 0)),
            "minimum": float(scores.min()), "maximum": float(scores.max())}


def select(tracks, model, rules, *, combined=False):
    """Select by speaking evidence; face size never enters the ranking."""
    models = ("talknet", "light_asd") if combined else (model,)
    selected, per_shot = [], {}
    for i, track in enumerate(tracks):
        per_shot.setdefault(track["shot"], []).append((i, track))
    decisions = []
    for shot, block in sorted(per_shot.items()):
        winners = []
        for name in models:
            ranked = sorted(((i, t) for i, t in block if name in t["scores"]),
                            key=lambda item: (-item[1]["scores"][name]["mean"], item[0]))
            if not ranked:
                decisions.append({"shot": shot, "model": name, "reason": "NO_ASD_SCORE"})
                continue
            index, track = ranked[0]
            score = track["scores"][name]
            margin = score["mean"] - ranked[1][1]["scores"][name]["mean"] if len(ranked) > 1 else None
            if track.get("identity_conflict", False):
                reason = "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET"
            elif score["mean"] <= rules.get("minimum_mean_speaking_logit", 0.):
                reason = "NO_CONFIDENT_ACTIVE_SPEAKER"
            elif score["active_fraction"] < rules["minimum_active_fraction"]:
                reason = "INSUFFICIENT_ACTIVE_FRACTION"
            elif margin is not None and margin < rules["minimum_track_margin"]:
                reason = "MULTIPLE_SPEAKERS_AMBIGUOUS"
            else:
                reason = "ASD_ACTIVE_TRACK"
                winners.append(index)
            decisions.append({"shot": shot, "model": name, "track": index, "reason": reason, "margin": margin})
        if len(winners) == len(models) and len(set(winners)) == 1:
            selected.append(winners[0])
        elif combined and len(winners) == len(models):
            decisions.append({"shot": shot, "reason": "ASD_MODELS_DISAGREE"})
    if len(selected) > 1:
        # Independent shots must refer to a compatible identity before pooling.
        for i in selected:
            for j in selected:
                if i < j and cosine(tracks[i]["identity"], tracks[j]["identity"]) < rules.get("minimum_cross_shot_identity_cosine", .5):
                    return [], "CROSS_SHOT_IDENTITY_AMBIGUOUS", decisions
    if selected:
        return selected, "ASD_CONSENSUS" if combined else "ASD_ACTIVE_TRACK", decisions
    reason = decisions[-1]["reason"] if decisions else "NO_STABLE_TRACK"
    return [], reason, decisions


def anonymous_rescue(case, donors, rules):
    """Use only other utterances in this Dialogue; never build named global templates."""
    valid = [d for d in donors if d["utterance_id"] != case["utterance_id"]
             and d["dialogue_id"] == case["dialogue_id"] and d["split"] == case["split"]]
    same = [d for d in valid if d["speaker"] == case["speaker"]]
    if len({d["utterance_id"] for d in same}) < rules["minimum_distinct_other_utterances"]:
        return None, "NO_INDEPENDENT_DIALOGUE_ANCHORS"
    options = []
    for index, track in enumerate(case["tracks"]):
        if track.get("identity_conflict") or not track.get("scores"):
            continue
        if max(s["active_fraction"] for s in track["scores"].values()) < rules["minimum_either_model_active_fraction"]:
            continue
        target = float(np.mean(sorted(cosine(track["identity"], d["identity"]) for d in same)[-2:]))
        others = [cosine(track["identity"], d["identity"]) for d in valid if d["speaker"] != case["speaker"]]
        margin = target - max(others) if others else None
        if target >= rules["minimum_cosine"] and (margin is None or margin >= rules["minimum_other_speaker_margin"]):
            options.append((target, index))
    if len(options) == 1:
        return options[0][1], "ANONYMOUS_DIALOGUE_ASD_LINK"
    return None, "ANONYMOUS_LINK_AMBIGUOUS" if options else "NO_COMPATIBLE_DIALOGUE_TRACK"
