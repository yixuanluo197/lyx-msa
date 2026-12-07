"""Public aggregate analysis of technical visual acceptance, without human truth.

The denominators are the fixed Canonical Train/Validation rosters. Recovered
means newly accepted by the specified rule, never a verified target-face match.
"""

from collections import Counter
import re

import numpy as np

from .assets import GROUP_SEED, KEY_FIELDS, SPLITS, dialogue_group


METHODS = ("original", "sync010", "talknet", "light_asd", "combined")
PENDING = "PENDING_HUMAN_REVIEW"


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _bool_vector(value, n, name):
    array = np.asarray(value)
    if array.shape != (n,) or array.dtype != np.bool_:
        raise ValueError(f"Expected aligned Boolean {name}")
    return array


def _candidate(case, method):
    item = (case.get("methods") or {}).get(method)
    if not isinstance(item, dict) or not isinstance(item.get("accepted"), (bool, np.bool_)):
        return None, "METHOD_RESULT_UNAVAILABLE", "unavailable"
    accepted = bool(item["accepted"])
    reason = _category(item.get("reason") or ("TECHNICALLY_ACCEPTED" if accepted else "REJECTION_REASON_UNRECORDED"))
    route = str(item.get("route") or "unspecified")
    if not re.fullmatch(r"[A-Za-z0-9_]+", route):
        route = "other_route"
    return accepted, reason, route


def _category(reason):
    """Strip exception details/paths before exporting aggregate reason codes."""
    code = str(reason).split(":", 1)[0]
    return code if re.fullmatch(r"[A-Z][A-Z0-9_]*", code) else "OTHER_TECHNICAL_REASON"


def _masked_counts(mask, base, official, selected):
    total = int(selected.sum())
    original = base & selected
    if mask is None:
        return {"total": total, "accepted": None, "coverage": None,
                "new_vs_original": None, "lost_vs_original": None,
                "retained_original": None, "retention_rate": None,
                "original_common_mask_accepted": None, "original_common_mask_coverage": None,
                "official_zero_newly_accepted": None}
    accepted = mask & selected
    kept = accepted & base
    return {"total": total, "accepted": int(accepted.sum()), "coverage": _ratio(int(accepted.sum()), total),
            "new_vs_original": int((accepted & ~base).sum()),
            "lost_vs_original": int((original & ~mask).sum()),
            "retained_original": int(kept.sum()), "retention_rate": _ratio(int(kept.sum()), int(original.sum())),
            "original_common_mask_accepted": int((accepted & official).sum()),
            "original_common_mask_coverage": _ratio(int((accepted & official).sum()), total),
            "official_zero_newly_accepted": int((accepted & ~base & ~official).sum())}


def _numeric_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0, "minimum": None, "p10": None, "median": None, "p90": None, "maximum": None}
    q = np.quantile(values, (0., .1, .5, .9, 1.))
    return {"n": len(values), **dict(zip(("minimum", "p10", "median", "p90", "maximum"), map(float, q), strict=True))}


def _diagnostic_layers(split, cases):
    """Aggregate the recorded frontend/shot/track chain without rerunning decisions."""
    frontend_rows, score_rows, decision_rows = [], [], []
    counters = ("shots", "decoded_frames_25fps", "detection_frames", "detected_frames", "detections",
                "small_face", "alignment_failed", "alignment_fallback", "raw_tracks", "short_tracks", "usable_tracks")
    for mode in ("standard", "improved"):
        attempted = [case for case in cases if mode in (case.get("frontends") or {})]
        counts = Counter()
        reasons = Counter()
        missing_template_clips = multiple_raw_clips = multiple_usable_clips = 0
        templates_known = templates_missing = 0
        tracked_scores = {model: {"mean": [], "active_fraction": [], "identity_conflict": 0}
                          for model in ("talknet", "light_asd")}
        for case in attempted:
            front = case["frontends"][mode]
            counts.update({field: int(front.get(field, 0)) for field in counters})
            diagnostics = front.get("track_diagnostics") or []
            raw_by_shot, usable_by_shot = Counter(), Counter()
            missing_template = False
            for item in diagnostics:
                reasons[_category(item.get("reason", "REASON_UNRECORDED"))] += 1
                shot = item.get("shot")
                if shot is not None:
                    raw_by_shot[shot] += 1
                    usable_by_shot[shot] += "usable_track" in item
                if item.get("target_has_template") is True:
                    templates_known += 1
                elif item.get("target_has_template") is False:
                    templates_missing += 1
                    missing_template = True
            missing_template_clips += missing_template
            multiple_raw_clips += any(n >= 2 for n in raw_by_shot.values())
            multiple_usable_clips += any(n >= 2 for n in usable_by_shot.values())
            tracks = case.get(mode + "_tracks")
            if tracks is None:
                route = (case.get("methods") or {}).get("combined", {}).get("route")
                tracks = case.get("tracks", []) if mode == ("improved" if route == "improved" else "standard") else []
            for track in tracks:
                for model, values in tracked_scores.items():
                    score = track.get("scores", {}).get(model)
                    if not score:
                        continue
                    for field in ("mean", "active_fraction"):
                        if score.get(field) is not None:
                            values[field].append(float(score[field]))
                    values["identity_conflict"] += bool(track.get("identity_conflict"))
        frontend_rows.append({"split": split, "frontend": mode, "attempted_clips": len(attempted),
                              "total_canonical_clips": len(cases), **{field: counts[field] for field in counters},
                              "track_diagnostic_reason_counts": dict(sorted(reasons.items())),
                              "usable_tracks_with_target_template_observed": templates_known,
                              "usable_tracks_without_target_template_observed": templates_missing,
                              "clips_with_missing_target_template_track_observed": missing_template_clips,
                              "clips_with_multiple_raw_tracks_in_same_shot_proxy": multiple_raw_clips,
                              "clips_with_multiple_usable_tracks_in_same_shot_proxy": multiple_usable_clips,
                              "small_face_detection_fraction": _ratio(counts["small_face"], counts["detections"]),
                              "short_raw_track_fraction": _ratio(counts["short_tracks"], counts["raw_tracks"]),
                              "side_face_observation_status": "not_estimable_no_pose_measurement_recorded",
                              "detected_frames_definition": "Frontend field counts frames with retained aligned observations; detections counts all raw detector candidates",
                              "alignment_failed_definition": "Recorded events mix rejected per-face alignment and rejected per-track crop/identity alignment; not a single common-denominator rate",
                              "interpretation": "Recorded technical counts only. Small/alignment/short/multiple-track events are algorithmic proxies, not target visibility or identity truth. Multiple tracks can be fragments of one face."})
        for model, values in tracked_scores.items():
            score_rows.append({"split": split, "frontend": mode, "model": model,
                               "mean_speaking_logit": _numeric_summary(values["mean"]),
                               "active_fraction": _numeric_summary(values["active_fraction"]),
                               "identity_conflict_scored_tracks": values["identity_conflict"],
                               "interpretation": "Descriptive frozen model outputs; no threshold selection and no matching accuracy estimate"})
    for method in METHODS[2:]:
        by_model, margins = {}, {}
        clips_with_decisions = 0
        selected_counts = Counter()
        selected_target_scores = []
        for case in cases:
            result = (case.get("methods") or {}).get(method) or {}
            decisions = result.get("decisions") or []
            clips_with_decisions += bool(decisions)
            for decision in decisions:
                model = decision.get("model")
                model = model if model in ("talknet", "light_asd") else "joint_selection"
                by_model.setdefault(model, Counter())[_category(decision.get("reason", "REASON_UNRECORDED"))] += 1
                if decision.get("margin") is not None:
                    margins.setdefault(model, []).append(float(decision["margin"]))
            if result.get("accepted"):
                if result.get("route") == "legacy_retained":
                    selected_counts["legacy_retained_cases_excluded_from_new_track_evidence"] += 1
                    continue
                ids = (case.get("selected") or {}).get(method, [])
                tracks = case.get("tracks", []) if method == "combined" else case.get("standard_tracks", case.get("tracks", []))
                selected_counts["accepted_cases_without_selected_track_evidence"] += not bool(ids)
                for index in ids:
                    if not isinstance(index, int) or not 0 <= index < len(tracks):
                        selected_counts["invalid_selected_track_index_events"] += 1
                        continue
                    track = tracks[index]
                    selected_counts["selected_tracks"] += 1
                    selected_counts["selected_tracks_with_identity_conflict"] += bool(track.get("identity_conflict"))
                    if track.get("target_has_template") is True:
                        selected_counts["selected_tracks_with_target_template"] += 1
                    elif track.get("target_has_template") is False:
                        selected_counts["selected_tracks_without_target_template"] += 1
                    target_score = track.get("identity_scores", {}).get(case.get("speaker"))
                    if target_score is not None:
                        selected_target_scores.append(float(target_score))
        decision_rows.append({"split": split, "method": method, "clips_with_recorded_shot_decisions": clips_with_decisions,
                              "shot_decision_reason_counts": {model: dict(sorted(counts.items())) for model, counts in sorted(by_model.items())},
                              "shot_top_track_margin_distributions": {model: _numeric_summary(values) for model, values in sorted(margins.items())},
                              "selected_track_evidence_counts": dict(sorted(selected_counts.items())),
                              "selected_known_target_identity_score": _numeric_summary(selected_target_scores),
                              "interpretation": "Recorded decisions from the final attempted route. For combined, earlier failed standard-route decisions can be absent when improved-route decisions replace them; an empty-shot or cross-shot final rejection can lack a dedicated decision row."})
    return {"frontend_layers": frontend_rows, "asd_track_score_layers": score_rows,
            "selection_decision_layers": decision_rows}


def _technical(split, cases, base, masks, missing):
    available = []
    detected, usable, standard_usable, improved_usable = [], [], [], []
    decode = Counter()
    for case in cases:
        frontends = case.get("frontends") or {}
        available.append(bool(frontends))
        detected.append(any(stats.get("detected_frames", 0) > 0 or stats.get("detections", 0) > 0
                            for stats in frontends.values()))
        usable.append(any(stats.get("usable_tracks", 0) > 0 for stats in frontends.values()))
        standard_usable.append(frontends.get("standard", {}).get("usable_tracks", 0) > 0)
        improved_usable.append(frontends.get("improved", {}).get("usable_tracks", 0) > 0)
        if case.get("decode_reason"):
            decode[_category(case["decode_reason"])] += 1
    eligible = [i for i, case in enumerate(cases)
                if _candidate(case, "talknet")[0] is not None and _candidate(case, "light_asd")[0] is not None]
    agree = sum(_candidate(cases[i], "talknet")[0] == _candidate(cases[i], "light_asd")[0] for i in eligible)
    both = [i for i in eligible if _candidate(cases[i], "talknet")[0] and _candidate(cases[i], "light_asd")[0]]
    track_comparable = [i for i in both if all(name in cases[i].get("selected", {}) for name in ("talknet", "light_asd"))]
    track_agree = sum(set(cases[i]["selected"]["talknet"]) == set(cases[i]["selected"]["light_asd"])
                      for i in track_comparable)
    selected = np.asarray(usable, dtype=bool)
    output = {"split": split, "n_cases": len(cases), "frontend_observed_cases": sum(available),
              "any_face_detection_observed": sum(detected), "any_usable_track_observed": sum(usable),
              "standard_usable_track_observed": sum(standard_usable), "improved_usable_track_observed": sum(improved_usable),
              "original_failure_with_any_usable_track": int((selected & ~base).sum()),
              "missing_original_media_current_asset_count": int(missing.sum()),
              "decode_reason_counts": dict(sorted(decode.items())),
              "asd_acceptance_agreement_denominator": len(eligible), "asd_acceptance_agreement_count": agree,
              "asd_acceptance_agreement": _ratio(agree, len(eligible)),
              "asd_both_accepted": len(both), "asd_selected_track_agreement_denominator": len(track_comparable),
              "asd_selected_track_agreement_count": track_agree,
              "asd_selected_track_agreement": _ratio(track_agree, len(track_comparable)),
              "matching_accuracy_estimated": False,
              "interpretation": "Automatic agreement and retained legacy acceptance are proxies only; no human target/speaking truth",
              "candidate_envelope_interpretation": "Observed detection/tracking envelope for this frontend; not a rigorous ceiling on actual recoverability: detections can miss faces and usable tracks need not belong to the target"}
    for name in ("talknet", "light_asd", "combined"):
        mask = masks[name]
        output[name] = {"retained_original": int((mask & base).sum()) if mask is not None else None,
                        "retention_rate": _ratio(int((mask & base).sum()), int(base.sum())) if mask is not None else None,
                        "candidate_acceptance_without_current_media": int((mask & missing).sum()) if mask is not None else None,
                        "reason_counts": dict(sorted(Counter(_candidate(c, name)[1] for c in cases).items())),
                        "route_counts": dict(sorted(Counter(_candidate(c, name)[2] for c in cases).items()))}
    output.update(_diagnostic_layers(split, cases))
    return output


def _method_rows(protocol, cases_by_split, results):
    models = {"original": "Frozen V0 YuNet/SFace identity and AV synchrony matcher",
              "sync010": "Frozen V0 matcher with minimum AV correlation 0.10",
              "talknet": "TalkNet frozen pretrained active-speaker model",
              "light_asd": "Light-ASD frozen pretrained active-speaker model",
              "combined": "Two-model agreement, improved frontend, declared anonymous dialogue links and retained V0 features"}
    rows = []
    for method in METHODS:
        selected = [r for r in results if r["method"] == method]
        complete = all(row["accepted"] is not None for row in selected)
        applied = sum(row["total"] for row in selected)
        scored = 0
        if method in ("talknet", "light_asd", "combined"):
            models_required = ("talknet", "light_asd") if method == "combined" else (method,)
            for block in cases_by_split.values():
                for case in block:
                    tracks = case.get("tracks", []) if method == "combined" else case.get("standard_tracks", case.get("tracks", []))
                    scored += any(all(name in track.get("scores", {}) for name in models_required) for track in tracks)
        preprocess = ({"fps": 8, "gray_shape": [64, 64], "frozen_denseface_dimension": 342}
                      if method in ("original", "sync010") else
                      {"fps": protocol.get("fps", 25), "audio_hz": protocol.get("sample_rate", 16000),
                       "decode_size": protocol.get("decode_size"), "frozen_denseface_dimension": 342})
        rows.append({"method": method, "model": models[method],
                     "status": "completed" if complete else "not_estimable_missing_method_results",
                     "applied_clips": applied if complete else None,
                     "accepted": sum(row["accepted"] for row in selected) if complete else None,
                     "asd_scored_clips": scored if method not in ("original", "sync010") else None,
                     "preprocess": preprocess, "human_review_status": PENDING,
                     "acceptance": "Technical acceptance only; not verified matching accuracy",
                     "notes": "Authenticated existing crop policy reused; no matcher rerun" if method in ("original", "sync010")
                              else "Processed cases include decode failures; ASD scoring count requires an observed scored track"})
    return rows


def summaries(assets, records, protocol):
    """Return method, coverage, original-failure recovery, and quality aggregates."""
    if set(records) != set(SPLITS):
        raise ValueError("Require explicit Train/Validation records only")
    if protocol.get("group_seed", GROUP_SEED) != GROUP_SEED:
        raise ValueError("Protocol grouping seed differs from frozen Dialogue grouping")
    coverage, recovery, technical = [], [], []
    for split in SPLITS:
        rows, cases = assets["rows"][split], records[split]
        n = len(rows)
        if len(cases) != n or n == 0:
            raise ValueError(f"Incomplete {split} records for Canonical roster")
        base = _bool_vector(assets["baseline"][split]["v0_valid"], n, "V0 mask")
        official = _bool_vector(assets["baseline"][split]["official_valid"], n, "official mask")
        reasons = np.asarray(assets["baseline"][split]["v0_reasons"])
        if reasons.shape != (n,) or not np.array_equal(base, reasons == ""):
            raise ValueError("V0 validity and missing reasons disagree")
        groups, missing = [], []
        for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
            if row.get("split", split) != split or case.get("split", split) != split:
                raise ValueError("Record belongs to another split")
            if any(field in case and case[field] != row[field] for field in KEY_FIELDS):
                raise ValueError("Records are not in Canonical row order")
            if "original_valid" in case and case["original_valid"] != bool(base[i]):
                raise ValueError("Case legacy validity differs from frozen V0 mask")
            group = dialogue_group(split, row["dialogue_id"])
            if case.get("group", group) != group:
                raise ValueError("Case grouping differs from frozen Dialogue partition")
            groups.append(group)
            missing.append(row.get("video_path", "unknown") in ("", None) or case.get("decode_reason") == "MISSING_VIDEO")
        groups, missing = np.asarray(groups), np.asarray(missing, dtype=bool)
        sync = assets["baseline"][split].get("v2_valid")
        masks = {"original": base, "sync010": _bool_vector(sync, n, "V2 mask") if sync is not None else None}
        for method in METHODS[2:]:
            decisions = [_candidate(case, method)[0] for case in cases]
            masks[method] = np.asarray(decisions, dtype=bool) if all(d is not None for d in decisions) else None
        technical.append(_technical(split, cases, base, masks, missing))
        for method in METHODS:
            mask = masks[method]
            result = {"split": split, "method": method, **_masked_counts(mask, base, official, np.ones(n, dtype=bool)),
                      "status": "completed" if mask is not None else "not_estimable_missing_method_results",
                      "human_review_status": PENDING, "coverage_interpretation": "technical_acceptance_not_matching_accuracy"}
            for group in ("development", "confirmation"):
                result.update({f"{group}_{key}": value for key, value in
                               _masked_counts(mask, base, official, groups == group).items()})
            target = protocol.get("targets", {}).get(split)
            result["technical_quantity_target"] = target
            result["technical_quantity_target_met"] = bool(mask.sum() >= target) if mask is not None and target is not None else None
            coverage.append(result)
            for baseline_reason in sorted(set(reasons[~base].tolist())):
                failed = reasons == baseline_reason
                total = int(failed.sum())
                if mask is None:
                    recovered, remain, recovery_rate = None, None, None
                    accepted_reasons, rejected_reasons = {}, {}
                else:
                    recovered, remain = int((mask & failed).sum()), int((~mask & failed).sum())
                    recovery_rate = _ratio(recovered, total)
                    if method == "original":
                        new_reasons = reasons.tolist()
                    elif method == "sync010":
                        new_reasons = assets["baseline"][split].get("v2_reasons")
                        new_reasons = list(map(str, new_reasons)) if new_reasons is not None else ["REASON_UNRECORDED"] * n
                    else:
                        new_reasons = [_candidate(c, method)[1] for c in cases]
                    accepted_reasons = dict(sorted(Counter(new_reasons[i] or "TECHNICALLY_ACCEPTED"
                                                          for i in np.flatnonzero(mask & failed)).items()))
                    rejected_reasons = dict(sorted(Counter(new_reasons[i] or "REJECTION_REASON_UNRECORDED"
                                                          for i in np.flatnonzero(~mask & failed)).items()))
                recovery.append({"split": split, "method": method, "baseline_reason": baseline_reason,
                                 "new_reason": "ALL_TECHNICAL_OUTCOMES", "n_original_failure": total,
                                 "n_recovered": recovered, "remaining_rejected": remain, "recovery_rate": recovery_rate,
                                 "acceptance_subreasons": accepted_reasons, "rejection_subreasons": rejected_reasons,
                                 "missing_original_media_current_asset_count": int((missing & failed).sum()),
                                 "real_target_invisibility": "not_estimable_without_human_review",
                                 "real_unrecoverable_count": None, "human_review_status": PENDING,
                                 "interpretation": "Recovery means technical reacceptance. Only absent media confirms unavailable input in the current asset; ASD rejection does not establish target invisibility or intrinsic unrecoverability."})
    methods = _method_rows(protocol, records, coverage)
    automated = {"by_split": technical,
                 "matching_accuracy_status": "not_estimable", "newly_accepted_correctness_status": "not_estimable",
                 "true_target_invisibility_status": "not_estimable", "reliable_coverage_status": "not_estimable",
                 "reason": "No independent human matching/speaking annotations received",
                 "automatic_agreement_is_matching_accuracy": False}
    quality = {"annotations_received": 0, "reviewers_completed": 0, "manual_estimate": None,
               "manual_status": "not_estimable", "status": PENDING, "human_review_status": PENDING,
               "automated_diagnostics": automated, "technical_diagnostics": automated,
               "matching_accuracy": None, "newly_accepted_matching_accuracy": None,
               "true_target_invisibility": None, "reliable_coverage": None,
               "automatic_agreement_is_matching_accuracy": False}
    return methods, coverage, recovery, quality
