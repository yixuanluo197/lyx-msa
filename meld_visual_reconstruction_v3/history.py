"""Authenticate and reuse a selected 81-case historical Validation matcher audit.

These archived cases are enriched for V2 gains, changed incumbent crops and
blind-review controls. Their track statistics are never a population estimate.
No matcher, video decoder, model or additional split is opened by this module.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .assets import KEY_FIELDS, row_key


BASE = "0a910b3ccb4c1358e8f440e14aaedd1e7ed8decf"
PUBLIC_MANIFEST = "reports/meld_visual_coverage_expansion/DATA_SOURCE_MANIFEST.json"
PRIVATE_ROOT = "formal_modality_interference/local/meld_visual_coverage_expansion/matcher"
RECEIPT_SHA = "5b475727888c6e1ec28860fb2c44717dd30cd8d09bfb3ce6ce0be2ff702739d2"
DETAILS_SHA = "ced45e22a97b31d2a673aab44b27bc043e0f0a335655fd787ca83ce482361f2b"
EXPECTED_CASES, EXPECTED_POPULATION = 81, 1109
TRACK_FIELDS = ("track", "shot", "frames", "expected_role", "nearest_role", "target_cosine",
                "target_margin", "identity_agreement", "mouth_activity", "av_sync", "av_sync_pairs",
                "av_lag_frames", "decision")
FRONTEND_FIELDS = ("frames", "checked", "detected", "aligned", "cuts", "tracks")
LIMITATION = ("Selected historical Validation diagnostic subset only: all 55 V2 gains, 2 changed incumbent "
              "crop cases and additional blind-review controls. Selection depends on old method outcomes "
              "and review strata; these 81 cases are not a random or complete 1109-case Validation sample. "
              "Do not extrapolate their synchronization, recovery, agreement or quality rates to the full cohort.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(raw):
    return sha256(raw).hexdigest()


def _code(value):
    require(isinstance(value, str) and (value == "" or re.fullmatch(r"[A-Z][A-Z0-9_]*", value)),
            "Historical reason must be an anonymous technical code")
    return value


def _project(row, known):
    require(set(row) == {*KEY_FIELDS, "arms", "video_sha256", "counts"},
            "Historical row contains unexpected fields or supervision")
    key = row_key(row)
    require(key in known and row["video_sha256"] == (known[key]["video_sha256"] or ""),
            "Historical row/media signature differs from Canonical Validation")
    require(set(row["arms"]) == {"v0", "v2"}, "Historical row has unexpected matcher arms")
    require(isinstance(row["counts"], dict) and set(row["counts"]) == set(FRONTEND_FIELDS)
            and all(isinstance(n, int) and n >= 0 for n in row["counts"].values()),
            "Invalid historical frontend counts")
    arms = {}
    for name, arm in row["arms"].items():
        require(set(arm) == {"reason", "tracks", "selected"}, "Unexpected historical arm fields")
        reason = _code(arm["reason"])
        tracks, seen = [], set()
        for track in arm["tracks"]:
            require(set(track).issubset(TRACK_FIELDS) and {"track", "shot", "decision"}.issubset(track),
                    "Unexpected historical track fields or supervision")
            target = track.get("expected_role")
            require(target is None or target == known[key]["speaker"],
                    "Historical expected speaker differs from Canonical role")
            ident = track["shot"], track["track"]
            require(ident not in seen and all(isinstance(i, int) and i >= 0 for i in ident),
                    "Repeated or invalid historical shot/track identity")
            seen.add(ident)
            _code(track["decision"])
            for field in ("frames", "target_cosine", "target_margin", "identity_agreement", "mouth_activity",
                          "av_sync", "av_sync_pairs", "av_lag_frames"):
                value = track.get(field)
                require(value is None or isinstance(value, (int, float)) and np.isfinite(value),
                        "Nonfinite historical track diagnostic")
            tracks.append({field: track.get(field) for field in TRACK_FIELDS})
        selected = arm["selected"]
        require(isinstance(selected, list) and all(set(item) == {"frame", "box"} for item in selected),
                "Unexpected historical selected-frame fields")
        require(bool(selected) == (reason == ""), "Historical selected frames and final acceptance disagree")
        arms[name] = {"reason": reason, "accepted": reason == "", "tracks": tracks,
                      "selected_frames_count": len(selected)}
    return key, {"arms": arms, "frontend_counts": {name: row["counts"][name] for name in FRONTEND_FIELDS},
                 "source": "authenticated_selected_historical_validation_diagnostics",
                 "scope_limitation": LIMITATION}


def load_history(source_root, repo, assets):
    """Read exactly the signed receipt and diagnostic JSONL; return projected rows."""
    repo, source_root = Path(repo).resolve(), Path(source_root).resolve()
    public_raw = subprocess.check_output(["git", "show", f"{BASE}:{PUBLIC_MANIFEST}"], cwd=repo)
    public = json.loads(public_raw)
    require(public["stage_receipts"]["matcher"]["sha256"] == RECEIPT_SHA,
            "Pinned public manifest does not authenticate the expected matcher receipt")
    root = source_root / PRIVATE_ROOT
    receipt_path, details_path = root / "receipt.json", root / "diagnostics.jsonl"
    require(receipt_path.resolve().is_relative_to(source_root) and details_path.resolve().is_relative_to(source_root),
            "Historical whitelist files escape the approved source root")
    receipt_raw = receipt_path.read_bytes()
    require(_hash(receipt_raw) == RECEIPT_SHA, "Historical matcher receipt SHA-256 differs")
    receipt = json.loads(receipt_raw)
    require((receipt["dataset"], receipt["split"], receipt["test_accessed"]) == ("MELD", "validation", False),
            "Historical matcher receipt is outside the allowed Validation scope")
    require(receipt["details_sha256"] == DETAILS_SHA, "Historical diagnostic SHA-256 differs from pinned receipt")
    details_raw = details_path.read_bytes()
    require(_hash(details_raw) == DETAILS_SHA, "Historical diagnostic JSONL SHA-256 differs")
    known_rows = assets["rows"]["validation"]
    known = {row_key(row): row for row in known_rows}
    require(len(known) == len(known_rows) == receipt["rows"] == EXPECTED_POPULATION,
            "Historical Validation population differs from Canonical roster")
    positions = {row_key(row): i for i, row in enumerate(known_rows)}
    records, decisions = {}, {arm: Counter() for arm in ("v0", "v2")}
    for line in details_raw.splitlines():
        key, projected = _project(json.loads(line), known)
        require(key not in records, "Repeated historical diagnostic case")
        i = positions[key]
        for name in ("v0", "v2"):
            arm = projected["arms"][name]
            baseline = assets["baseline"]["validation"]
            require(bool(baseline[name + "_valid"][i]) == arm["accepted"] and
                    str(baseline[name + "_reasons"][i]) == arm["reason"],
                    "Historical matcher acceptance differs from authenticated V0/V2 masks")
            decisions[name].update(track["decision"] for track in arm["tracks"])
        records[key] = projected
    require(len(records) == receipt["diagnostics"]["replayed_cases"] == EXPECTED_CASES,
            "Historical selected diagnostic subset count differs")
    require(all(decisions[arm] == Counter(receipt["diagnostics"]["track_decisions"][arm]) for arm in decisions),
            "Historical per-track decisions disagree with the signed subset summary")
    gains = sum(not r["arms"]["v0"]["accepted"] and r["arms"]["v2"]["accepted"] for r in records.values())
    require(gains == receipt["new_v2_count"] == receipt["diagnostics"]["replayed_newly_accepted"],
            "Historical replay subset omits an archived V2 gain")
    manifest = {"base_commit": BASE, "allowed_split": "validation", "historical_diagnostic_cases": len(records),
                "canonical_validation_cases": len(known), "not_complete_population": True,
                "archived_v2_gain_cases_in_subset": gains,
                "archived_changed_incumbent_cases_in_subset": receipt["diagnostics"]["replayed_changed_incumbent"],
                "human_review_status": "PENDING_HUMAN_REVIEW", "scope_limitation": LIMITATION,
                "historical_fps": 8, "av_lag_units": "frames on the historical 8-Hz matcher grid; seconds=frames/8",
                "source_sha256": {f"git:{BASE}:{PUBLIC_MANIFEST}": _hash(public_raw),
                                  f"{PRIVATE_ROOT}/receipt.json": _hash(receipt_raw),
                                  f"{PRIVATE_ROOT}/diagnostics.jsonl": _hash(details_raw)},
                "matcher_rerun": False, "additional_split_opened_by_this_loader": False,
                "old_human_review_results_used_as_new_ground_truth": False}
    return {"records_by_key": records, "manifest": manifest}


def attach_history(records, history):
    """Deep-copy private records and attach the selected old diagnostics in memory."""
    require(set(records) == {"train", "validation"}, "Only explicit Train/Validation records may be attached")
    out = deepcopy(records)
    attached = set()
    for case in out["validation"]:
        key = row_key(case)
        if key in history["records_by_key"]:
            require(key not in attached, "Duplicate new Validation record while attaching history")
            case["historical_matcher_diagnostics"] = deepcopy(history["records_by_key"][key])
            attached.add(key)
    require(attached == set(history["records_by_key"]), "New Validation records omit selected historical cases")
    return out


def _stats(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"n": 0, "minimum": None, "median": None, "maximum": None, "mean": None}
    return {"n": len(x), "minimum": float(x.min()), "median": float(np.median(x)),
            "maximum": float(x.max()), "mean": float(x.mean())}


def summarize_history(history, assets, records):
    """Cross archived track diagnostics with final combined technical acceptance."""
    require(set(records) == {"train", "validation"}, "Only explicit Train/Validation records may be summarized")
    current = {row_key(row): row for row in records["validation"]}
    require(len(current) == len(records["validation"]), "Duplicate current Validation identity")
    base_positions = {row_key(row): i for i, row in enumerate(assets["rows"]["validation"])}
    counts = Counter()
    reason_groups, track_groups = defaultdict(set), defaultdict(list)
    for key, old in history["records_by_key"].items():
        require(key in current, "New Validation results omit a historical diagnostic case")
        now = current[key]
        combined = now.get("methods", {}).get("combined", {}).get("accepted")
        require(isinstance(combined, (bool, np.bool_)), "Current combined decision is unavailable")
        combined = bool(combined)
        v0, v2 = (old["arms"][name]["accepted"] for name in ("v0", "v2"))
        counts[v0, v2, combined] += 1
        if not v0:
            baseline_reason = str(assets["baseline"]["validation"]["v0_reasons"][base_positions[key]])
            reason_groups[baseline_reason, combined].add(key)
        for arm in ("v0", "v2"):
            for track in old["arms"][arm]["tracks"]:
                track_groups[arm, track["decision"], combined].append((key, track))
    cross = [{"v0_accepted": v0, "v2_accepted": v2, "new_combined_accepted": combined, "n_cases": n}
             for (v0, v2, combined), n in sorted(counts.items())]
    reason_cross = [{"baseline_reason": reason, "new_combined_accepted": accepted, "n_cases": len(keys)}
                    for (reason, accepted), keys in sorted(reason_groups.items())]
    tracks = []
    for (arm, decision, accepted), block in sorted(track_groups.items()):
        sync = [track["av_sync"] for _, track in block if track.get("av_sync") is not None]
        lags = Counter(str(int(track["av_lag_frames"])) for _, track in block if track.get("av_lag_frames") is not None)
        tracks.append({"arm": arm, "historical_track_decision": decision, "new_combined_accepted": accepted,
                       "n_tracks": len(block), "n_cases": len({key for key, _ in block}), "av_sync": _stats(sync),
                       "av_sync_undefined_tracks": len(block) - len(sync), "av_lag_frame_counts": dict(sorted(lags.items())),
                       "sync_bands": {"below_0_10": sum(v < .10 for v in sync),
                                      "0_10_to_below_0_15": sum(.10 <= v < .15 for v in sync),
                                      "at_least_0_15": sum(v >= .15 for v in sync)},
                       "mouth_activity": _stats([t["mouth_activity"] for _, t in block if t.get("mouth_activity") is not None]),
                       "identity_target_cosine": _stats([t["target_cosine"] for _, t in block if t.get("target_cosine") is not None]),
                       "interpretation": "Selected-subset track events; a case can contribute multiple tracks and decisions, so case counts across track rows overlap"})
    n = len(history["records_by_key"])
    recovered = sum(value for (v0, _, combined), value in counts.items() if not v0 and combined)
    original_failures = sum(value for (v0, _, _), value in counts.items() if not v0)
    return {**history["manifest"], "new_combined_accepted_in_selected_subset": sum(value for (_, _, ok), value in counts.items() if ok),
            "selected_subset_original_failure_cases": original_failures,
            "selected_subset_new_combined_recovered_from_v0": recovered,
            "selected_subset_new_combined_recovery_fraction": recovered / original_failures if original_failures else None,
            "selected_subset_fraction_of_validation": n / len(assets["rows"]["validation"]),
            "case_acceptance_cross": cross, "original_failure_reason_cross": reason_cross,
            "historical_track_decision_sync_cross": tracks,
            "matching_accuracy": None, "matching_accuracy_status": "not_estimable_no_current_human_review",
            "population_recovery_estimate": None, "population_recovery_status": "not_estimable_outcome_enriched_subset"}


def annotate_history(assets, records, source_root, repo):
    """Convenience API for finalization: return private copies and public proof."""
    history = load_history(source_root, repo, assets)
    out = attach_history(records, history)
    return out, summarize_history(history, assets, out)
