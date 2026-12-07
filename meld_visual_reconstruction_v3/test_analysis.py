"""Synthetic fixed-roster tests of honest technical acceptance summaries."""

import json

import numpy as np
import pytest

from meld_visual_reconstruction_v3.analysis import METHODS, PENDING, summaries
from meld_visual_reconstruction_v3.assets import GROUP_SEED, dialogue_group


def example():
    assets = {"rows": {}, "baseline": {}}
    records = {}
    for split in ("train", "validation"):
        base = np.array([True, True, False, False])
        assets["rows"][split] = [
            {"split": split, "dialogue_id": i + (0 if split == "train" else 10),
             "utterance_id": i, "source_utterance_index": i, "video_path": "" if i == 3 else f"private_clip_{i}.mp4"}
            for i in range(4)]
        assets["baseline"][split] = {
            "v0_valid": base, "official_valid": np.array([True, False, True, False]),
            "v0_reasons": np.array(["", "", "NO_STABLE_FACE", "MISSING_OR_EMPTY_VIDEO"]),
            "v2_valid": np.array([True, True, True, False]),
            "v2_reasons": np.array(["", "", "", "MISSING_OR_EMPTY_VIDEO"])}
        records[split] = []
        for i, row in enumerate(assets["rows"][split]):
            accept = {"talknet": i in (0, 2), "light_asd": i in (0, 1, 3), "combined": True}
            case = {key: row[key] for key in ("split", "dialogue_id", "utterance_id", "source_utterance_index")}
            case.update(original_valid=bool(base[i]), group=dialogue_group(split, row["dialogue_id"]),
                        methods={method: {"accepted": value, "reason": "TECHNICALLY_ACCEPTED" if value else "NO_CONFIDENT_ACTIVE_SPEAKER",
                                          "route": "legacy_retained" if method == "combined" and base[i] else "standard"}
                                 for method, value in accept.items()},
                        frontends={"standard": {"detections": 1, "usable_tracks": 1}},
                        tracks=[{"scores": {"talknet": {}, "light_asd": {}}}],
                        selected={"talknet": [0] if accept["talknet"] else [], "light_asd": [0] if accept["light_asd"] else []})
            if i == 3:
                case["decode_reason"] = "MISSING_VIDEO"
                case["frontends"] = {}
                case["tracks"] = []
            records[split].append(case)
    protocol = {"group_seed": GROUP_SEED, "targets": {"train": 4, "validation": 4}, "fps": 25, "sample_rate": 16000}
    return assets, records, protocol


def test_exact_coverage_pairs_and_official_mask_denominator():
    methods, coverage, recovery, quality = summaries(*example())
    assert len(methods) == 5 and {r["method"] for r in methods} == set(METHODS)
    assert len(coverage) == 10
    rows = {r["method"]: r for r in coverage if r["split"] == "train"}
    assert rows["original"]["accepted"] == 2 and rows["original"]["coverage"] == .5
    assert rows["original"]["original_common_mask_accepted"] == 1
    assert rows["original"]["original_common_mask_coverage"] == .25
    assert rows["talknet"]["new_vs_original"] == 1
    assert rows["talknet"]["lost_vs_original"] == 1
    assert rows["talknet"]["retained_original"] == 1
    assert rows["talknet"]["retention_rate"] == .5
    assert rows["light_asd"]["official_zero_newly_accepted"] == 1
    assert rows["combined"]["retained_original"] == 2 and rows["combined"]["retention_rate"] == 1.
    assert rows["combined"]["original_common_mask_accepted"] == 2
    assert rows["combined"]["technical_quantity_target_met"] is True
    assert all(r["development_total"] + r["confirmation_total"] == r["total"] for r in coverage)
    assert all(r["development_accepted"] + r["confirmation_accepted"] == r["accepted"] for r in coverage)


def test_original_failure_denominators_are_not_duplicated_by_subreason():
    _, coverage, recovery, _ = summaries(*example())
    block = [r for r in recovery if r["split"] == "train" and r["method"] == "talknet"]
    assert len(block) == 2 and sum(r["n_original_failure"] for r in block) == 2
    stable = next(r for r in block if r["baseline_reason"] == "NO_STABLE_FACE")
    missing = next(r for r in block if r["baseline_reason"] == "MISSING_OR_EMPTY_VIDEO")
    assert stable["n_recovered"] == 1 and stable["remaining_rejected"] == 0
    assert stable["recovery_rate"] == 1.
    assert missing["n_recovered"] == 0 and missing["remaining_rejected"] == 1
    assert missing["missing_original_media_current_asset_count"] == 1
    assert stable["real_unrecoverable_count"] is None
    assert "not_estimable" in stable["real_target_invisibility"]


def test_quality_is_unavailable_without_humans_and_automatic_agreement_is_only_proxy():
    _, _, _, quality = summaries(*example())
    assert quality["annotations_received"] == quality["reviewers_completed"] == 0
    assert quality["manual_estimate"] is None and quality["manual_status"] == "not_estimable"
    assert quality["status"] == PENDING
    assert quality["matching_accuracy"] is None and quality["newly_accepted_matching_accuracy"] is None
    assert quality["automatic_agreement_is_matching_accuracy"] is False
    train = quality["automated_diagnostics"]["by_split"][0]
    assert train["asd_acceptance_agreement_denominator"] == 4
    assert train["asd_acceptance_agreement"] == .25
    assert train["asd_selected_track_agreement"] == 1.
    assert train["any_face_detection_observed"] == 3 and train["any_usable_track_observed"] == 3
    assert train["combined"]["candidate_acceptance_without_current_media"] == 1
    assert "not a rigorous ceiling" in train["candidate_envelope_interpretation"]
    assert not train["matching_accuracy_estimated"]


def test_public_summaries_exclude_identifiers_and_exception_paths():
    assets, records, protocol = example()
    records["train"][2]["methods"]["talknet"] = {"accepted": False,
        "reason": "MEDIA_DECODE_FAILURE:/private/secret_clip_123.mp4", "route": "/private/path/route"}
    records["train"][2]["decode_reason"] = "MEDIA_DECODE_FAILURE:/private/secret_clip_123.mp4"
    output = summaries(assets, records, protocol)
    serialized = json.dumps(output, allow_nan=False)
    for forbidden in ("dialogue_id", "utterance_id", "private_clip", "secret_clip", "/private/"):
        assert forbidden not in serialized
    assert "MEDIA_DECODE_FAILURE" in serialized
    assert "Test completely unaccessed" not in serialized


def test_missing_method_and_sync_archive_are_not_silently_counted_as_rejections():
    assets, records, protocol = example()
    records["train"][0]["methods"].pop("talknet")
    assets["baseline"]["validation"]["v2_valid"] = None
    methods, coverage, recovery, quality = summaries(assets, records, protocol)
    bad = [r for r in coverage if (r["split"], r["method"]) in (("train", "talknet"), ("validation", "sync010"))]
    assert len(bad) == 2 and all(r["accepted"] is None and r["coverage"] is None for r in bad)
    assert all("not_estimable" in r["status"] for r in bad)
    assert next(r for r in methods if r["method"] == "talknet")["accepted"] is None
    assert all(r["n_recovered"] is None for r in recovery if r["split"] == "train" and r["method"] == "talknet")


@pytest.mark.parametrize("mutation,match", [("reorder", "Canonical row order"),
                                           ("incomplete", "Incomplete"),
                                           ("group", "grouping differs"),
                                           ("original", "legacy validity"),
                                           ("split", "another split")])
def test_misaligned_or_incomplete_private_records_are_rejected(mutation, match):
    assets, records, protocol = example()
    if mutation == "reorder":
        records["train"] = records["train"][::-1]
    elif mutation == "incomplete":
        records["train"].pop()
    elif mutation == "group":
        records["train"][0]["group"] = "wrong"
    elif mutation == "original":
        records["train"][0]["original_valid"] = False
    else:
        records["train"][0]["split"] = "forbidden"
    with pytest.raises(ValueError, match=match):
        summaries(assets, records, protocol)


def test_defaults_and_zero_original_denominator_remain_explicitly_unavailable():
    assets, records, protocol = example()
    for split in assets["rows"]:
        assets["baseline"][split]["v0_valid"][:] = False
        assets["baseline"][split]["v0_reasons"][:] = "NO_STABLE_FACE"
        for case in records[split]:
            case.pop("original_valid")
            case.pop("frontends")
            case.pop("selected")
            case.pop("tracks")
    _, coverage, _, quality = summaries(assets, records, {})
    assert all(r["retention_rate"] is None for r in coverage)
    assert quality["automated_diagnostics"]["by_split"][0]["asd_selected_track_agreement"] is None
    assert quality["automated_diagnostics"]["by_split"][0]["frontend_observed_cases"] == 0


def test_layered_frontend_and_per_shot_selection_diagnosis_preserves_actual_counts():
    assets, records, protocol = example()
    case = records["train"][0]
    case["frontends"]["standard"].update(
        shots=2, detection_frames=5, detected_frames=3, detections=7, small_face=2,
        alignment_failed=1, alignment_fallback=0, raw_tracks=4, short_tracks=1, usable_tracks=2,
        track_diagnostics=[{"shot": 0, "reason": "SHORT_OR_FRAGMENTED_TRACK"},
                           {"shot": 0, "reason": "CROP_OR_IDENTITY_ALIGNMENT_FAILED"},
                           {"shot": 0, "reason": "IDENTITY_CONFLICT", "usable_track": 0, "target_has_template": False},
                           {"shot": 1, "reason": "ASD_CANDIDATE_TRACK", "usable_track": 1, "target_has_template": True}])
    case["methods"]["combined"]["decisions"] = [
        {"shot": 0, "model": "talknet", "track": 1, "reason": "ASD_ACTIVE_TRACK", "margin": .7},
        {"shot": 0, "model": "light_asd", "track": 2, "reason": "ASD_ACTIVE_TRACK", "margin": .9},
        {"shot": 0, "reason": "ASD_MODELS_DISAGREE"}]
    case["tracks"] = [{"identity_conflict": True, "target_has_template": False, "scores": {
        "talknet": {"mean": 2., "active_fraction": .8}, "light_asd": {"mean": 1., "active_fraction": .6}}}]
    quality = summaries(assets, records, protocol)[3]
    train = quality["technical_diagnostics"]["by_split"][0]
    layers = {r["frontend"]: r for r in train["frontend_layers"]}
    standard = layers["standard"]
    assert standard["attempted_clips"] == 3
    assert standard["detections"] == 9 and standard["small_face"] == 2
    assert standard["raw_tracks"] == 4 and standard["short_tracks"] == 1
    assert standard["track_diagnostic_reason_counts"]["IDENTITY_CONFLICT"] == 1
    assert standard["clips_with_missing_target_template_track_observed"] == 1
    assert standard["usable_tracks_with_target_template_observed"] == 1
    assert standard["usable_tracks_without_target_template_observed"] == 1
    assert standard["clips_with_multiple_raw_tracks_in_same_shot_proxy"] == 1
    assert standard["clips_with_multiple_usable_tracks_in_same_shot_proxy"] == 0
    assert standard["side_face_observation_status"].startswith("not_estimable")
    assert layers["improved"]["attempted_clips"] == layers["improved"]["detections"] == 0
    decision = next(row for row in train["selection_decision_layers"] if row["method"] == "combined")
    assert decision["shot_decision_reason_counts"]["joint_selection"] == {"ASD_MODELS_DISAGREE": 1}
    assert decision["shot_top_track_margin_distributions"]["talknet"]["median"] == .7
    talknet_decision = next(row for row in train["selection_decision_layers"] if row["method"] == "talknet")
    assert talknet_decision["selected_track_evidence_counts"]["selected_tracks_without_target_template"] == 1
    assert decision["selected_track_evidence_counts"]["legacy_retained_cases_excluded_from_new_track_evidence"] == 2
    score = next(r for r in train["asd_track_score_layers"] if (r["frontend"], r["model"]) == ("standard", "talknet"))
    assert score["mean_speaking_logit"]["median"] == 2.
    assert score["identity_conflict_scored_tracks"] == 1
    assert quality["matching_accuracy"] is None
    json.dumps(quality, allow_nan=False)
