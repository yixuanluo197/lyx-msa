import pytest

from .summarize import availability_rows, coverage_rows, reconcile


def source(u, v0, text, audio):
    return dict(dialogue_id=8, utterance_id=u, source_utterance_index=u, speaker="Joey",
                dataset="MELD", split="validation", raw_visual_valid=v0, downstream_visual_valid=v0,
                official_visual_nonzero=v0,
                template_covered=True, text_valid=text, audio_valid=audio,
                raw_missing_reason="" if v0 else "NO_VERIFIED_SPEAKER_SHOT",
                visual_occlusion_20_valid=v0, visual_blur_sigma2_valid=v0)


def mate(row, v2):
    return {**row, "v0_valid": row["raw_visual_valid"], "v2_valid": v2,
            "v0_reason": row["raw_missing_reason"], "v2_reason": "" if v2 else row["raw_missing_reason"]}


def promoted(row):
    return {**row, "occlusion_20_valid": True, "blur_sigma2_valid": True,
            "occlusion_20_reason": "", "blur_sigma2_reason": "",
            "scope": "recovered_visual_shadow", "status": "PENDING_HUMAN_REVIEW"}


def test_preserves_baseline_and_counts_technical_shadow_only():
    baseline = [source(0, True, True, True), source(1, False, True, True), source(2, False, False, True)]
    matching = [mate(r, i < 2) for i, r in enumerate(baseline)]
    recovered = [promoted(baseline[1])]
    result = reconcile(baseline, matching, recovered)
    assert result["new_raw"] == result["new_both"] == {(8, 1, 1)}
    assert result["history"]["occlusion_20"] == {(8, 0, 0)}
    assert [r["coverage_lane"] for r in result["local_rows"]] == [
        "historical_pair", "recovered_visual_shadow", "no_valid_visual_response"]
    coverage = coverage_rows(result)
    assert coverage[2]["raw_matcher_accepted"] == coverage[2]["technical_perturbation_covered"] == 2
    assert coverage[2]["new_human_approved"] == 0 and coverage[1]["raw_matcher_accepted"] is None
    vals = {(r["stage"], r["metric"]): r["utterances"] for r in availability_rows(result)}
    assert vals["frozen_historical", "T_and_A_and_V"] == 1
    assert vals["published_historical_plus_v2_technical_shadow", "T_and_A_and_V"] == 2


def test_refuses_historical_probe_overwrite_and_fake_review():
    base = [source(0, True, True, True), source(1, False, True, True)]
    match = [mate(r, True) for r in base]
    with pytest.raises(ValueError, match="isolated"):
        reconcile(base, match, [promoted(base[0])])
    probe = promoted(base[1])
    probe["status"] = "APPROVED"
    with pytest.raises(ValueError, match="manual approval"):
        reconcile(base, match, [probe])


def test_nonmatching_receipts_fail_closed():
    row = source(0, True, True, True)
    edited = mate(row, True)
    edited["v0_valid"] = False
    with pytest.raises(ValueError, match="V0 replay"):
        reconcile([row], [edited], [])
    with pytest.raises(ValueError, match="Duplicate"):
        reconcile([row, row], [mate(row, True)], [])


def test_invalid_visual_attempt_carries_missing_reason():
    base = [source(0, True, True, True), source(1, False, True, True)]
    match = [mate(r, True) for r in base]
    probe = {**promoted(base[1]), "occlusion_20_valid": False, "occlusion_20_reason": "UNCHANGED_PIXELS"}
    data = reconcile(base, match, [probe])
    assert data["new_both"] == set()
    assert data["local_rows"][1]["restored_occlusion_20_reason"] == "UNCHANGED_PIXELS"
    assert data["local_rows"][1]["restored_blur_sigma2_valid"] is True
