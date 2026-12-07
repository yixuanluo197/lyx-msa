"""Toy aggregate-only tests for honest visual reconstruction reporting."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest

from meld_visual_reconstruction_v3.report import METHODS, PUBLIC, _quality, publish


def data():
    methods = [{"method": method, "model": method, "status": "completed", "applied_clips": 10,
                "source_hash": "toy", "preprocess": {"audio_hz": 16000, "video_fps": 25}}
               for method in METHODS]
    coverage = [{"split": split, "method": method, "total": 10, "accepted": 5 + i,
                 "coverage": (5 + i) / 10, "original_common_mask_accepted": 4,
                 "original_common_mask_coverage": .4, "new_vs_original": i,
                 "lost_vs_original": 0, "retained_original": 5, "retention_rate": 1.,
                 "official_zero_newly_accepted": i}
                for split in ("train", "validation") for i, method in enumerate(METHODS)]
    recovery = [{"split": "validation", "method": "combined", "baseline_reason": "low_asd_score",
                 "new_reason": "technical_accepted", "n_original_failure": 5, "n_recovered": 3}]
    quality = {"blind_sample_counts": {"validation": 4}, "annotations_received": 0, "reviewers_completed": 0,
               "manual_estimate": {"estimate": .99, "confidence_interval": [.9, 1.]},
               "technical_diagnostics": {"agreement": .8}}
    return methods, coverage, recovery, {}, quality


def test_zero_human_annotations_cannot_become_accuracy_or_ci(tmp_path):
    publish(tmp_path, *data())
    manifest = json.loads((tmp_path / "VISUAL_FEATURE_MANIFEST.json").read_text())
    quality = manifest["matching_quality_audit"]
    assert quality["manual_estimate"]["status"] == "not_estimable"
    assert quality["manual_estimate"]["estimate"] is None
    assert quality["manual_estimate"]["confidence_interval"] is None
    assert quality["automatic_agreement_is_matching_accuracy"] is False
    text = (tmp_path / "MATCHING_QUALITY_AUDIT.md").read_text()
    assert "not_estimable" in text
    assert "不能充当人工真值" in text
    assert "0.99" not in text


def test_uncompleted_reviewer_or_zero_estimation_denominator_stays_unavailable():
    quality = {"annotations_received": 8, "reviewers_completed": 0,
               "manual_estimate": {"n": 8, "estimate": .9}}
    assert _quality(quality)["manual_status"] == "not_estimable"
    quality.update(reviewers_completed=2, manual_estimate={"n": 0, "estimate": .9})
    assert _quality(quality)["manual_estimate"]["estimate"] is None


def test_access_incident_is_disclosed_without_blanket_test_access_claim(tmp_path):
    publish(tmp_path, *data())
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "json.loads" in text
    assert "FINAL_TEST_ONLY.json" in text
    assert "FINAL_TEST_LABELS.json" in text
    assert "无法保证嵌套字段不含 Test 数值" in text
    assert "不声称 Test 完全未访问" in text
    assert "候选、阈值或评价" in text
    manifest = json.loads((tmp_path / "VISUAL_FEATURE_MANIFEST.json").read_text())
    assert manifest["access_incident"]["used_for_candidates_thresholds_or_evaluation"] is False
    assert manifest["access_incident"]["nested_test_values_absent"] == "cannot_guarantee"


def test_all_seven_files_and_sha_are_limited_to_public_inventory(tmp_path):
    (tmp_path / "private_cache.bin").write_bytes(b"not public")
    publish(tmp_path, *data())
    assert all((tmp_path / name).is_file() for name in PUBLIC)
    inventory = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())
    repo = Path(__file__).resolve().parents[1]
    for path, digest in inventory["files"].items():
        assert Path(path).name not in ("SHA256_MANIFEST.json", "private_cache.bin")
        assert sha256((repo / path).read_bytes()).hexdigest() == digest
    assert sum(Path(path).name in PUBLIC for path in inventory["files"]) == 6


def test_method_status_and_comparison_scopes_are_preserved(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    methods[2].update(status="failed", applied_clips=0)
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    with (tmp_path / "METHOD_COMPARISON.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert next(r for r in rows if r["method"] == "talknet")["status"] == "failed"
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "独立新 mask" in text and "旧共同 mask" in text
    assert "Train 7992/9989、Validation 888/1109" in text
    assert "不能从算法拒绝码直接断言‘真实不可恢复’" in text
    assert "|\n\n|" not in text
    assert "342" in text and "16 kHz" in text and "25 fps" in text


def test_duplicate_or_missing_comparator_is_rejected(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    with pytest.raises(ValueError, match="Expected exactly"):
        publish(tmp_path, methods[:-1] + [methods[0]], coverage, recovery, manifest, quality)


def test_source_inventory_includes_protocol_and_nested_code_but_excludes_private_runtime(tmp_path):
    from meld_visual_reconstruction_v3.report import _source_files
    for name in ("PROTOCOL.json", "README.md", "worker.py", "docs/plan.md", "config/frontend.json",
                 "model/source.py", "private/case.json", "cache/predictions.json", "caches/summary.md",
                 "__pycache__/source.py", ".hidden/config.json", ".credentials.json", "private_cache.json", "weights/asd.pth"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}");
    (tmp_path / "linked.json").symlink_to(tmp_path / "private/case.json")
    names = {str(path.relative_to(tmp_path)) for path in _source_files(tmp_path)}
    assert names == {"PROTOCOL.json", "README.md", "worker.py", "docs/plan.md", "config/frontend.json", "model/source.py"}


def test_published_sha_covers_protocol_configuration(tmp_path):
    publish(tmp_path, *data())
    files = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())["files"]
    key = "meld_visual_reconstruction_v3/PROTOCOL.json"
    repo = Path(__file__).resolve().parents[1]
    assert files[key] == sha256((repo / key).read_bytes()).hexdigest()


def test_official_sources_and_retention_policy_have_explicit_limits(tmp_path):
    publish(tmp_path, *data())
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    for url in ("https://github.com/TaoRuijie/TalkNet-ASD", "https://github.com/Junhua-Liao/Light-ASD",
                "https://github.com/declare-lab/MELD", "https://research.google.com/ava/"):
        assert url in text
    assert "不声称 AVA 与 MELD 零重叠" in text
    assert "并非通过 ASD 或人工重新认证原匹配" in text
    assert "保留率不代表 100% 正确率" in text
    assert "真实可恢复上限均保持未知" in text


def test_frontend_and_recovery_diagnostics_remain_mechanical(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    quality["technical_diagnostics"] = {"by_split": [{
        "split": "validation", "frontend_observed_cases": 10, "any_face_detection_observed": 8,
        "any_usable_track_observed": 7, "standard_usable_track_observed": 5,
        "improved_usable_track_observed": 7, "original_failure_with_any_usable_track": 3,
        "missing_original_media_current_asset_count": 1}]}
    recovery[0].update(acceptance_subreasons={"TWO_MODEL_AGREEMENT": 3},
                       rejection_subreasons={"NO_CONFIDENT_TRACK": 2},
                       missing_original_media_current_asset_count=1, real_unrecoverable_count=None)
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "| validation | 10 | 8 | 7 | 5 | 7 | 3 | 1 |" in text
    assert "TWO_MODEL_AGREEMENT" in text and "NO_CONFIDENT_TRACK" in text
    assert "技术覆盖差不能归因于某一个组件" in text
    assert "不把所有拒绝类别合并为不可恢复事实" in text
    assert "|\n\n|" not in text


def test_actual_findings_use_baseline_failure_denominators_and_official_and_ceiling(tmp_path):
    methods, _, _, manifest, quality = data()
    coverage = []
    for split, total, original, combined, standalone, official in (
            ("train", 9989, 4012, 6500, 6100, 7500),
            ("validation", 1109, 445, 700, 680, 800)):
        for method, accepted in (("original", original), ("sync010", original + 1),
                                 ("talknet", standalone), ("light_asd", standalone - 1), ("combined", combined)):
            coverage.append({"split": split, "method": method, "total": total, "accepted": accepted,
                             "coverage": accepted / total, "new_vs_original": accepted - original,
                             "lost_vs_original": 0, "retained_original": original, "retention_rate": 1.,
                             "original_common_mask_accepted": min(accepted, official),
                             "original_common_mask_coverage": min(accepted, official) / total})
        manifest.setdefault("asset_coverage", {})[split] = {"rows": total, "official_valid": official}
    manifest["protocol"] = {"targets": {"train": 7992, "validation": 888}}
    recovery = [{"split": "validation", "method": "combined", "baseline_reason": reason,
                 "new_reason": "ALL_TECHNICAL_OUTCOMES", "n_original_failure": n,
                 "n_recovered": restored, "remaining_rejected": n - restored, "recovery_rate": restored / n}
                for reason, n, restored in (("NO_VERIFIED_SPEAKER_SHOT", 452, 200),
                                          ("CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES", 156, 50),
                                          ("NO_STABLE_FACE", 55, 10), ("MISSING_OR_EMPTY_VIDEO", 1, 0))]
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "至少需新增 3980 条，即 5977 条原拒绝中的 66.59%" in text
    assert "至少需新增 443 条，即 664 条原拒绝中的 66.72%" in text
    assert "combined 距努力目标仍缺 1492 条" in text
    assert "combined 距努力目标仍缺 188 条" in text
    assert "official_valid 800/1109" in text
    assert "旧交集口径即使 rebuilt 全部接受也达不到该目标" in text
    assert "combined 与其技术接受数相差 +400 条" in text
    assert "| NO_VERIFIED_SPEAKER_SHOT | 452 | 200 | 252 |" in text
    assert "| CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | 156 | 50 | 106 |" in text
    assert "| NO_STABLE_FACE | 55 | 10 | 45 |" in text
    assert "| MISSING_OR_EMPTY_VIDEO | 1 | 0 | 1 |" in text


def test_historical_template_and_asd_only_identity_limits_are_explicit(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    manifest["diagnostic_reason_normalization"] = {"corrected": 3, "decisions_changed": 0}
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "不能把 Train confirmation 称为对所有历史身份模板完全未见" in text
    assert "没有目标的正向身份确认" in text
    assert "target 模板存在才能计算目标与竞争者差值" in text
    assert "本轮没有时间 offset 搜索/补偿模型" in text
    assert "INCOMPLETE_MODEL_CONSENSUS" in text
    assert "不改变接受布尔值或私有原缓存" in text
    assert "ASD raw score/logit 不是概率" in text


def test_selected_historical_sync_identity_diagnostics_are_not_population_estimates(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    historical = {"historical_diagnostic_cases": 81, "canonical_validation_cases": 1109,
        "archived_v2_gain_cases_in_subset": 55, "archived_changed_incumbent_cases_in_subset": 2,
        "case_acceptance_cross": [{"v0_accepted": False, "v2_accepted": True,
                                   "new_combined_accepted": True, "n_cases": 55}],
        "historical_track_decision_sync_cross": [{"arm": "v0", "historical_track_decision": "LOW_AV_SYNC",
            "new_combined_accepted": True, "n_tracks": 60, "n_cases": 40,
            "av_sync": {"median": .09}, "sync_bands": {"below_0_10": 30, "0_10_to_below_0_15": 20, "at_least_0_15": 5},
            "av_sync_undefined_tracks": 5, "identity_target_cosine": {"median": .7}}],
        "source_sha256": {"receipt.json": "toy_signature"}}
    quality["technical_diagnostics"]["historical_matcher_diagnostics"] = historical
    manifest["historical_matcher_diagnostics"] = historical
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    for name in ("FINAL_REPORT.md", "MATCHING_QUALITY_AUDIT.md"):
        text = (tmp_path / name).read_text()
        assert "已签名的 81 例历史 Validation 诊断" in text
        assert "55 例旧 V2 新增、2 例" in text
        assert "不是随机或完整队列" in text
        assert "| v0 | LOW_AV_SYNC | True | 60 | 40 | 0.090 | 30 | 20 | 5 | 5 | 0.700 |" in text
        assert "各行涉及话语数相互重叠" in text
        assert "历史 lag 单位是 8 Hz 帧" in text
        assert "toy_signature" not in text  # Provenance is linked, not duplicated in narrative.
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "共享训练域使错误可能相关" in text
    assert "不等于两个独立人工确认" in text
    proof = json.loads((tmp_path / "VISUAL_FEATURE_MANIFEST.json").read_text())
    assert proof["historical_matcher_diagnostics"]["source_sha256"]["receipt.json"] == "toy_signature"


def test_total_combined_gain_can_come_from_retention_despite_fewer_new_acceptances(tmp_path):
    methods, coverage, recovery, manifest, quality = data()
    for row in coverage:
        if row["split"] != "validation":
            continue
        counts = {"original": (5, 5, 0), "sync010": (5, 5, 0), "talknet": (6, 3, 3),
                  "light_asd": (5, 3, 2), "combined": (7, 5, 2)}
        accepted, retained, added = counts[row["method"]]
        row.update(accepted=accepted, coverage=accepted / row["total"], retained_original=retained,
                   new_vs_original=added, lost_vs_original=5 - retained, retention_rate=retained / 5)
    publish(tmp_path, methods, coverage, recovery, manifest, quality)
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "最强标准 frontend 单 ASD 为 talknet，接受 6/10" in text
    assert "总量差 +1 条分解为保留原有效样本差 +2 条与原失败新增接受差 -1 条" in text
    assert "combined 没有比该单 ASD 新增接受更多原失败样本" in text
    assert "还需分路由贡献及人工匹配审计" in text
    assert "事后简化假设“V0 原接受保留 + talknet 新接受”的并集为 8/10（80.00%）" in text
    assert "不是本轮新增正式方法或特征导出" in text
    assert "不能据确认结果重新挑选方案" in text
