"""Aggregate-only publisher checks using toy numeric summaries."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from meld_denseface_v0_v3_audit.report import PUBLIC, TABLES, publish


def inputs():
    tables = {name: [] for name in TABLES}
    for split in ("train", "validation"):
        tables["V0_V3_FEATURE_COMPARISON"].append({
            "record_type": "paired_summary", "split": split, "cohort": "common", "left": "v0", "right": "v3",
            "n_rows": 4, "n_dimensions": 342, "cosine_defined_rows": 4, "cosine_undefined_rows": 0,
            "cosine_mean": .75, "cosine_median": .8, "cosine_min": .3, "pearson_row_mean": .7,
            "mae": .1, "rmse": .2, "max_abs": 1., "row_l1_mean": 34.2, "row_l2_mean": 3.,
            "linear_cka": .9, "bitwise_equal_rows": 1, "within_tolerance_rows": 2})
        tables["OFFICIAL_V3_FEATURE_COMPARISON"].append({
            "record_type": "paired_summary", "split": split, "cohort": "all_three", "left": "official", "right": "v3",
            "n_rows": 3, "n_dimensions": 342, "cosine_mean": .2, "mae": .4, "rmse": .5,
            "linear_cka": .3, "interpretation": "reference_only_no_acceptance_gate"})
        tables["FEATURE_DISTRIBUTION"].append({"record_type": "source_summary", "split": split, "source": "v3",
            "cohort": "common", "n_rows": 4, "n_dimensions": 342, "mean": .1, "std": .5, "zero_fraction": .1})
        tables["UTTERANCE_ALIGNMENT_AUDIT"].append({"record_type": "cohort_counts", "split": split,
            "cohort": "common", "n_rows": 4, "keys_equal": True, "keys_unique": True, "order_equal": True})
        tables["V3_UNIFORM_COVERAGE"].append({"split": split, "total": 10, "accepted": 7, "coverage": .7,
            "independently_recomputed": 7, "reused_v0_rows": 0, "status": "PASS"})
    manifest = {"encoder_same_crop_check": {"status": "PASS", "cpu_gpu_max_abs": 1e-6},
                "v3_lineage": {"v0_feature_copy_count": 0, "independent_raw_pool_reused": True},
                "test_accessed": False}
    return tables, manifest


def test_exact_public_artifacts_and_sha_inventory(tmp_path):
    tables, manifest = inputs()
    publish(tmp_path, tables, manifest)
    assert {p.name for p in tmp_path.iterdir()} == set(PUBLIC)
    inventory = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())
    assert inventory["algorithm"] == "sha256"
    repo = Path(__file__).resolve().parents[1]
    for name, checksum in inventory["files"].items():
        assert Path(name).name != "SHA256_MANIFEST.json"
        assert sha256((repo / name).read_bytes()).hexdigest() == checksum
    public_manifest = json.loads((tmp_path / "DATA_SOURCE_MANIFEST.json").read_text())
    assert public_manifest["human_annotations_received"] == 0
    assert public_manifest["human_review_status"] == "PENDING_HUMAN_REVIEW"
    assert "access_incident" not in public_manifest


def test_actual_values_and_encoder_crop_distinction_are_preserved(tmp_path):
    publish(tmp_path, *inputs())
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "配对 4 条，cosine 均值 0.75" in report
    assert "不同 crop 的特征差异反推 encoder 错误" in report
    assert "不能单独证明新表示失败" in report
    assert "真实独立编码可能恰好数值相等" in report
    assert "是否拷贝必须由无 V0 copy 的来源谱系证明" in report
    assert "Official 是来源不同的参考表示，不是逐维真值" in report
    assert "本轮没有训练 CMERC" in report
    assert "FINAL_TEST_ONLY" not in report
    assert "|\n\n|" not in report


def test_linear_diagnostics_show_actual_metrics_without_claiming_cmerc_training(tmp_path):
    tables, manifest = inputs()
    tables["V0_V3_FEATURE_COMPARISON"].append({"record_type": "linear_probe", "comparison": "A_v0_v3",
        "train_n": 20, "validation_n": 5, "train_source": "v0", "evaluation_source": "v3", "scaler_source": "v0_train",
        "accuracy": .6, "weighted_f1": .55, "macro_f1": .4})
    manifest["linear_diagnostics"] = {"protocol": "Frozen Train scaler; no Test"}
    publish(tmp_path, tables, manifest)
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "| A_v0_v3 | 20 | 5 | v0 | v3 | v0_train | 0.6 | 0.55 | 0.4 |" in report
    assert "其指标不等于 CMERC 多模态性能" in report


def test_undefined_pair_metrics_stay_unavailable(tmp_path):
    tables, manifest = inputs()
    tables["V0_V3_FEATURE_COMPARISON"][0].update(n_rows=0, cosine_mean=None, linear_cka=None)
    publish(tmp_path, tables, manifest)
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "配对 0 条，cosine 均值 不可估计" in report
    assert "linear CKA 不可估计" in report


@pytest.mark.parametrize("mutation", ["id", "test"])
def test_sensitive_or_test_rows_are_rejected(tmp_path, mutation):
    tables, manifest = inputs()
    row = tables["V0_V3_FEATURE_COMPARISON"][0]
    if mutation == "id":
        row["utterance_id"] = "private"
    else:
        row["split"] = "test"
    with pytest.raises(ValueError):
        publish(tmp_path, tables, manifest)


def test_actual_distribution_geometry_and_root_judgment_are_visible(tmp_path):
    tables, manifest = inputs()
    tables["FEATURE_DISTRIBUTION"] = [
        {"record_type": "source_summary", "split": "validation", "source": "v3", "cohort": "official_v3_common",
         "n_rows": 3, "n_dimensions": 342, "coordinate_mean": 1.2, "coordinate_std": .3,
         "coordinate_minimum": -.2, "coordinate_maximum": 2., "row_l2_mean": 8., "row_l2_median": 7.5},
        {"record_type": "train_validation_shift_summary", "source": "v3", "cohort": "official_v3_common",
         "n_train": 10, "n_validation": 3, "js_divergence_mean": .012, "js_distance_mean": .1,
         "wasserstein_mean": .2, "validation_outside_train_envelope_fraction_mean": .05,
         "relative_covariance_difference": .4, "covariance_shift_status": "estimable"}]
    tables["V0_V3_FEATURE_COMPARISON"].append({"record_type": "selected_frame_track_comparison", "split": "validation",
        "cohort": "common", "n_cases": 4, "v0_geometry_verified_cases": 4, "geometry_comparable_cases": 3,
        "uncomparable_cases": 1, "matched_frames": 10, "v0_frame_matching_denominator": 12,
        "v3_frame_matching_denominator": 14, "box_iou_frame_weighted_mean": .4, "box_iou_utterance_mean": .5,
        "v0_frame_count_mean": 4., "v3_frame_count_mean": 5., "v0_selected_track_count_mean": 1., "v3_selected_track_count_mean": 2.})
    tables["UTTERANCE_ALIGNMENT_AUDIT"].append({"record_type": "geometry_alignment_summary", "split": "validation",
        "cohort": "common", "n_cases": 4, "selected_v3_tracks_with_any_sface_fallback": 2,
        "selected_v3_track_observation_sface_fallback_events": 5, "alignment_pixel_error_status": "not_estimable_no_selected_gray"})
    manifest["scientific_judgment_markdown"] = "### 五问科研判断\n\n同 crop 核验通过；统一 V3 仍需人审，尚未训练 CMERC。"
    publish(tmp_path, tables, manifest)
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "coordinate_mean" in report and "coordinate_std" in report
    assert "| validation | v3 | official_v3_common | 3 | 342 | 1.2 | 0.3 | -0.2 | 2 | 8 | 7.5 |" in report
    assert "js_divergence_mean" in report and "validation_outside_train_envelope_fraction_mean" in report
    assert "| v3 | official_v3_common | 10 | 3 | 0.012 | 0.1 | 0.2 | 0.05 | 0.4 | estimable |" in report
    assert "| validation | common | 4 | 4 | 3 | 1 | 10 | 12 | 14 | 0.4 | 0.5 |" in report
    assert "not_estimable_no_selected_gray" in report
    assert "不是人工说话人匹配率" in report
    assert "不能补成零误差" in report
    assert "own_valid 是各自不同的有效队列" in report
    assert "### 五问科研判断\n\n同 crop 核验通过" in report


def test_official_main_pair_is_prioritized_without_hiding_reference_strata(tmp_path):
    tables, manifest = inputs()
    tables["OFFICIAL_V3_FEATURE_COMPARISON"].extend([
        {"record_type": "paired_summary", "split": "validation", "cohort": "old_only", "left": "official", "right": "v0", "n_rows": 2},
        {"record_type": "paired_summary", "split": "validation", "cohort": "all_joint_valid", "left": "official", "right": "v3", "n_rows": 5}])
    publish(tmp_path, tables, manifest)
    report = (tmp_path / "FINAL_REPORT.md").read_text().split("## Official 对比：参考而非接受门槛", 1)[1]
    assert report.index("| validation | all_joint_valid | official | v3") < report.index("| validation | old_only | official | v0")
    assert "reference_only_no_acceptance_gate" in report
