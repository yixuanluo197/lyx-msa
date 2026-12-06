"""Check cohort-matched scientific comparisons and publication integrity."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from cmerc_behavior_indicator_screening.protocol import SEEDS
from .report import aggregate, publish


def records(cohort="common", gain=True):
    rows = []
    for i, seed in enumerate(SEEDS):
        for method, shift in (("logit_bias", 0.), ("A_js_text", -.01 if gain and i < 4 else .001)):
            rows.append({"dataset": "IEMOCAP", "cohort": cohort, "seed": seed, "method": method,
                         "experiment": "A" if method.startswith("A_") else "reference", "status": "OK",
                         "n_utterances": 214, "n_dialogues": 12, "brier": .2 + shift,
                         "nll": .6 + shift, "ece": .1 + shift, "auroc": .7 - shift, "auprc": .8 - shift})
    return rows


def test_pairing_never_crosses_cohorts():
    data = records() + records("text_full", gain=False)
    for r in data:
        if r["cohort"] == "text_full":
            r["brier"] += .3
    enriched, summary = aggregate(data)
    common = next(r for r in summary if r["cohort"] == "common" and r["method"] == "A_js_text")
    other = next(r for r in summary if r["cohort"] == "text_full" and r["method"] == "A_js_text")
    assert common["descriptive_gain"] is True
    assert common["improved_brier_seeds"] == 4
    assert other["descriptive_gain"] is False
    assert other["delta_brier_vs_bias_mean"] == pytest.approx(.001)
    assert len(enriched) == 20


def test_incomplete_or_not_estimable_seed_cannot_pass():
    data = records()
    data[-1]["status"] = "not_estimable"
    data[-1]["brier"] = None
    _, summary = aggregate(data)
    row = next(r for r in summary if r["method"] == "A_js_text")
    assert row["improved_brier_seeds"] == 4
    assert row["paired_brier_seeds"] == 4
    assert row["descriptive_gain"] is False
    _, truncated = aggregate(records()[:-2])
    assert all(r["descriptive_gain"] is False for r in truncated)


def test_duplicate_method_seed_is_rejected():
    data = records()
    with pytest.raises(ValueError, match="Repeated"):
        aggregate(data + [data[0]])


def test_sample_standard_deviation_and_auc_direction():
    enriched, summary = aggregate(records())
    row = next(r for r in summary if r["method"] == "A_js_text")
    assert row["brier_sd"] == pytest.approx(.004919349550499538)
    assert row["improved_auroc_seeds"] == 4
    assert enriched[1]["delta_auroc_vs_bias"] == pytest.approx(.01)


def test_publish_integrity_and_no_sample_payload(tmp_path):
    diagnostics = {name: [{"dataset": "IEMOCAP", "aggregate": 1}]
                   for name in ("FEATURE_ASSOCIATION", "CONDITION_DIAGNOSTICS", "COEFFICIENT_STABILITY", "CALIDIST_COMPONENTS")}
    summary = publish(tmp_path, records(), [{"fold": 0, "coefficients": [.1]}], diagnostics,
                      {"test_accessed": False, "validation_only": True})
    inventory = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())
    assert inventory["algorithm"] == "sha256"
    assert not any(Path(name).name == "SHA256_MANIFEST.json" for name in inventory["files"])
    repo = Path(__file__).resolve().parents[1]
    for name, digest in inventory["files"].items():
        assert sha256((repo / name).read_bytes()).hexdigest() == digest
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "PENDING_HUMAN_REVIEW" in report
    assert "不能作为五个独立统计样本" in report
    assert "δ-absolute 使用汇总 δ 的绝对值" in report
    assert "达到预设描述性增益" in report
    assert "|\n\n|" not in report
    assert "## 每 Seed 配对改善\n\n" in report
    assert "| 数据集 | 队列 | 模型 | Seed | Δ Brier | Δ NLL | 状态 |\n| ---" in report
    assert len(summary) == 2


def test_bias_comparison_rejects_changed_sample_counts():
    data = records()
    data[1]["n_utterances"] = 215
    with pytest.raises(ValueError, match="matching cohort counts"):
        aggregate(data)


def test_cross_seed_coefficient_summary_is_distinct(tmp_path):
    rows = [{"dataset": "IEMOCAP", "cohort": "common", "seed": seed,
             "method": "A_js_text", "feature": "js_text", "coefficient_mean": .1 + i * .1,
             "coefficient_sd": .02} for i, seed in enumerate(SEEDS)]
    publish(tmp_path, records(), [], {"COEFFICIENT_STABILITY": rows}, {})
    import csv
    with (tmp_path / "COEFFICIENT_STABILITY.csv").open() as stream:
        result = list(csv.DictReader(stream))
    aggregate_row = next(r for r in result if r["record_type"] == "across_seed_means")
    assert aggregate_row["seed"] == "all"
    assert float(aggregate_row["coefficient_mean"]) == pytest.approx(.3)
    assert float(aggregate_row["positive_fraction"]) == 1.
    assert float(aggregate_row["mean_within_seed_fold_sd"]) == .02
    assert len(rows) == 5  # Publishing does not mutate input diagnostics.


def test_diagnostic_tables_have_contiguous_markdown_rows(tmp_path):
    associations = [{"dataset": "IEMOCAP", "feature": "js_text", "seed": seed,
                     "pearson_clean_correct": .1,
                     "partial_pearson_controlling_logit_c0": -.2}
                    for seed in SEEDS]
    publish(tmp_path, records(), [], {"FEATURE_ASSOCIATION": associations}, {})
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "|\n\n|" not in report
    assert "| 数据集 | 特征 | Pearson vs r0 均值±SD | 控制 logit(C0) 后均值±SD | 控制后正/负 Seed |\n| ---" in report
    assert "| IEMOCAP | js_text | 0.100 ± 0.000 | -0.200 ± 0.000 | 0/5 |" in report
    assert "### 行为关联方向与控制 C0 后的剩余关联\n\n|" in report


def test_e1_comparison_is_posthoc_and_not_behavior_ranking(tmp_path):
    rows = records()
    for seed in SEEDS:
        rows.append({"dataset": "IEMOCAP", "cohort": "common", "seed": seed,
                     "method": "e1_existing_oof", "experiment": "reference", "status": "OK",
                     "n_utterances": 214, "n_dialogues": 12, "brier": .18, "nll": .5,
                     "ece": .05, "auroc": .8, "auprc": .9})
    publish(tmp_path, rows, [], {}, {})
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "仅按行为方案自身 Brier 均值排序" in report
    assert "Δ Brier=0.01220、Δ NLL=0.09220" in report
    assert "尚不能声称优于已有 Clean-only 校准" in report
    assert "数学条件独立" in report
    inventory = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())["files"]
    assert "cmerc_behavior_attribution_ablation/README.md" in inventory


def test_two_dataset_js_d_table_is_not_interrupted_by_comparison_bullets():
    from .report import _diagnostic_sections
    diagnostics = {"CONDITION_DIAGNOSTICS": [
        {"dataset": dataset, "feature": f"js_{mode}", "other_feature": f"d_{mode}",
         "record_type": "feature_correlation", "pearson": .5}
        for dataset in ("IEMOCAP", "MELD") for mode in ("text", "audio", "visual")]}
    summary = [{"dataset": dataset, "cohort": "common", "method": method,
                "brier_mean": .2, "nll_mean": .6}
               for dataset in ("IEMOCAP", "MELD")
               for method in ("proposed_six_weight", "C_js_only", "C_d_only")]
    blocks = _diagnostic_sections(diagnostics, summary)
    first_bullet = next(i for i, line in enumerate(blocks) if line.startswith("- "))
    rows = [line for line in blocks[:first_bullet] if line.startswith(("| IEMOCAP", "| MELD"))]
    assert len(rows) == 6
    assert sum(line.startswith("- ") for line in blocks) == 4


def test_report_states_e1_training_cohort_boundary(tmp_path):
    publish(tmp_path, records(), [], {}, {})
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "IEMOCAP 646、MELD 1109" in text
    assert "训练队列和校准族不同" in text
    assert "不是纯特征贡献结论" in text
    assert "并非要求所有物理条件均被接受" in text


def test_verification_report_keeps_skips_explicit(tmp_path):
    manifest = {"verification": {"full_unit_suite": {"passed": 794, "failed": 0, "skipped": 5,
        "subtests_passed": 11, "skips": ["Four CUDA-only tests skipped", "parselmouth missing"]},
        "focused_final_regression": {"passed": 63, "failed": 0},
        "run": {"completed_metrics": 300, "anonymous_fold_records": 11580, "not_estimable_metrics": 0,
                "baseline_replay_max_absolute_metric_difference": 0.0}}}
    publish(tmp_path, records(), [], {}, manifest)
    text = (tmp_path / "FINAL_REPORT.md").read_text()
    assert "794 passed、0 failed、5 skipped" in text
    assert "跳过项：Four CUDA-only" in text
    assert "缺少 parselmouth 未执行" in text
    assert "[VERIFICATION.json](VERIFICATION.json)" in text
    assert "最终聚焦回归：63 passed、0 failed" in text
