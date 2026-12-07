"""Validate public audit denominators, coverage interpretation, and integrity."""

import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import pytest

from .report import FIELDS, FIVE_POS, FOCUS_POS, TABLES, publish, render_report


POS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SPACE", "SYM", "VERB", "X")


def data():
    tables = {stem: [] for stem in TABLES}
    for dataset, n, denominator in (("IEMOCAP", 647, 7668), ("MELD", 1109, 9519)):
        for pos in POS:
            record = {key: 0 for key in FIELDS["POS_COVERAGE_SUMMARY"]}
            record.update(dataset=dataset, pos=pos, utterances=n,
                          nonpunct_nonspace_total_tokens=denominator, pos_token_count=2,
                          nonpunct_nonspace_pos_tokens=1, token_share_nonpunct_nonspace=1 / denominator,
                          utterances_with_pos=2, pos_utterance_coverage=2 / n,
                          mean_pos_tokens_per_utterance=2 / n, technical_eligible_tokens=1,
                          technical_eligible_utterances=1, technical_utterance_coverage=1 / n,
                          human_review_status="PENDING_HUMAN_REVIEW", formal_interference_validity="NOT_ASSESSED")
            tables["POS_COVERAGE_SUMMARY"].append(record)
            tables["POS_BY_EMOTION"].append({**record, "emotion": "unknown"})
            for kind in ("raw_pos", "nonpunct_nonspace", "technical_eligible"):
                for bucket in ("0", "1", "2", "3", "4", "5+"):
                    tables["POS_K_DISTRIBUTION"].append({"dataset": dataset, "pos": pos,
                        "count_type": kind, "k_bucket": bucket, "utterances": n if bucket == "0" else 0,
                        "total_utterances": n, "utterance_fraction": 1. if bucket == "0" else 0.})
        for cohort in ("all_validation", "no_pos_adj", "no_eligible_adj"):
            for size in range(1, 6):
                for combo in combinations(FIVE_POS, size):
                    record = {key: 0 for key in FIELDS["POS_COMBINATION_COVERAGE"]}
                    record.update(dataset=dataset, cohort=cohort, pos_combination="+".join(combo),
                        cohort_utterances=n, total_validation_utterances=n,
                        pos_union_utterances=10, pos_union_coverage=10 / n,
                        technical_union_utterances=5, technical_union_coverage=5 / n,
                        technical_union_coverage_of_all_validation=5 / n,
                        additional_technical_utterances_vs_adj=0 if combo == ("ADJ",) else 3,
                        n_pos_types=size, human_review_status="PENDING_HUMAN_REVIEW",
                        formal_interference_validity="NOT_ASSESSED")
                    tables["POS_COMBINATION_COVERAGE"].append(record)
    return tables


def test_publish_exact_public_files_and_sha_inventory(tmp_path):
    tables = data()
    publish(tmp_path, tables, {"historical_adj_reconciliation": {"status": "matched"}})
    assert {p.name for p in tmp_path.iterdir()} == {"FINAL_REPORT.md", "DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json", *(f"{name}.csv" for name in TABLES)}
    manifest = json.loads((tmp_path / "SHA256_MANIFEST.json").read_text())
    assert manifest["algorithm"] == "sha256"
    repo = Path(__file__).resolve().parents[1]
    for path, digest in manifest["files"].items():
        assert Path(path).name != "SHA256_MANIFEST.json"
        assert sha256((repo / path).read_bytes()).hexdigest() == digest
    proof = json.loads((tmp_path / "DATA_SOURCE_MANIFEST.json").read_text())
    assert proof["semantic_validity"] == "not_assessed"
    assert proof["human_review_status"] == "PENDING_HUMAN_REVIEW"
    assert proof["historical_adj_reconciliation"]["status"] == "matched"


def test_report_keeps_raw_and_filtered_counts_and_pos18(tmp_path):
    tables = data()
    publish(tmp_path, tables, {})
    report = (tmp_path / "FINAL_REPORT.md").read_text()
    assert report.count("| SPACE |") == 2
    assert sum(line.startswith("| SCONJ |") for line in report.splitlines()) == 2
    assert "| ADJ | 2 | 1 |" in report
    assert "完整源 Validation 647 条话语" in report
    assert "非标点、非空白 token 分母为 7668" in report
    assert "| IEMOCAP | unknown | 647 |" in report
    assert "|\n\n|" not in report
    assert FOCUS_POS == ("ADJ", "VERB", "NOUN", "PROPN", "ADV", "INTJ", "PRON", "AUX", "DET", "ADP", "CCONJ", "SCONJ")


def test_recommendations_do_not_claim_semantic_validity():
    report = render_report(data(), {})
    assert "保护所有 advmod" in report
    assert "技术覆盖低不表示 ADV 缺失" in report
    assert "不是已生成扰动版本数 K" in report
    assert "历史 291 条未审核编辑不用于计算" in report
    assert "集合差" in report
    assert "不能用组合覆盖数直接减 ADJ 覆盖数" in report
    assert "semantic_validity=not_assessed" in report


def test_unknown_private_fields_are_rejected_before_upload(tmp_path):
    tables = data()
    tables["POS_COVERAGE_SUMMARY"][0]["utterance_id"] = "private"
    with pytest.raises(ValueError, match="Unexpected or missing aggregate fields"):
        publish(tmp_path, tables, {})


def test_summary_denominator_mismatch_is_rejected():
    tables = data()
    tables["POS_COVERAGE_SUMMARY"][0]["utterances"] = 646
    with pytest.raises(ValueError, match="complete Validation denominator"):
        render_report(tables, {})


def test_31_combinations_are_preserved_in_csv(tmp_path):
    publish(tmp_path, data(), {})
    with (tmp_path / "POS_COMBINATION_COVERAGE.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 3 * 31
    selected = [r for r in rows if r["dataset"] == "IEMOCAP" and r["cohort"] == "no_eligible_adj"]
    assert len({r["pos_combination"] for r in selected}) == 31
    assert "ADJ+VERB+NOUN+ADV+INTJ" in {r["pos_combination"] for r in selected}


def test_emotion_coverage_is_descriptive_and_intj_peak_does_not_authorize_masking():
    tables = data()
    for dataset in ("IEMOCAP", "MELD"):
        source = {r["pos"]: r for r in tables["POS_COVERAGE_SUMMARY"] if r["dataset"] == dataset}
        for emotion, verb_rate, intj_rate in (("sad", .6, .1), ("excited", .8, .4)):
            for pos, rate in (("ADJ", .3), ("VERB", verb_rate), ("NOUN", .5), ("INTJ", intj_rate)):
                tables["POS_BY_EMOTION"].append({**source[pos], "emotion": emotion, "technical_utterance_coverage": rate})
    report = render_report(tables, {})
    assert "VERB 技术覆盖范围为 60.00%–80.00%" in report
    assert "各情绪均高于对应 ADJ" in report
    assert "sad 的 10.00% 到 excited 的 40.00%" in report
    assert "只作描述" in report
    assert "ADJ、VERB、NOUN、INTJ 的逐情绪技术覆盖率" in report
    assert "| IEMOCAP | sad | 647 | 30.00% | 60.00% | 50.00% | 10.00% |" in report
    assert "覆盖高也不能据此选择功能词" in report
    assert "此风险是语言学推断，尚未人工验证" in report


def test_maximum_coverage_intj_combination_remains_high_semantic_risk():
    tables = data()
    for row in tables["POS_COMBINATION_COVERAGE"]:
        if row["cohort"] == "no_eligible_adj" and row["pos_combination"] == "VERB+INTJ":
            row["additional_technical_utterances_vs_adj"] = 300
            row["technical_union_utterances"] = 300
            row["technical_union_coverage"] = 300 / row["cohort_utterances"]
    report = render_report(tables, {})
    assert "一至两类候选里 VERB+INTJ 的技术增量覆盖最高" in report
    assert "覆盖最高不使其成为优先直接遮蔽方案" in report
    assert "五类全集相对去掉 ADV 的四类并集仅新增" in report


def test_verification_uses_actual_evidence_and_limits_the_scope():
    report = render_report(data(), {"verification": {
        "tests": {"passed": 32, "failed": 0}, "data_checks": {"source_files_sha_verified": 46}}})
    assert "32 passed、0 failed" in report and "46 份来源文件" in report
    assert "不代表重复运行了归档实验或全仓库模型测试" in report
    assert "不是所有 POS 的上限或人工有效率上限" in report
