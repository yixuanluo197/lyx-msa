"""Reconcile the frozen MELD Validation masks and separately staged visual probes."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

BASE_COMMIT = "c800fb7683876a7c3695ac8a6dc3cd8d2fd38a7c"
EXPECTED_ROWS = 1109
PENDING = "PENDING_HUMAN_REVIEW"
CONDITIONS = ("occlusion_20", "blur_sigma2")
SEEDS = tuple(range(20261203, 20261208))
IDENTITY = ("dialogue_id", "utterance_id", "source_utterance_index")
REPO = Path(__file__).resolve().parents[1]


def require(ok, error):
    if not ok:
        raise ValueError(error)


def digest(path):
    with Path(path).open("rb") as stream:
        target = sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            target.update(part)
    return target.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def key(record):
    values = tuple(record[name] for name in IDENTITY)
    require(all(type(v) is int or (isinstance(v, str) and v.isdecimal()) for v in values),
            "Expected a MELD integer utterance identity")
    return tuple(int(v) for v in values)


def keyed(rows):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result and row.get("dataset", "MELD") == "MELD"
                and row.get("split", "validation") == "validation", "Duplicate or non-Validation row")
        result[identity] = row
    return result


def bool_flag(row, name):
    value = row[name]
    require(type(value) is bool, f"{name}: expected a real boolean")
    return value


def masks(rows, names):
    return {name: {identity for identity, row in rows.items() if bool_flag(row, name)} for name in names}


def reconcile(baseline, matching, probes):
    base, match, probe = map(keyed, (baseline, matching, probes))
    require(base and base.keys() == match.keys() and probe.keys() <= base.keys(), "Validation row mismatch")
    bm = masks(base, ("raw_visual_valid", "downstream_visual_valid", "template_covered", "text_valid", "audio_valid",
                      "visual_occlusion_20_valid", "visual_blur_sigma2_valid"))
    mm = masks(match, ("v0_valid", "v2_valid"))
    require(bm["raw_visual_valid"] == mm["v0_valid"], "V0 replay differs from the original frozen mask")
    require(bm["downstream_visual_valid"] <= bm["raw_visual_valid"]
            and all(bm[name] == bm["downstream_visual_valid"]
                    for name in ("visual_occlusion_20_valid", "visual_blur_sigma2_valid")),
            "Historical visual perturbation masks differ from signed downstream coverage")

    new = mm["v2_valid"] - mm["v0_valid"]
    lost = mm["v0_valid"] - mm["v2_valid"]
    require(probe.keys() <= new, "Restored visual probes must be isolated from every V0 row")
    pm = masks(probe, tuple(f"{cond}_valid" for cond in CONDITIONS))
    reached = {cond: pm[f"{cond}_valid"] for cond in CONDITIONS}
    history = {cond: bm[f"visual_{cond}_valid"] for cond in CONDITIONS}
    new_any = reached[CONDITIONS[0]] | reached[CONDITIONS[1]]
    new_both = reached[CONDITIONS[0]] & reached[CONDITIONS[1]]
    for identity, row in probe.items():
        require(row["status"] == PENDING, "A technical probe cannot claim manual approval")
        require(row["scope"] == "recovered_visual_shadow", "Mixed prediction lanes")
        for condition in CONDITIONS:
            reason = row[f"{condition}_reason"]
            require(isinstance(reason, str) and bool(reason) != (identity in reached[condition]),
                    "Inconsistent technical probe validity and reason")
        require(not any(identity in m for m in history.values()), "Restored visual must not replace historical pairs")
    local_rows = []
    for identity, row in base.items():
        candidate = match[identity]
        require(row["speaker"] == candidate["speaker"], "Speaker mismatch between baseline and matcher")
        recovered = probe.get(identity)
        occlusion, blur = CONDITIONS
        local_rows.append({
            **dict(zip(IDENTITY, identity, strict=True)),
            "dataset": "MELD", "split": "validation", "speaker": row["speaker"],
            "raw_visual_valid": row["raw_visual_valid"], "original_downstream_visual_valid": row["downstream_visual_valid"],
            "original_missing_reason": row["raw_missing_reason"], "original_template_covered": row["template_covered"],
            "official_cache_nonzero": row["official_visual_nonzero"], "expanded_template_approved": False,
            "text_mild_valid": row["text_valid"], "audio_primary_valid": row["audio_valid"],
            "v0_valid": candidate["v0_valid"], "v0_reason": candidate["v0_reason"],
            "v1_valid": candidate.get("v1_valid"), "v1_status": PENDING,
            "v2_valid": candidate["v2_valid"], "v2_reason": candidate["v2_reason"],
            "v3_valid": candidate.get("v3_valid"), "v3_status": PENDING,
            "v2_matcher_newly_accepted": identity in new,
            "historical_occlusion_20_valid": identity in history[occlusion],
            "historical_blur_sigma2_valid": identity in history[blur],
            "restored_shadow_attempted": recovered is not None, "restored_shadow_visual_valid": identity in new_any,
            "restored_occlusion_20_valid": identity in reached[occlusion],
            "restored_blur_sigma2_valid": identity in reached[blur],
            "restored_occlusion_20_reason": recovered[f"{occlusion}_reason"] if recovered else None,
            "restored_blur_sigma2_reason": recovered[f"{blur}_reason"] if recovered else None,
            "recovered_human_review_status": PENDING if identity in new else "NOT_ENROLLED_IN_RECOVERY",
            "coverage_lane": "historical_pair" if identity in history[occlusion] else
                             "recovered_visual_shadow" if identity in new_any else "no_valid_visual_response",
        })
    return {"base": base, "match": match, "baseline_masks": bm, "raw_v2": mm["v2_valid"],
            "new_raw": new, "lost_raw": lost, "reached": reached, "history": history,
            "new_any": new_any, "new_both": new_both, "attempted": set(probe), "local_rows": local_rows}


def availability_rows(result):
    bm = result["baseline_masks"]
    historical = set.union(*result["history"].values())
    text, audio = bm["text_valid"], bm["audio_valid"]
    stages = (
        ("frozen_historical", historical, "FROZEN"),
        ("published_historical_plus_v2_technical_shadow", historical | result["new_any"], PENDING),
    )
    counts = []
    for name, visual, status in stages:
        sets = {"T": text, "A": audio, "V": visual}
        metrics = {**sets, "T_and_A": text & audio, "T_and_V": text & visual, "A_and_V": audio & visual,
                   "T_and_A_and_V": text & audio & visual, "T_or_A_or_V": text | audio | visual}
        for condition, selected in metrics.items():
            counts.append({"dataset": "MELD", "split": "validation", "stage": name, "metric": condition,
                           "utterances": len(selected), "dialogues": len({key[0] for key in selected}), "status": status})
    return counts


def coverage_rows(result):
    history = set.union(*result["history"].values())
    n = len(result["base"])
    new_raw, lost = len(result["new_raw"]), len(result["lost_raw"])
    both, visual = len(result["new_both"]), len(result["new_any"])
    config = (
        ("V0", "original_templates_sync_0.15", len(result["baseline_masks"]["raw_visual_valid"]), 0, 0,
         len(history), 0, 0, "FROZEN_BASELINE"),
        ("V1", "expanded_train_templates_sync_0.15", None, None, None, None, None, 0, PENDING),
        ("V2", "original_templates_sync_0.10", len(result["raw_v2"]), new_raw, lost, len(history) + visual,
         both, 0, "TECHNICAL_SHADOW_PENDING_HUMAN_REVIEW"),
        ("V3", "expanded_templates_and_review_approved_sync", None, None, None, None, None, 0, PENDING),
    )
    return [
        {"dataset": "MELD", "split": "validation", "policy": policy, "method": method, "denominator": n,
         "raw_matcher_accepted": raw, "raw_coverage_pct": round(100 * raw / n, 6) if raw is not None else None,
         "raw_added_vs_v0": added, "raw_lost_vs_v0": removed,
         "technical_perturbation_covered": tech,
         "technical_coverage_pct": round(100 * tech / n, 6) if tech is not None else None,
         "new_both_visual_conditions_valid": added_both, "new_human_approved": human,
         "status": status}
        for policy, method, raw, added, removed, tech, added_both, human, status in config
    ]


def read_stage(private, stage):
    folder = private / stage
    receipt = read_json(folder / "receipt.json")
    rows = folder / "rows.jsonl"
    require(receipt["rows_sha256"] == digest(rows), f"{stage}: stage rows differ from receipt")
    require(receipt["dataset"] == "MELD" and receipt["split"] == "validation" and receipt["test_accessed"] is False,
            f"{stage}: expected a MELD Validation receipt")
    return [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines() if line], receipt


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_report(data, availability, matcher, templates, probe):
    size = len(data["base"])
    raw0, raw2 = len(data["baseline_masks"]["raw_visual_valid"]), len(data["raw_v2"])
    old = len(data["history"][CONDITIONS[0]])
    shadow, added, lost = len(data["new_any"]), len(data["new_raw"]), len(data["lost_raw"])
    restored_total = old + shadow
    new_both = len(data["new_both"])
    score = {(r["stage"], r["metric"]): r["utterances"] for r in availability}
    comparisons = (
        "T_and_A", "T_and_V", "A_and_V", "T_and_A_and_V", "T_or_A_or_V",
    )
    shown = ("T ∩ A", "T ∩ V", "A ∩ V", "T ∩ A ∩ V", "T ∪ A ∪ V")
    rejection_counts = Counter(row["raw_missing_reason"] for row in data["base"].values() if row["raw_missing_reason"])
    added_roles = Counter(data["base"][i]["speaker"] for i in data["new_raw"])
    mask_compatible = sum(data["base"][i]["official_visual_nonzero"] for i in data["new_raw"])
    pairs = sum(run["technical_prediction_changes"][condition]["valid_predictions"]
                for run in probe["seeds"].values() for condition in CONDITIONS)
    max_replay_error = max(run["clean_replay_max_probability_error"] for run in probe["seeds"].values())
    potential = templates["validation_missing_template_by_candidate_status"][PENDING]
    lines = [
        "# MELD 视觉干扰覆盖扩展审计",
        "",
        "`PRIMARY_MODEL=CMERC` · `MELD Canonical Validation` · `PENDING_HUMAN_REVIEW`",
        "",
        f"冻结 V0 的原始视觉覆盖为 {raw0}/{size}（{raw0/size:.2%}），历史下游以及原视觉干扰共同覆盖为 "
        f"{old}/{size}（{old/size:.2%}）。V2 在同一批话语上只将音画同步阈值从 0.15 调至 0.10，"
        f"匹配器接受 {raw2}/{size}（{raw2/size:.2%}），增加 {added} 条、失去 {lost} 条。"
        f"新增匹配按角色统计为 {'、'.join(f'{role} {count}' for role, count in added_roles.most_common())}。",
        "",
        "| 方案 | 原始匹配覆盖 | 技术干扰覆盖 | 审核状态 |",
        "| --- | ---: | ---: | --- |",
        f"| V0 原模板、0.15 | {raw0} | {old} | 历史冻结 |",
        "| V1 扩展模板、0.15 | 待审 | 待审 | 缺少新增角色人工身份确认 |",
        f"| V2 原模板、0.10 | {raw2} | {restored_total}（含 {shadow} 条隔离技术探针） | PENDING_HUMAN_REVIEW |",
        "| V3 扩展模板及通过盲审的同步策略 | 待审 | 待审 | 等待两项独立准入 |",
        "",
        f"原重建的 {size-raw0} 条拒绝原因为 "
        + "、".join(f"`{name}` {n} 条" for name, n in rejection_counts.most_common()) + "。"
        f"另外 {raw0-old} 条重建有效话语在原下游共同视觉掩码中无效。",
        "",
        f"V2 同时改变了 {matcher['v2_changed_incumbent_crops']} 条原已接受话语的裁剪序列，本轮继续复用这些话语的历史资产。"
        f"{added} 条新增匹配中 {mask_compatible} 条满足旧下游共同视觉掩码，旧掩码下的理论覆盖为 {old + mask_compatible} 条。",
        "",
        f"Canonical Train 已备审 {templates['candidate_clips']} 段视频，"
        f"{templates['roles_with_two_distinct_candidate_dialogues']} 个角色各有至少两个对话参考，涉及 {potential} 条缺模板的 Validation 话语。"
        "已确认的新模板为 0，V1 和 V3 的实际覆盖仍待核验。",
        "",
        f"在冻结运行环境中复跑 {matcher['diagnostics']['replayed_cases']} 段实际视频，裁剪与签名归档逐位一致。"
        f"新盲审材料共 {matcher['review_count']} 个样本，按历史接受、新增接受、仍被拒绝分层。"
        "历史 0.10 确认审查保留原始点位失配及原先未通过的决定。独立人工审核仍待完成，新晋正式话语数为 0。",
        "",
        "## 恢复视觉后的干扰",
        "",
        f"新增候选中 {len(data['attempted'])} 条进入隔离技术探针，{shadow} 条至少一个条件有效，"
        f"{new_both} 条通过两个条件。原 {old} 条按历史配对复用，无新掩码覆盖。",
        f"两种条件在五个 Seed 上共完成 {pairs} 组配对前向。新增探针的原始 Clean 签名重放最大概率差为 {max_replay_error:.3g}。",
        "恢复探针的 Clean 和 Corrupted 使用一致的恢复轨迹与视觉掩码。"
        "私有预测保留签名的原始 Clean C0、Top-1 和正确性，同时分开记录恢复的变化与随后像素干扰的变化。"
        "技术通过且分布完全一致属于有效观测。恢复探针与历史预测分开保存。",
        "",
        "## 与既有文本和音频的覆盖",
        "",
        "| 范围 | 冻结覆盖 | 保留冻结覆盖并加入技术探针 |",
        "| --- | ---: | ---: |",
        *[f"| {name} | {score['frozen_historical',metric]} | "
          f"{score['published_historical_plus_v2_technical_shadow',metric]} |"
          for metric, name in zip(comparisons, shown, strict=True)],
        "",
        "右列用于估计技术覆盖。只有独立盲审通过的恢复话语才进入有监督的新队列。"
        "模板仅从 Canonical Train 挑选待审材料。覆盖、复验及配对范围限定在 Canonical Validation。",
        "",
        "[覆盖表](COVERAGE_COMPARISON.csv) · [拒绝原因](REJECTION_REASON_ANALYSIS.csv) · "
        "[身份模板](SPEAKER_TEMPLATE_AUDIT.md) · [盲审](MATCHER_BLIND_REVIEW.md) · "
        "[技术 QC](VISUAL_PERTURBATION_QC.csv) · [模态覆盖](MODALITY_AVAILABILITY_SUMMARY.csv)",
    ]
    return "\n".join(lines) + "\n"


def generate(private, reports):
    stage = {name: read_stage(private, name) for name in ("baseline", "matcher", "probe")}
    templates = read_json(private / "templates" / "receipt.json")
    require(templates["approved_new_templates"] == 0, "Report needs verification for newly admitted templates")
    data = reconcile(*(stage[name][0] for name in ("baseline", "matcher", "probe")))
    require(len(data["base"]) == EXPECTED_ROWS and len(data["baseline_masks"]["raw_visual_valid"]) == 445
            and len(data["baseline_masks"]["downstream_visual_valid"]) == 421
            and len(data["attempted"]) == len(data["new_raw"]), "Coverage reconciliation is incomplete")
    availability = availability_rows(data)
    matcher, probe = (stage[name][1] for name in ("matcher", "probe"))
    require(matcher["review_status"] == PENDING and matcher["human_verified_new_utterances"] == 0,
            "Blind review receipt is outside the pending expansion protocol")
    require(probe["phase"] == "full" and probe["scope"] == "recovered_visual_shadow"
            and sorted(map(int, probe["seeds"])) == list(SEEDS)
            and probe["E1_used"] is False and probe["E2_fit"] is False and probe["training_runs"] == 0,
            "Unexpected frozen probe execution protocol")
    require(all(len(data["reached"][condition]) == probe["passed_utterances_by_condition"][condition]
                for condition in CONDITIONS), "Probe receipt totals differ from the coverage manifest")
    report = summarize_report(data, availability, matcher, templates, probe)
    with (reports / "FINAL_REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
    write_csv(reports / "COVERAGE_COMPARISON.csv", coverage_rows(data))
    write_csv(reports / "MODALITY_AVAILABILITY_SUMMARY.csv", availability)
    qc = reports / "VISUAL_PERTURBATION_QC.csv"
    qc_bytes = qc.read_bytes()
    if b"\r\n" in qc_bytes:
        qc.write_bytes(qc_bytes.replace(b"\r\n", b"\n"))
    private_rows = private / "MELD_VALIDATION_VISUAL_AVAILABILITY.jsonl"
    with private_rows.open("x", encoding="utf-8") as stream:
        for row in data["local_rows"]:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(reports / "DATA_SOURCE_MANIFEST.json", {
        "base_commit": BASE_COMMIT, "PRIMARY_MODEL": "CMERC", "dataset": "MELD", "split": "validation",
        "seed_count": 5, "test_accessed": False, "training": False, "e1_run": False,
        "historical_assets_modified": False,
        "human_review_status": PENDING,
        "stage_receipts": {name: {"sha256": digest(private / name / "receipt.json"),
                                  "rows_sha256": bundle[1]["rows_sha256"]}
                           for name, bundle in stage.items()},
        "train_template_receipt_sha256": digest(private / "templates" / "receipt.json"),
        "train_blind_review_zip_sha256": templates["review_zip_sha256"],
        "validation_blind_review_protocol_sha256": matcher["review_protocol_sha256"],
        "validation_blind_review_packet_sha256": matcher["review_packet_sha256"],
        "baseline_source_sha256": stage["baseline"][1]["source_sha256"],
        "probe_checkpoints_sha256": {seed: run["checkpoint_sha256"] for seed, run in probe["seeds"].items()},
        "local_manifest_sha256": digest(private_rows),
        "local_manifest_rows": EXPECTED_ROWS,
        "output_sha256": {path.name: digest(path) for path in sorted(reports.iterdir())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    private = args.private.resolve()
    require(private.name == "meld_visual_coverage_expansion" and private.parent.name == "local"
            and private.parent.parent.name == "formal_modality_interference", "Unexpected private output location")
    generate(private, REPO / "reports/meld_visual_coverage_expansion")


if __name__ == "__main__":
    main()
