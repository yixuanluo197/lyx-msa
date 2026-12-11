"""Publish aggregate reconstruction evidence without treating acceptance as accuracy."""

import csv
from hashlib import sha256
import json
from pathlib import Path


REVIEW = "PENDING_HUMAN_REVIEW"
METHODS = ("original", "sync010", "talknet", "light_asd", "combined")
PUBLIC = ("FINAL_REPORT.md", "METHOD_COMPARISON.csv", "COVERAGE_COMPARISON.csv",
          "FAILURE_RECOVERY_ANALYSIS.csv", "MATCHING_QUALITY_AUDIT.md", "VISUAL_FEATURE_MANIFEST.json",
          "SHA256_MANIFEST.json")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


def _write_json(path, value):
    path.write_text(_json(value) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows({key: _json(value) if isinstance(value, (dict, list, tuple)) else value
                       for key, value in row.items()} for row in rows)


def _percent(value):
    return "未估计" if value is None else f"{float(value):.2%}"


def _table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |",
                      *("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |" for row in rows)])


def _order(row):
    method = row.get("method", "")
    return (row.get("split", ""), METHODS.index(method) if method in METHODS else len(METHODS), method)


def _incident(manifest):
    return manifest.get("access_incident") or {
        "status": "DISCLOSED",
        "action": "Asset-location wildcard script parsed two Test-named JSON files with json.loads and printed top-level keys only",
        "files": ["features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_ONLY.json",
                  "features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_LABELS.json"],
        "nested_test_values_absent": "cannot_guarantee",
        "used_for_candidates_thresholds_or_evaluation": False,
        "followup_access_scope": "Explicit Train/Validation whitelist only",
    }


def _quality(quality):
    """Keep human estimates unavailable when there are no completed annotations."""
    out = dict(quality)
    annotations = out.get("annotations_received", 0)
    completed = out.get("reviewers_completed", 0)
    estimate = out.get("manual_estimate")
    denominator = estimate.get("n", estimate.get("denominator")) if isinstance(estimate, dict) else None
    no_labels = annotations == 0 or annotations is None or completed == 0 or denominator == 0
    if no_labels:
        out["manual_estimate"] = {"status": "not_estimable", "estimate": None, "confidence_interval": None,
                                  "reason": "No human matching annotations received"}
    out["manual_status"] = "not_estimable" if no_labels else out.get("manual_status", REVIEW)
    out["human_review_status"] = REVIEW
    out["reviewers_completed"] = completed
    out["automatic_agreement_is_matching_accuracy"] = False
    return out


def _quality_report(quality):
    quality = _quality(quality)
    annotations = quality.get("annotations_received", 0)
    reviewers = quality.get("reviewers_completed", 0)
    lines = ["# 人脸—说话人匹配质量审计", f"`{REVIEW}`",
             f"收到的人工标注：{annotations}；完成审阅者：{reviewers}。人工匹配估计状态：`{quality['manual_status']}`。",
             "当前没有足够人工审核时，匹配正确率和可靠覆盖均不可估计，不计算置信区间。"
             "技术接受率、检测器分数、ASD score、跨方法 agreement 与匹配正确率是不同量，不能互换。",
             "## 盲审样本与人工证据", "```json\n" + _json({
                 "blind_sample_counts": quality.get("blind_sample_counts", {}),
                 "annotations_received": annotations, "reviewers_completed": reviewers,
                 "manual_estimate": quality.get("manual_estimate"),
             }) + "\n```",
             "## 技术诊断", "```json\n" + _json(_quality_technical_view(quality)) + "\n```",
             *_history_sections(quality, {}),
             "ASD raw logit 不等于概率或匹配正确率；本轮未建模时间 offset，拒绝码不能作为真实同步失败证据。"
             "缺 target 模板的候选没有目标正向身份确认，需在盲审中特别记录误认正在说话他人的风险。",
             "盲审应独立判断是否跟踪到当前说话人、说话期间脸部是否可见、轨迹是否切到他人以及 DenseFace 输入质量，"
             "并区分原共同 mask 与新加入样本。自动一致性只能帮助安排审阅层次，不能充当人工真值。",
             "缺媒体可由文件和解码证据确认。除有直接证据的缺媒体外，拒绝原因代码只代表算法的观测结果，"
             "不能证明该话语真实不可恢复、说话人始终不可见或候选一定是错人；这些结论需要人工审阅。",
             "检测/跟踪候选包络只描述当前方法观测到的范围，不是实际可恢复性的严格上界：模型可能漏检，观测轨迹也可能属于他人。真实可恢复上限仍未知。可靠覆盖还要求人工确认说话人与脸的匹配及下游特征有效性；"
             "本轮人工审阅未完成时，可靠覆盖保持未评估。"]
    return "\n\n".join(lines) + "\n"


def _coverage_findings(coverage, recovery=(), manifest=None):
    manifest = manifest or {}
    lines = []
    targets = manifest.get("protocol", {}).get("targets", {})
    for split in sorted({r["split"] for r in coverage}):
        block = [r for r in coverage if r["split"] == split]
        ready = {r["method"]: r for r in block if r.get("accepted") is not None and r.get("total")}
        original, combined = ready.get("original"), ready.get("combined")
        if not ready:
            lines.append(f"- {split}：缺少可比较的完成覆盖结果，不能判断目标是否达到。")
            continue
        total = next(iter(ready.values()))["total"]
        target = targets.get(split)
        if target is None and (split, total) in (("train", 9989), ("validation", 1109)):
            target = {"train": 7992, "validation": 888}[split]
        if original and target is not None:
            needed, rejected = max(target - original["accepted"], 0), total - original["accepted"]
            rate = _percent(needed / rejected) if rejected else "不适用"
            lines.append(f"- {split}：从 original {original['accepted']}/{total} 到努力目标 {target}/{total}，"
                         f"在不丢失原接受样本时至少需新增 {needed} 条，即 {rejected} 条原拒绝中的 {rate}。")
        if combined:
            lines.append(f"- {split} combined：技术接受 {combined['accepted']}/{total}（{_percent(combined.get('coverage'))}）；"
                         f"新增 {combined.get('new_vs_original', '未记录')}、丢失 {combined.get('lost_vs_original', '未记录')}，"
                         f"保留原接受 {combined.get('retained_original', '未记录')} 条，保留率 {_percent(combined.get('retention_rate'))}。"
                         "原样本保留来自策略，不是新增匹配证据。")
            if target is not None:
                gap = target - combined["accepted"]
                if gap > 0:
                    lines.append(f"  combined 距努力目标仍缺 {gap} 条；本轮没有达到该 split 的技术数量目标。")
                else:
                    lines.append(f"  combined 达到技术数量目标，超出 {abs(gap)} 条；人工正确性与可靠覆盖仍未估计。")
            standalone = [ready[name] for name in ("talknet", "light_asd") if name in ready]
            if standalone:
                strongest = min(standalone, key=lambda r: (-r["accepted"], _order(r)))
                delta = combined["accepted"] - strongest["accepted"]
                lines.append(f"  最强标准 frontend 单 ASD 为 {strongest['method']}，接受 {strongest['accepted']}/{total}；"
                             f"combined 与其技术接受数相差 {delta:+d} 条。差值同时包含保留旧特征、改进 frontend 和组合/对话链接路由的作用，"
                             "不能归因于单一 ASD 模型或视为正确匹配增量。")
                if all(row.get(field) is not None for row in (combined, strongest)
                       for field in ("retained_original", "new_vs_original")):
                    retention_delta = combined["retained_original"] - strongest["retained_original"]
                    new_delta = combined["new_vs_original"] - strongest["new_vs_original"]
                    lines.append(f"  总量差 {delta:+d} 条分解为保留原有效样本差 {retention_delta:+d} 条与原失败新增接受差 {new_delta:+d} 条。"
                                 "因此总量增加不能直接解释为复杂路由获得大量额外独立恢复；还需分路由贡献及人工匹配审计。")
                    if new_delta <= 0:
                        lines.append("  combined 没有比该单 ASD 新增接受更多原失败样本；保留原有效样本的策略收益须与新增恢复分开解释。")
                    if original:
                        union = original["accepted"] + strongest["new_vs_original"]
                        lines.append(f"  事后简化假设“V0 原接受保留 + {strongest['method']} 新接受”的并集为 {union}/{total}"
                                     f"（{_percent(union / total)}）。该数值仅作事后描述和下轮预注册待验假设，"
                                     "不是本轮新增正式方法或特征导出，也不代表更高匹配准确率；不能据确认结果重新挑选方案。")
        else:
            lines.append(f"- {split}：combined 完整结果尚不可估计，不以其它方法的完成结果填补。")
        assets = manifest.get("asset_coverage", {}).get(split, {})
        official = assets.get("official_valid")
        if official is not None:
            ratio = _percent(official / total)
            lines.append(f"  旧 official-AND 口径的代数覆盖上限为 official_valid {official}/{total}（{ratio}）："
                         "任意 rebuilt mask 与 official 的交集均不可能超过此数。这是 mask 定义的上限，不是真实恢复性的上限。")
            if combined:
                lines.append(f"  combined 旧共同 mask 实际接受 {combined.get('original_common_mask_accepted', '未记录')}/{total}"
                             f"（{_percent(combined.get('original_common_mask_coverage'))}），与独立新 mask 分开评价。")
            if target is not None and official < target:
                lines.append(f"  official_valid 比数量目标少 {target - official} 条，旧交集口径即使 rebuilt 全部接受也达不到该目标。")
    validation = [r for r in recovery if r.get("split") == "validation" and r.get("method") == "combined"]
    if validation:
        lines.append("Validation 原拒绝类别的实际技术恢复如下；每行分母是该原拒绝类别，不等于真实不可见或不可恢复数：")
        lines.append(_table(("原拒绝类别", "原失败数", "combined 技术恢复", "仍拒绝", "恢复率"),
            [(r.get("baseline_reason", "未记录"), r.get("n_original_failure", "未记录"), r.get("n_recovered", "未记录"),
              r.get("remaining_rejected", "未记录"), _percent(r.get("recovery_rate")))
             for r in sorted(validation, key=lambda r: (-r.get("n_original_failure", 0), r.get("baseline_reason", "")))]))
    lines.append("这些结果描述当前规则的技术接受，不估计匹配正确性。人工真值为零时，即使技术数量提高，"
                 "仍保持 PENDING_HUMAN_REVIEW，可靠覆盖和真实可恢复上限未知。")
    return lines


def _technical_rows(quality):
    technical = quality.get("technical_diagnostics", quality.get("automated_diagnostics", {}))
    return technical.get("by_split", []) if isinstance(technical, dict) else []


def _frontend_sections(quality, manifest):
    rows = _technical_rows(quality)
    lines = ["## 标准与改进 frontend 的观测诊断"]
    if rows:
        lines.append(_table(("Split", "已记录 frontend", "检测到脸", "任意可用轨迹", "标准轨迹", "改进轨迹", "原拒绝但有轨迹", "当前缺媒体"),
            [(r.get("split", "未记录"), r.get("frontend_observed_cases", "未记录"), r.get("any_face_detection_observed", "未记录"),
              r.get("any_usable_track_observed", "未记录"), r.get("standard_usable_track_observed", "未记录"),
              r.get("improved_usable_track_observed", "未记录"), r.get("original_failure_with_any_usable_track", "未记录"),
              r.get("missing_original_media_current_asset_count", "未记录")) for r in rows]))
    else:
        lines.append("尚无标准/改进 frontend 的完整可比较计数，不以缺失值当作零或推断改进有效。")
    lines.append("标准与改进 frontend 的检测分辨率、抽帧间隔和轨迹关联规则以冻结 PROTOCOL.json 为准。"
                 "有轨迹不等于目标说话人匹配正确；改进 frontend 与组合路由若同时改变，技术覆盖差不能归因于某一个组件。"
                 "这些是观测数量对比，不是人脸匹配准确率。")
    specific = manifest.get("frontend_comparison")
    if specific:
        lines.append("```json\n" + _json(specific) + "\n```")
    return lines


def _recovery_sections(recovery):
    rows = [r for r in recovery if r.get("acceptance_subreasons") or r.get("rejection_subreasons")]
    if not rows:
        return []
    return ["### 恢复与未恢复的技术子原因",
            _table(("Split", "方法", "原拒绝原因", "重新接受子原因", "仍拒绝子原因", "当前缺媒体数", "真实不可恢复数"),
                   [(r.get("split", "未记录"), r.get("method", "未记录"), r.get("baseline_reason", "未记录"),
                     json.dumps(r.get("acceptance_subreasons", {}), ensure_ascii=False, sort_keys=True),
                     json.dumps(r.get("rejection_subreasons", {}), ensure_ascii=False, sort_keys=True),
                     r.get("missing_original_media_current_asset_count", "未记录"),
                     "未估计" if r.get("real_unrecoverable_count") is None else r["real_unrecoverable_count"])
                    for r in sorted(rows, key=lambda r: (_order(r), r.get("baseline_reason", "")))]),
            "子原因按技术流程分类，真实不可恢复数缺失保持未估计；不把所有拒绝类别合并为不可恢复事实。"]




def _quality_technical_view(quality):
    technical = quality.get("technical_diagnostics", {})
    if not isinstance(technical, dict):
        return technical
    return {key: value for key, value in technical.items() if key != "historical_matcher_diagnostics"}


def _scalar(value):
    return "未定义" if value is None else f"{float(value):.3f}"


def _history_sections(quality, manifest):
    technical = quality.get("technical_diagnostics", {})
    historical = technical.get("historical_matcher_diagnostics") if isinstance(technical, dict) else None
    historical = historical or manifest.get("historical_matcher_diagnostics")
    if not historical:
        return []
    n = historical.get("historical_diagnostic_cases", "未记录")
    population = historical.get("canonical_validation_cases", "未记录")
    gains = historical.get("archived_v2_gain_cases_in_subset", "未记录")
    changed = historical.get("archived_changed_incumbent_cases_in_subset", "未记录")
    lines = ["## 已有 Validation 诊断子集：同步与身份细分",
             f"复用已签名的 {n} 例历史 Validation 诊断，来自 {population} 条完整队列中的选定子集；"
             f"其中包括 {gains} 例旧 V2 新增、{changed} 例已接受样本的裁剪改变及其余盲审对照。"
             "选择依赖旧方法结果和审核分层，不是随机或完整队列；不能将该子集的同步、恢复、一致性或质量比例外推到全部 Validation。"
             "本轮未重新运行旧 matcher，原始档案与来源哈希见 VISUAL_FEATURE_MANIFEST.json。"]
    cross = historical.get("case_acceptance_cross", [])
    if cross:
        lines.append(_table(("旧 V0 接受", "旧 V2 接受", "新 combined 接受", "子集话语数"),
            [(r.get("v0_accepted"), r.get("v2_accepted"), r.get("new_combined_accepted"), r.get("n_cases")) for r in cross]))
    tracks = historical.get("historical_track_decision_sync_cross", [])
    if tracks:
        lines.append(_table(("旧 arm", "旧轨迹决策", "新 combined 接受", "轨迹数", "涉及话语", "旧 sync 中位数", "sync<.10", ".10≤sync<.15", "sync≥.15", "sync未定义", "target cosine中位数"),
            [(r.get("arm"), r.get("historical_track_decision"), r.get("new_combined_accepted"), r.get("n_tracks"), r.get("n_cases"),
              _scalar((r.get("av_sync") or {}).get("median")), (r.get("sync_bands") or {}).get("below_0_10", "未记录"),
              (r.get("sync_bands") or {}).get("0_10_to_below_0_15", "未记录"),
              (r.get("sync_bands") or {}).get("at_least_0_15", "未记录"), r.get("av_sync_undefined_tracks", "未记录"),
              _scalar((r.get("identity_target_cosine") or {}).get("median"))) for r in tracks]))
        lines.append("这些是历史 8 Hz matcher 轨迹事件：同一句可贡献多条轨迹和决策，各行涉及话语数相互重叠，不能跨行相加当作人数/独立样本。"
                     "旧 sync 分数和 target cosine 只是机器诊断，不是同步真值或身份正确率。历史 lag 单位是 8 Hz 帧（秒=帧/8），"
                     "记录过旧 lag 不等于本轮建模了时间 offset 或已纠正同步。没有当前人工真值，子集匹配准确率仍不可估计。")
    return lines


def _reason_normalization(manifest):
    correction = manifest.get("diagnostic_reason_normalization")
    if not correction:
        return []
    return ["### 诊断原因的归一化说明",
            "部分 combined 拒绝条目的 worker 末次原因是 ASD_ACTIVE_TRACK；这表示局部单模型/shot 条件通过，"
            "不表示最终 accepted=True。汇总副本把此类拒绝原因归一为 INCOMPLETE_MODEL_CONSENSUS，"
            "保留原 worker 原因与每模型/shot 决策，且不改变接受布尔值或私有原缓存。",
            "```json\n" + _json(correction) + "\n```"]


def _source_files(package):
    """Inventory code/configuration recursively while excluding private runtime trees."""
    excluded = {"private", "local", "cache", "caches", "__pycache__", "weights", "runtime", "artifacts", "outputs", "runs"}
    output = []
    for path in package.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(package)
        if any(part.lower() in excluded for part in relative.parts[:-1]) or any(part.startswith(".") for part in relative.parts):
            continue
        if path.suffix.lower() not in {".py", ".md", ".json"} and path.name != "README":
            continue
        if path.suffix.lower() != ".py" and any(token in path.stem.lower() for token in ("private", "cache")):
            continue
        output.append(path)
    return sorted(output)


def _verification(manifest):
    value = manifest.get("verification")
    if not value:
        return []
    return ["## 验证记录", "```json\n" + _json(value) + "\n```"]


def render_report(methods, coverage, recovery, manifest, quality):
    lines = ["# MELD 视觉重建 V3：实际 ASD 与技术覆盖审计", f"`Train/Validation only candidate scope` · `{REVIEW}`",
             "本轮比较 original、sync010、TalkNet、Light-ASD 与组合选择。报告以实际方法执行状态、可追溯权重与源代码、"
             "技术接受和人工审核证据分别说明完成度；没有人工标注时不把接受数解释为匹配正确数。",
             "## 当前结果", *_coverage_findings(coverage, recovery, manifest),
             "努力目标为 Train 7992/9989、Validation 888/1109。目标用于衡量重建进展，不能通过放宽质量标准、"
             "把拒绝样本机械纳入或改写匹配事实来达成。达到技术数量目标也不等于达到可靠覆盖目标。",
             "## 方法与固定处理边界",
             _table(("方法", "模型/实现", "状态", "实际处理 clips", "技术接受/备注"),
                    [(r.get("method", "未记录"), r.get("model", r.get("implementation", "见 CSV")), r.get("status", "未记录"),
                      r.get("applied_clips", "未记录"), r.get("acceptance", r.get("notes", "见来源清单")))
                     for r in sorted(methods, key=_order)]),
             "完整预处理、源码/权重哈希和执行状态保留在 METHOD_COMPARISON.csv 与 VISUAL_FEATURE_MANIFEST.json。"
             "固定 DenseFace 输出维度为 342，不重新训练；ASD 采用 16 kHz 音频和 25 fps 视频，TalkNet/Light-ASD 沿用记录的官方 AVA 权重。"
             "资产可用、模型下载、实际执行与成功产出是不同状态，模型未实际运行不能按成功方法报告。",
             "官方实现和预训练模型分别来自 [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) 与 "
             "[Light-ASD](https://github.com/Junhua-Liao/Light-ASD)。两项目说明其对应 AVA 预训练权重来源。"
             "本轮实际使用的 commit、权重文件及 SHA-256 以来源清单为准，不能用项目网站存在替代下载/运行核验。"
             "两种 ASD 都使用 AVA 预训练权重，共享训练域使错误可能相关；双模型 agreement 不等于两个独立人工确认，也不是正确率。",
             "[MELD 官方来源](https://github.com/declare-lab/MELD)说明其素材来自 Friends；"
             "[AVA 官方来源](https://research.google.com/ava/)说明 ActiveSpeaker 使用 AVA v1.0 视频，AVA 源素材为电影片段。"
             "这一区别不能代替穷尽的内容和身份去重。本轮未完成源素材/角色身份的穷尽交叉核查，不声称 AVA 与 MELD 零重叠或训练来源独立；"
             "潜在来源重叠仍是限制，也不能把尚未证实的风险写成已确认污染。",
             "## 覆盖比较：旧共同 mask 与独立新 mask",
             _table(("Split", "方法", "全部话语", "独立技术接受", "独立覆盖率", "旧共同 mask 接受", "旧共同覆盖率",
                     "新增", "丢失", "保留原接受", "保留率", "official-zero 新接受"),
                    [(r["split"], r["method"], r["total"], r.get("accepted", "未记录"), _percent(r.get("coverage")),
                      r.get("original_common_mask_accepted", "未记录"), _percent(r.get("original_common_mask_coverage")),
                      r.get("new_vs_original", "未记录"), r.get("lost_vs_original", "未记录"), r.get("retained_original", "未记录"),
                      _percent(r.get("retention_rate")), r.get("official_zero_newly_accepted", "未记录"))
                     for r in sorted(coverage, key=_order)]),
             "combined 中原接受样本 100% 保留若成立，来自 retain_original_features 的构造策略：沿用已有 V0 特征，"
             "并非通过 ASD 或人工重新认证原匹配。保留率不代表 100% 正确率，也不为当前媒体可用性作担保。",
             "独立新 mask 描述每个方法自己的接受队列。旧共同 mask 保持原官方有效性与重建有效性的交集口径，"
             "不能把旧交集与新队列的绝对指标当作同样本比较。official 为零而新方法接受的样本单列，并不因被接受就自动视为恢复正确。",
             "Dialogue development/confirmation 分组独立的是本轮候选规则开发、冻结确认与盲审；确认组不反过来重选阈值。"
             "旧角色模板沿用既有冻结 Train 资产，本轮没有重建它们，不能把 Train confirmation 称为对所有历史身份模板完全未见。"
             "各方法分层计数保留在覆盖 CSV，缺失分层不从总数推算。",
             "target 模板缺失时，当前 frontend 只能提供 ASD 活跃度和轨迹线索，没有目标的正向身份确认；"
             "强已知竞争者冲突 guard 需要 target 模板存在才能计算目标与竞争者差值，不能将其视为无模板样本的身份保证。"
             "因此新增队列可能包含正在说话的他人，必须在人工审阅中特别分层。",
             *_frontend_sections(quality, manifest),
             "## 原失败的恢复与未解决项",
             _table(("Split", "方法", "原拒绝原因", "新状态/原因", "原失败数", "技术恢复数"),
                    [(r.get("split", "未记录"), r.get("method", "未记录"), r.get("baseline_reason", "未记录"),
                      r.get("new_reason", "未记录"), r.get("n_original_failure", "未记录"), r.get("n_recovered", "未记录"))
                     for r in sorted(recovery, key=lambda r: (_order(r), r.get("baseline_reason", ""), r.get("new_reason", "")))]),
             *_recovery_sections(recovery),
             *_reason_normalization(manifest),
             *_history_sections(quality, manifest),
             "拒绝码是模型和处理流程的技术诊断。可确定的缺媒体与需人工判断的错人、不可见、弱嘴部运动必须区分，"
             "不能从算法拒绝码直接断言‘真实不可恢复’。没有人工证据时，所谓恢复只指技术重新接受。",
             "## 人工匹配质量与可靠覆盖",
             f"收到人工标注 {quality.get('annotations_received', 0)}，完成审阅者 {quality.get('reviewers_completed', 0)}；"
             f"人工估计状态 `{_quality(quality)['manual_status']}`。详见 [MATCHING_QUALITY_AUDIT.md](MATCHING_QUALITY_AUDIT.md)。",
             "ASD raw score/logit 不是概率，也不是校准后的正确率；自动 agreement 不作为正确率。"
             "本轮没有时间 offset 搜索/补偿模型，因此仍拒绝不能直接解释为真实音画不同步或目标不可见。"
             "当前未完成人工审核时，匹配准确率、置信区间与可靠覆盖均不计算，"
             f"结论保持 `{REVIEW}`。候选更多只能支持机械观测范围扩大，不能证明真实可恢复比例提高。",
             "## 访问事件与后续白名单",
             "资产定位子任务的通配脚本曾用 json.loads 读取 "
             "`features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_ONLY.json` 与 `FINAL_TEST_LABELS.json`，"
             "随后仅打印顶层 key。解析已读取文件内容，无法保证嵌套字段不含 Test 数值，因此本报告不声称 Test 完全未访问。"
             "没有 Test 媒体、特征或标签档案用于本轮候选、阈值或评价；后续文件访问限制在明确 Train/Validation 白名单。",
             "```json\n" + _json(_incident(manifest)) + "\n```",
             *(["## 本轮研究判断", manifest["scientific_judgment_markdown"]]
               if manifest.get("scientific_judgment_markdown") else []),
             "## 科学判断与下一步",
             "优先保留来源可核验、实际运行并能保留原有效样本的方法。新增队列须经分层盲审，特别核查 official-zero、新增/丢失样本及方法分歧。"
             "当前技术覆盖与机器评分不足以证明某 ASD 方法匹配更准或下游情感特征更可靠。"
             "数量目标的实际缺口和各原拒绝类别恢复数已在本报告开头逐项列出；本轮结论仅限于技术队列变化，先补人工证据再判断可靠覆盖。"
             "当前检测/轨迹包络不是实际可恢复上限的严格估计，真实不可见比例和真实可恢复上限均保持未知。",
             "不上传媒体、人脸裁剪、身份向量、模型权重或逐样本敏感记录。公共产物仅为必要代码、测试、聚合统计与匿名来源摘要。",
             *_verification(manifest), "## 交付文件",
             "[方法](METHOD_COMPARISON.csv) · [覆盖](COVERAGE_COMPARISON.csv) · [失败恢复](FAILURE_RECOVERY_ANALYSIS.csv) · "
             "[人工审计](MATCHING_QUALITY_AUDIT.md) · [特征来源](VISUAL_FEATURE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)"]
    return "\n\n".join(lines) + "\n"


def publish(output, methods, coverage, recovery, manifest, quality):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    received = {r["method"] for r in methods}
    if received != set(METHODS) or len(methods) != len(METHODS):
        raise ValueError("Expected exactly original, sync010, talknet, light_asd and combined methods")
    _write_csv(output / "METHOD_COMPARISON.csv", methods)
    _write_csv(output / "COVERAGE_COMPARISON.csv", coverage)
    _write_csv(output / "FAILURE_RECOVERY_ANALYSIS.csv", recovery)
    (output / "FINAL_REPORT.md").write_text(render_report(methods, coverage, recovery, manifest, quality), encoding="utf-8")
    (output / "MATCHING_QUALITY_AUDIT.md").write_text(_quality_report(quality), encoding="utf-8")
    provenance = {**manifest, "human_review_status": REVIEW, "access_incident": _incident(manifest),
                  "matching_quality_audit": _quality(quality),
                  "public_output_sha256": {name: sha256((output / name).read_bytes()).hexdigest() for name in PUBLIC
                                           if name not in ("VISUAL_FEATURE_MANIFEST.json", "SHA256_MANIFEST.json")}}
    _write_json(output / "VISUAL_FEATURE_MANIFEST.json", provenance)
    repo = Path(__file__).resolve().parents[1]
    files = [output / name for name in PUBLIC if name != "SHA256_MANIFEST.json"]
    files.extend(_source_files(Path(__file__).parent))
    inventory = {}
    for path in files:
        try:
            key = str(path.resolve().relative_to(repo))
        except ValueError:
            key = str(path.resolve())
        inventory[key] = sha256(path.read_bytes()).hexdigest()
    _write_json(output / "SHA256_MANIFEST.json", {"algorithm": "sha256", "files": inventory})
