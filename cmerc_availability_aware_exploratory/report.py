"""Publish aggregate, explicitly exploratory evidence without private predictions."""

import csv
import hashlib
import json
from pathlib import Path

from .protocol import STATUS, FORMAL, BASE, DATASETS, FEATURES, specs


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})


def number(value, digits=6):
    return "不可估计" if value is None else f"{value:.{digits}f}"


def metric(row, name):
    return number(row.get(name+"_mean"))+" ± "+number(row.get(name+"_std"))


def report(checkpoint):
    tables, manifest = checkpoint["tables"], checkpoint["manifest"]
    summary = tables["MODEL_COMPARISON.csv"]
    models = specs()
    lines = ["# CMERC Availability-aware E2 探索性指标筛选", "",
             f"**{STATUS}**", "", f"正式状态仍为 `{FORMAL}`，人工通过版本为 0。"
             "本轮依据用户单独授权，使用技术有效、尚未审核的签名 Validation 干扰拟合探索性 E2。"
             "不修改正式审核协议；本报告不作为最终论文效果或 Test 准入结论。", "",
             "## 研究结论", ""]
    for dataset in DATASETS:
        full = [r for r in summary if r["dataset"]==dataset and r["scope"]=="full_validation" and r["model"] in models]
        qualifying = [r for r in full if r["descriptive_gain"] and not models[r["model"]]["sensitivity"]]
        single = [r["model"] for r in qualifying if r["family"]=="single"]
        modal = [r["model"] for r in qualifying if r["family"]=="modality_group"]
        lines += [f"### {dataset}", "",
                  "满足预设描述性标准的单指标："+("、".join(single) if single else "无")+"。",
                  "满足同样标准的模态组："+("、".join(modal) if modal else "无")+"。",
                  "其余通过的主方案："+("、".join(r["model"] for r in qualifying if r["family"] not in {"single","modality_group"}) or "无")+"。", ""]
        full_row = next(r for r in full if r["model"]=="Full_E2")
        lines += ["Full E2 相对相同路由 Bias-only：ΔBrier="+number(full_row.get("delta_brier_vs_matched_bias_mean"))
                  +"，ΔNLL="+number(full_row.get("delta_nll_vs_matched_bias_mean"))+"；改善 Seed 为 "
                  +str(full_row["brier_improved_seeds"])+"/5、"+str(full_row["nll_improved_seeds"])+"/5。"
                  +("达到探索性描述性标准。" if full_row["descriptive_gain"] else "未达到预设标准，不支持因特征更多而优先保留。"), ""]
        pairs = [r for r in tables["COMBINATION_COMPARISON.csv"] if r["dataset"]==dataset and r["descriptive_gain"]]
        lines += ["在相同有效键上，相对预先指定参照通过双指标/4-of-5 标准的比较："
                  +("；".join(r["model"]+" 优于 "+r["comparator"] for r in pairs) or "无")+"。", ""]
    lines += ["以上‘通过’仅指与匹配 Bias-only 的 Brier/NLL 均值同时下降、各至少 4/5 Seed 改善。"
              "它不代表统计显著、人工标签保持性已通过或未来 Test 性能保证。不同模态路由的绝对误差不能直接用于给模态排名；"
              "应结合相同路由的配对增益与完整 Validation 上的实际影响。", "",
              "## 冻结设计与数据", "",
              "- 仅 IEMOCAP、MELD Canonical Validation，原五 Seed 20261203–20261207。IEMOCAP 647 条中 1 条原标签未知，"
              "保留在私有可用性 Manifest，但不虚构 r0；完整可评价集合为 646 条、12 个 Dialogue。MELD 为 1109 条、114 个 Dialogue。",
              "- 原始 Clean C0 与 r0 直接来自冻结 CMERC Validation 导出。r0=1(Clean Top-1==Ground Truth)，绝不使用 Corrupted 正确性。",
              "- Text 只用 Adjective mild；Audio 只用冻结主条件 pitch_p1、pitch_m1、timbre_mild；Visual 只用旧 V0 的 occlusion_20、blur_sigma2。"
              "不引入 POS 统计假想版本或 V2/V3 恢复样本。",
              "- E1 直到全部 E2 拟合、内层选择和 OOF 预测完成后才读取，独立计算已有 OOF 对照；不是特征、监督或选择信号。", "",
              "| 数据集 | Canonical | Text | Audio | V0 Visual | 至少一路技术有效 | 全部无效 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        rows = [r for r in tables["MODALITY_AVAILABILITY.csv"] if r["dataset"]==dataset and r["seed"]==20261203]
        modal = {r["pattern"]:r["n_utterances"] for r in rows if r["type"]=="modality_union"}
        none = next(r["n_utterances"] for r in rows if r["type"]=="exclusive_pattern" and r["pattern"]=="NONE")
        n=rows[0]["canonical_denominator"]
        lines.append(f"| {dataset} | {n} | {modal['text']} | {modal['audio']} | {modal['visual']} | {n-none} | {none} |")
    lines += ["", "全部八种可用性组合及未知标签分母见 MODALITY_AVAILABILITY.csv；逐组合效果见 AVAILABILITY_STRATIFIED_METRICS.csv。"
              "技术有效不等于正式审核有效。", "",
              "## 指标定义与模型", "",
              "固定条件内先等权聚合物理版本，再等权聚合模态实际存在的主条件。不同辅助强度不混入。",
              "JS 是完整概率分布的自然对数 JS 散度；D_pred=C0−mean(q[Clean Top-1])；"
              "μ=mean[1(argmax q≠Clean Top-1)×max(q)]；δ_signed=C0−mean(max(q))。"
              "δ_absolute 在相应有符号聚合之后取绝对值，不改成先取绝对值再平均。D 与 μ 不是同一指标。", "",
              "预先指定 12 个单指标、4 个指标组、3 个模态组、3 个组合和 Full E2，共 23 个主方案；"
              "另有 Text/Audio/Visual δ_absolute 单指标及 δ_absolute-only，共 4 个敏感性方案。"
              "Full 固定使用 JS/D_pred/μ/δ_signed×三模态共 12 个指标，不重复加入 absolute。"
              "所有模型在读取结果前已固定，没有依据外层留出标签筛选组合或 Full 特征。报告中的排序只是探索性描述。", "",
              "P=sigmoid(logit(C0)+b+Σm_jw_jz_j)。一个方案在一个数据集/模型 Seed/外层训练折中只有一套共享参数，"
              "T、A、V 及其组合共用；可用性 mask 仅控制行为项与路由，不作为可训练输入。无 Availability-only 模型。"
              "缺失原始特征保留 NaN 与显式 mask；掩码项在求和中的零贡献不作为观测参与均值/标准差。", "",
              "当前方案至少一路选中指标有效才进入 E2，否则精确回退原始 C0；训练目标只计算进入路由的训练话语。"
              "Bias-only 必须用同一路由的训练集合和回退规则。为此复用四种路由对照：Any、Text、Audio、Visual；"
              "这些是不同方案的匹配截距对照，不是按 T/TA/TAV 等模式分别训练的校准器。", "",
              "## 验证与拟合", "",
              "外层 Leave-One-Dialogue-Out，内层 3-Fold Dialogue。所有模型和 Seed 使用同一个由完整可评价话语的 Dialogue 大小确定的分组。"
              "训练折有效观测独立拟合每个特征的标准化；无训练观测的特征禁用，不能读取留出统计量。"
              "常量训练特征标准化为零。Binary Brier+0.5×L2×||w||²，截距不正则。"
              "L2 候选 IEMOCAP 0.03/0.1/0.3，MELD 0.003/0.01/0.03，内层 routed Brier 选参；精确平局取较大 L2。"
              "保留历史两个确定性起点（零与训练集 Bias 解），取已收敛最低目标。logit 数值截断 ε=1e-15；回退 C0 不截断。", "",
              "任何 routed 训练折缺正确性类别、规定内层折无 routed 留出观测或优化不收敛，都显式标记整模型不可估计，"
              "不改分组、不悄悄丢折。完整参数保留私有，公开仅聚合系数稳定性、匿名折设计与回执哈希。", ""]
    for dataset in DATASETS:
        for scope, title in (("full_validation","完整 Validation"),("active_subset","方案实际有效子集")):
            lines += [f"## {dataset}：{title}", "",
                      "Brier/NLL 为五 Seed 均值±样本标准差；Δ 为方案减去匹配 Bias-only，负数更好。其余指标及每 Seed 见 CSV。", "",
                      "| 方案 | n | Brier | NLL | ΔBrier | ΔNLL | 改善 Seed B/N | 预设增益 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
            for row in summary:
                if row["dataset"]!=dataset or row["scope"]!=scope:
                    continue
                lines.append("| "+" | ".join([row["model"],str(row["n_evaluable"]),metric(row,"brier"),metric(row,"nll"),
                    number(row.get("delta_brier_vs_matched_bias_mean")),number(row.get("delta_nll_vs_matched_bias_mean")),
                    f"{row['brier_improved_seeds']}/5 · {row['nll_improved_seeds']}/5",
                    ("通过" if row["descriptive_gain"] else "未通过") if row["model"] in models else "对照"])+" |")
    lines += ["", "## 稳定性和解释边界", "",
              "COEFFICIENT_STABILITY.csv 同时给出每 Seed 的折内系数均值/标准差/符号比例，以及五 Seed 折均值的均值/标准差和同号 Seed 数。"
              "近零阈值为 |w|≤1e-8。系数来自训练折标准化单位，方向是控制 C0 及同模型其它指标后的条件方向，"
              "不等于因果模态重要性；高度相关特征和掩码模式均可能改变系数方向。折重叠、五 Seed 共享 Dialogue，"
              "本轮不以折数或 Seed 数构造独立样本显著性检验。", "",
              "所有达到或未达到增益标准的结果都仍需逐版本人工标签保持性审核后复验。"
              "本轮只检验未审核技术资产下的 Clean 校准预测增量，不能证明扰动语义合理、V0 目标脸匹配正确或可泛化到 Test。"
              "Test 全程封存，尚无进入 Test 的正式准入结论。", "",
              "## 执行和验证", "", "```json", json.dumps(manifest["verification"], ensure_ascii=False,indent=2), "```", "",
              "仅提交新代码、测试、聚合表和来源哈希；未上传逐样本标签/概率/特征、原始媒体、模型权重或大型缓存。"
              "没有 CMERC/E1/DenseFace 重训或前向，没有生成新干扰或提取新特征。", ""]
    if manifest.get("research_interpretation_markdown"):
        lines += [manifest["research_interpretation_markdown"], ""]
    return "\n".join(lines).rstrip()+"\n"


def publish(output, checkpoint, repo):
    output,repo=Path(output).resolve(),Path(repo).resolve()
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in checkpoint["tables"].items():
        write_csv(output/name,rows)
    (output/"FINAL_REPORT.md").write_text(report(checkpoint))
    dump(output/"DATA_SOURCE_MANIFEST.json",checkpoint["manifest"])
    dump(output/"EXPLORATORY_STATUS.json",{"status":STATUS,"formal_human_review_status":FORMAL,
        "formal_approved_versions":0,"exploratory_fitting_authorized":True,"formal_protocol_modified":False,
        "final_claim_allowed":False,"test_accessed":False,"visual":"V0","base_commit":BASE})
    dump(output/"FOLD_DESIGN.json",{"status":STATUS,"datasets":checkpoint["fold_designs"]})
    paths=[p for p in output.iterdir() if p.name!="SHA256_MANIFEST.json"]
    package=repo/"cmerc_availability_aware_exploratory"
    paths+=list(package.glob("*.py"))+[package/"README.md",package/"PROTOCOL.json"]
    dump(output/"SHA256_MANIFEST.json",{"algorithm":"sha256","files":{str(p.relative_to(repo)):sha(p.read_bytes()) for p in sorted(paths)}})
