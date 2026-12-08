"""Aggregate-only publication after root-controlled parameter/prediction seals.

Figure contract: a two-panel quantitative grid compares five frozen Test
calibrators with the reliability diagonal. Fifteen-bin sums are pooled across
five Seeds descriptively; neither improvement nor independent-Seed uncertainty
is assumed. SVG uses editable text and a visible unreviewed-status annotation.
"""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from .protocol import STATUS, FORMAL, DATASETS, SEEDS, COLUMNS


TEST_MODELS = ("E0", "E1", "Piecewise_Bias", "Logit_E2", "Piecewise_E2")
MODEL_LABELS = {"E0": "E0", "E1": "E1", "Piecewise_Bias": "Piecewise Bias",
                "Logit_E2": "Logit E2", "Piecewise_E2": "Piecewise E2"}
FORBIDDEN_COLUMNS = {"dialogue_id", "utterance_id", "source_utterance_index", "label", "labels",
                     "r0", "c0", "clean_probs", "corrupted_probs", "softmax", "raw_text", "pixels"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if FORBIDDEN_COLUMNS & set(fields):
        raise ValueError("Public tables must not contain per-utterance labels, probabilities or keys")
    if any(row.get("status") != STATUS for row in rows):
        raise ValueError("Every public result row must retain the exploratory status")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, tuple, list)) else value
                             for key, value in row.items()})


def pooled_bins(rows):
    """Validate aggregate sufficient statistics; never accept raw probabilities."""
    grouped, seen, seeds = defaultdict(lambda: [0, 0., 0.]), set(), defaultdict(set)
    for row in rows:
        if FORBIDDEN_COLUMNS & set(row) or row.get("status") != STATUS:
            raise ValueError("Reliability input must be explicitly unreviewed aggregate bins")
        dataset, model = row["dataset"], row["model"]
        index, n = int(row["bin"]), int(row["n"])
        confidence, correct = float(row["sum_confidence"]), float(row["sum_correct"])
        if (dataset not in DATASETS or model not in TEST_MODELS or not 0 <= index < 15
                or index != row["bin"] or n != row["n"] or n < 0
                or not 0 <= confidence <= n+1e-8 or not 0 <= correct <= n+1e-8):
            raise ValueError("Invalid 15-bin reliability sufficient statistics")
        identity = dataset, model, row.get("seed"), index
        if identity in seen:
            raise ValueError("Duplicate Seed/method reliability bin")
        seen.add(identity)
        if "seed" in row:
            seeds[dataset, model].add(row["seed"])
        target = grouped[dataset, model, index]
        target[0] += n; target[1] += confidence; target[2] += correct
    totals = {}
    for dataset in DATASETS:
        totals[dataset] = {}
        for model in TEST_MODELS:
            if not all((dataset, model, index) in grouped for index in range(15)):
                raise ValueError("Each dataset/method requires all 15 bins, including empty bins")
            if seeds.get((dataset, model)) and seeds[dataset, model] != set(SEEDS):
                raise ValueError("Reliability figure requires all five original Seeds")
            totals[dataset][model] = sum(grouped[dataset, model, index][0] for index in range(15))
        if len(set(totals[dataset].values())) != 1:
            raise ValueError("Reliability methods must evaluate the same full Test roster")
    return grouped, totals


def reliability_diagram(path, rows, *, preview_path=None):
    """Python/matplotlib only; figures contain aggregate post-seal counts only."""
    grouped, totals = pooled_bins(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    settings = {"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none",
                "svg.hashsalt": "cmerc-piecewise-reliability-v1", "axes.spines.top": False,
                "axes.spines.right": False, "axes.linewidth": .7, "legend.frameon": False}
    colors = {"E0": "#666666", "E1": "#7C6C9B", "Piecewise_Bias": "#8396A8",
              "Logit_E2": "#4C93A4", "Piecewise_E2": "#C17F45"}
    markers = {"E0": "o", "E1": "s", "Piecewise_Bias": "^", "Logit_E2": "D", "Piecewise_E2": "o"}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.65))
        fig.subplots_adjust(left=.09, right=.985, bottom=.26, top=.82, wspace=.24)
        for letter, dataset, ax in zip("AB", DATASETS, axes, strict=True):
            ax.plot([0, 1], [0, 1], color="#B2B2B2", lw=.8, ls="--", zorder=0)
            for model in TEST_MODELS:
                values = [grouped[dataset, model, index] for index in range(15)]
                points = [(confidence/n, correct/n) for n, confidence, correct in values if n]
                x, y = zip(*points) if points else ((), ())
                ax.plot(x, y, color=colors[model], marker=markers[model], ms=3.2,
                        lw=1.5 if model == "Piecewise_E2" else 1.05, label=MODEL_LABELS[model], alpha=.95)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean Clean confidence")
            ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{letter}  {dataset}", loc="left", fontsize=9, fontweight="medium")
            ax.text(.02, .96, f"N = {totals[dataset]['E0']:,} seed-observations", transform=ax.transAxes,
                    va="top", fontsize=6.5, color="#555555", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axes[0].set_ylabel("Clean Top-1 accuracy")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc="center", bbox_to_anchor=(.52, .13), fontsize=7)
        fig.suptitle("Frozen Test reliability: descriptive pooled bins", y=.975, fontsize=10)
        fig.text(.5, .075, STATUS, ha="center", color="#7A4D20", fontsize=7)
        fig.text(.5, .03, "15 bins pooled across five Seeds; shared Dialogues, no independent-Seed confidence intervals.",
                 ha="center", fontsize=6.5, color="#555555")
        fig.savefig(path, format="svg", metadata={"Date": None, "Title": "Exploratory frozen Test reliability",
                    "Description": STATUS+"; aggregate bins only; shared Dialogues; no iid uncertainty."})
        if preview_path is not None:
            fig.savefig(preview_path, format="png", dpi=160)
        plt.close(fig)
    svg_path = Path(path)
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines())+"\n")
    return totals


def number(value, digits=6):
    return "不可估计" if value is None else f"{value:.{digits}f}"


def metric(row, name):
    return number(row.get(name+"_mean"))+" ± "+number(row.get(name+"_std"))


def yes(value):
    return "达到" if value else "未达到"


def _seed_pair(rows, dataset, left, right):
    selected = {model: {row["seed"]: row for row in rows
                       if row["dataset"] == dataset and row["model"] == model
                       and row["scope"] == "full_validation"} for model in (left, right)}
    if not all(set(group) == set(SEEDS) for group in selected.values()):
        return None
    result = {}
    for name in ("brier", "nll"):
        if any(selected[model][seed].get(name) is None for model in (left, right) for seed in SEEDS):
            return None
        values = [selected[left][seed][name]-selected[right][seed][name] for seed in SEEDS]
        result[name] = sum(values)/len(values)
        result[name+"_improved"] = sum(value < 0 for value in values)
    return result


def report_text(tables, frozen, manifest):
    validation, tests = tables.get("VALIDATION_COMPARISON.csv", []), tables.get("TEST_COMPARISON.csv", [])
    validation_seed = tables.get("PER_SEED_VALIDATION.csv", [])
    lines = ["# CMERC 双向分段行为校准：Validation 验证与一次性探索性 Test", "",
             f"**{STATUS}**", "", f"正式审核状态仍为 `{FORMAL}`。"
             "本轮使用尚未人工审核的技术有效干扰资产，结果不能作为正式标签保持性或最终效果声明。", "",
             "## 研究问题与冻结结果", ""]
    for dataset in DATASETS:
        entry = frozen["datasets"][dataset]
        selection = entry.get("selection", {})
        method = entry["selected_method"]
        valid_rows = {row["model"]: row for row in validation
                      if row["dataset"] == dataset and row["scope"] == "full_validation"}
        qualifier = [name for name in ("D_only", "mu_only", "D_mu")
                     if valid_rows.get("Piecewise_"+name, {}).get("gain_vs_bias", False)]
        lines += [f"### {dataset}", "",
                  "相对同公式、同路由 Piecewise Bias-only，满足双均值下降且各至少 4/5 Seed 改善的行为方案："
                  +("、".join(qualifier) if qualifier else "无")+"。",
                  f"最终冻结 **{method}**；Validation 已验证稳定增量："
                  +( "是" if selection.get("validated_incremental_method", False) else "否")+"。"]
        if not selection.get("validated_incremental_method", False):
            lines.append("这是按预先约定保留的 D+μ 探索性候选，不代表已筛选出有效方法。")
        lines.append("")
        for name in ("D_only", "mu_only", "D_mu"):
            row = valid_rows.get("Piecewise_"+name)
            if row:
                lines.append(f"- Piecewise {name} 相对相同行为列的 Logit：ΔBrier "
                    +number(row.get("delta_brier_vs_logit_mean"))+"，ΔNLL "+number(row.get("delta_nll_vs_logit_mean"))
                    +f"；改善 Seed {row.get('brier_improved_seeds_vs_logit', 0)}/5、{row.get('nll_improved_seeds_vs_logit', 0)}/5，"
                    +yes(row.get("gain_vs_logit", False))+"描述性标准。")
        for control in ("D_only", "mu_only"):
            pair = _seed_pair(validation_seed, dataset, "Piecewise_D_mu", "Piecewise_"+control)
            if pair:
                lines.append(f"- D+μ 相对 {control} 的同队列 Validation 配对：ΔBrier "
                    +number(pair["brier"])+"、ΔNLL "+number(pair["nll"])
                    +f"；分别 {pair['brier_improved']}/5、{pair['nll_improved']}/5 Seed 改善。")
        penalties = [(str(seed), card.get("piecewise", {}).get("l2_penalty"))
                     for seed, card in sorted(entry.get("seeds", {}).items())]
        lines += ["", "冻结 L2（Seed 顺序）："+"；".join(seed+"="+str(penalty) for seed, penalty in penalties)+"。", ""]
    lines += ["## 公式、数据与验证协议", "",
              "只使用 D_T、μ_T、D_A、μ_A、D_V、μ_V。D_pred=C0−mean(q[Clean Top-1])；"
              "μ=mean[1(argmax q≠Clean Top-1)×max(q)]。二者定义不同。先在固定条件内聚合真实物理版本，"
              "再等权聚合模态实际存在的主条件，不混合其它强度。", "",
              "λ=Σm_jw_jz_j，s=sigmoid(λ−α)，β固定1。s≤0.5 时 C_E2=2sC0；"
              "s>0.5 时 C_E2=C0+(1−C0)(2s−1)。不对 C0 做 Logit 变换，不增加模态权重或归一化分母。"
              "所有选中指标均无效时精确复制原始 C0，不经过 Sigmoid 或 α。", "",
              "s=0.5 处连续且一般不可微。优化器明确处理左右导数、identity/bias 折点候选及必要的非光滑细化；"
              "不是把折点当成普通光滑点。只学习 α 与所选行为系数，标准化仅拟合训练折有效观测。"
              "缺失值保留 NaN 与显式 mask；掩码项的零贡献不冒充有效零观测。", "",
              "冻结 CMERC、两库、原五 Seed。Validation 外层 Leave-One-Dialogue-Out，内层3-Fold Dialogue，"
              "原数据集 L2 候选与 Binary Brier+L2 保持不变。所有方案使用同一 Dialogue 分组和同路由 Bias 对照。"
              "Text、Audio、Visual 独立干扰；Visual 只用 V0，本轮不扩大覆盖率、不训练 CMERC。"
              "E1 仅作独立对照，禁止进入 E2 特征、拟合或预测。", "",
              "主方案预设为 D+μ；按 Validation 增益规则允许简化，多个合格方案按平均 Brier 与预设接近阈值选择更简单者。"
              "全部不合格时仍将预设 D+μ带入探索性 Test。完整 Validation 拟合的权重、α、标准化、正则、条件、"
              "可用性及回退规则均在打开本轮 E2 Test 资产前冻结。Test 的五个模型预测封存后才读取标签评价，"
              "没有按 Test 结果重新选择、调参或改变干扰强度。", "",
              "IEMOCAP Canonical Validation 的1条未知原标签话语保留在可用性清单，但不能虚构正确性；"
              "指标以完整可评价集合为分母。Test 的 Canonical、未知标签与有效子集分母分别报告。", "",
              "## Validation：全部配对结果", "",
              "负 Δ 表示方案优于匹配对照；均值±五 Seed 样本标准差，不是标准误。", ""]
    for dataset in DATASETS:
        for scope, title in (("full_validation", "完整 Validation"), ("active_subset", "同有效队列")):
            lines += [f"### {dataset}：{title}", "",
                      "| 方法 | n | Brier | NLL | ΔBrier vs Bias | ΔNLL vs Bias | Seed改善 B/N |", "|---|---:|---:|---:|---:|---:|---:|"]
            for row in validation:
                if row["dataset"] == dataset and row["scope"] == scope:
                    lines.append("| "+" | ".join([row["model"], str(row.get("n_evaluable", "")), metric(row, "brier"), metric(row, "nll"),
                        number(row.get("delta_brier_vs_bias_mean")), number(row.get("delta_nll_vs_bias_mean")),
                        f"{row.get('brier_improved_seeds_vs_bias', 0)}/5 · {row.get('nll_improved_seeds_vs_bias', 0)}/5"])+" |")
    lines += ["", "## 一次性探索性 Test", "",
              "以下完整 Test 和有效子集均在参数/预测封存后评价。ECE15、AUROC、AUPRC 与每个 Seed 均公开；"
              "AUROC/AUPRC 的正类为 Clean Top-1 正确。缺少必要类别或空子集时保留不可估计值，不补零。", ""]
    for dataset in DATASETS:
        for scope, title in (("full_test", "完整 Test"), ("active_subset", "有效子集")):
            lines += [f"### {dataset}：{title}", "",
                      "| 方法 | n | Brier | NLL | ECE15 | AUROC | AUPRC |", "|---|---:|---:|---:|---:|---:|---:|"]
            selected = [row for row in tests if row["dataset"] == dataset and row["scope"] == scope]
            for model in TEST_MODELS:
                for row in selected:
                    if row["model"] == model:
                        lines.append("| "+" | ".join([model, str(row.get("n_evaluable", "")), *[metric(row, name) for name in ("brier", "nll", "ece15", "auroc", "auprc")]])+" |")
            final = next((row for row in selected if row["model"] == "Piecewise_E2"), None)
            if final:
                lines += ["", "| 最终 Piecewise E2 相对 | ΔBrier | ΔNLL | 改善 Seed B/N |", "|---|---:|---:|---:|"]
                for reference in ("E0", "E1", "Piecewise_Bias", "Logit_E2"):
                    lines.append("| "+" | ".join([reference, number(final.get(f"delta_brier_vs_{reference}_mean")),
                        number(final.get(f"delta_nll_vs_{reference}_mean")),
                        f"{final.get('brier_improved_seeds_vs_'+reference, 0)}/5 · {final.get('nll_improved_seeds_vs_'+reference, 0)}/5"])+" |")
                lines += ["", "| Canonical话语 | 可评价话语 | 技术有效Canonical | 未知标签 | 上调比例 | 下调比例 | 原值比例 |", "|---:|---:|---:|---:|---:|---:|---:|"]
                lines.append("| "+" | ".join([str(final.get("n_canonical", "")), str(final.get("n_evaluable", "")),
                    str(final.get("n_active_canonical", "")), str(final.get("n_unknown_labels", "")),
                    *[number(final.get(name+"_fraction_full_canonical_mean")) for name in ("up", "down", "unchanged")]])+" |")
    lines += ["", "## 可用性、方向稳定性与证据边界", "",
              "MODALITY_AVAILABILITY.csv 保留各模态和实际组合的覆盖统计；完整 Test 的无有效干扰话语都保留并回退 C0，"
              "不能只报告技术有效子集。上/下调以冻结容差区分，包含全部 Canonical 话语；有效子集方向比例另见CSV。", "",
              "COEFFICIENT_STABILITY.csv 报告 Fold/Seed 系数均值、离散程度和符号比例。方向稳定不等于增量收益稳定；"
              "标准化系数不是因果模态重要性。五个 Seed 共享 Dialogue、各折训练集重叠，不将它们当作独立统计样本宣称显著。", "",
              "![Exploratory frozen Test reliability](RELIABILITY_DIAGRAM.svg)", "",
              "Reliability Diagram 采用15个固定分箱，将五 Seed 的 n、置信度和与正确数合并作描述性可视化；"
              "这些 seed-observations 不是独立样本，不画独立 Seed 置信区间。", "",
              "全部结果保持探索性未审核。即使 Test 指标改善，也不证明干扰标签保持、V0 目标脸匹配或正式方法有效；"
              "人工审核须绑定具体物理版本，之后重算 K、指标和 mask，并重新验证，不能把当前结果直接改成正式标签。", "",
              "## 冻结、执行与验证证据", "", "```json", json.dumps(manifest.get("verification", {}), ensure_ascii=False, indent=2), "```", "",
              "FROZEN_E2_PARAMETERS.json 逐字节复制冻结档案，校验哈希；公开只含校准参数与聚合统计。"
              "没有上传原始媒体、逐样本标签/完整 Softmax、模型权重或大型缓存。完整执行与来源哈希见 DATA_SOURCE_MANIFEST.json。", ""]
    if manifest.get("research_interpretation_markdown"):
        lines += [manifest["research_interpretation_markdown"], ""]
    return "\n".join(lines).rstrip()+"\n"


def publish(output, tables, frozen_bytes, manifest, reliability_bins, repo):
    """Root supplies aggregate post-seal evaluation; this API opens no Test asset."""
    output, repo = Path(output).resolve(), Path(repo).resolve()
    if not isinstance(frozen_bytes, bytes):
        raise TypeError("Pass immutable frozen parameter bytes, not a rewritten dictionary")
    frozen = json.loads(frozen_bytes)
    if (frozen.get("status") != STATUS or frozen.get("fit_split") != "validation"
            or frozen.get("beta") != 1 or frozen.get("human_review_status") != FORMAL
            or frozen.get("test_assets_opened_before_freeze") is not False):
        raise ValueError("Frozen parameters violate the Validation-only exploratory freeze")
    if manifest.get("status", STATUS) != STATUS:
        raise ValueError("Public manifest cannot promote exploratory results")
    digest = sha(frozen_bytes)
    if manifest.get("frozen_parameters_sha256", digest) != digest:
        raise ValueError("Frozen parameter bytes differ from the declared seal")
    output.relative_to(repo)
    for name in tables:
        if Path(name).name != name or not name.endswith(".csv"):
            raise ValueError("Aggregate tables need safe CSV filenames")
    # Validate pooled counts before creating any public file.
    _, totals = pooled_bins(reliability_bins)
    for row in tables.get("TEST_COMPARISON.csv", []):
        if row.get("scope") == "full_test" and "n_evaluable" in row and "n_seeds" in row:
            if totals[row["dataset"]][row["model"]] != row["n_evaluable"]*row["n_seeds"]:
                raise ValueError("Reliability bins do not cover the complete scored Test roster")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output/name, rows)
    (output/"FROZEN_E2_PARAMETERS.json").write_bytes(frozen_bytes)
    public_manifest = {**manifest, "status": STATUS, "frozen_parameters_sha256": digest}
    dump(output/"DATA_SOURCE_MANIFEST.json", public_manifest)
    (output/"FINAL_REPORT.md").write_text(report_text(tables, frozen, public_manifest))
    reliability_diagram(output/"RELIABILITY_DIAGRAM.svg", reliability_bins)
    package = repo/"cmerc_piecewise_bidirectional_calibration"
    paths = [path for path in output.iterdir() if path.name != "SHA256_MANIFEST.json"]
    paths += list(package.glob("*.py"))+[package/"README.md", package/"PROTOCOL.json"]
    dump(output/"SHA256_MANIFEST.json", {"algorithm": "sha256", "status": STATUS,
         "files": {str(path.relative_to(repo)): sha(path.read_bytes()) for path in sorted(paths)}})
