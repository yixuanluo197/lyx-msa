"""Recompute descriptive indicators; never fit unreviewed behavior calibrators."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from cmerc_behavior_indicator_screening.assets import (
    DATASETS, MODEL, SEEDS, _committed,
)
from cmerc_behavior_indicator_screening.cv import weighted_metrics
from cmerc_behavioral_reliability_calibration.six_weight_data import (
    MODEL_REGISTRY, _raw_inputs, load_behavior, load_e1, read_original_clean,
)
from formal_modality_interference.report import CLASS_COUNT, prediction_key

from .core import MODALITIES, METRICS, build_availability, summarize, require_formal_ready

BASE = "2590c1e7578ac9a2fd5fb2aa2622a0fd003baa1e"
PENDING = "PENDING_HUMAN_REVIEW"
BLOCKED = "BLOCKED_PENDING_HUMAN_REVIEW"
NAMES = ("brier", "nll", "ece", "auroc", "auprc")
PRIMARY = ("mild", "pitch_p1", "pitch_m1", "timbre_mild", "occlusion_20", "blur_sigma2")
PUBLIC_NAMES = {"drop": "D_pred", "mu": "mu", "delta": "delta_signed",
                "delta_absolute": "delta_absolute", "js": "JS"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def schemes():
    result = [(f"single:{mode}:{name}", "single", f"{mode}:{name}")
              for mode in MODALITIES for name in ("JS", "D_pred", "mu", "delta_signed")]
    result += [(f"group:{name}", "indicator_group", name)
               for name in ("JS", "D_pred", "mu", "delta_signed")]
    result += [(f"modality:{mode}", "modality_group", f"{mode}:JS,D_pred,mu,delta_signed")
               for mode in MODALITIES]
    result += [(f"combination:{name}", "fixed_combination", name)
               for name in ("JS+D_pred", "JS+mu", "D_pred+delta_signed")]
    result += [("combination:screened", "adaptive_combination", None),
               ("Full_E2", "adaptive_full", None)]
    return result


def verify_precheck(path, source_root):
    raw = path.read_bytes()
    evidence = json.loads(raw)
    if (evidence["committed_evidence_tip"] != BASE or evidence["visual_version"] != "V0"
            or evidence["allowed_splits"] != ["validation"]
            or evidence["human_approved_versions_found"] != 0):
        raise ValueError("This stopped descriptive audit requires the actual zero-approval V0 precheck")
    for group in ("review_files", "formal_asset_indices"):
        for row in evidence[group]:
            if sha((source_root / row["path"]).read_bytes()) != row["sha256"]:
                raise ValueError("Precheck source changed: " + row["path"])
    for row in evidence["review_files"]:
        if row.get("both_approved", 0) or row.get("both_decisions_filled", 0):
            raise ValueError("Changed review state requires a fresh authenticated review ingestion")
    return evidence, sha(raw)


def full_original(stage, repo, source_root):
    """Load original Clean Validation endpoints without receiving E1 predictions."""
    _, _, labels = _raw_inputs(stage, repo, None)
    registry = json.loads(_committed(repo, MODEL_REGISTRY))
    recorded_root = Path(registry["canonical"]["path"]).parent.parent
    groups = {group["dataset"]: group for group in registry["datasets"].values()}
    out, canonical = {}, {}
    for dataset in DATASETS:
        canonical[dataset] = tuple(sorted(labels[dataset]))
        group = groups[dataset]
        model_dir = source_root / Path(group["root"]).relative_to(recorded_root)
        out[dataset] = {}
        for seed in SEEDS:
            path = (model_dir / "pretest" / group["arm"] / f"{MODEL}_{dataset}_{seed}"
                    / "validation_predictions.npz")
            out[dataset][seed] = read_original_clean(
                path, group["seeds"][str(seed)][MODEL], labels[dataset], CLASS_COUNT[dataset])
    return out, canonical


def baseline_scores(dataset, seed, endpoints, comparator, masks):
    keys = sorted(endpoints)
    c0 = np.array([endpoints[key][0] for key in keys])
    r0 = np.array([endpoints[key][1] for key in keys])
    e1 = np.array([comparator[key] for key in keys])
    result = []
    for scope, cohort in masks.items():
        chosen = np.array([key in cohort for key in keys])
        if not chosen.any():
            continue
        for name, values in (("E0", c0), ("E1_existing_OOF", e1)):
            metrics = weighted_metrics(r0[chosen], values[chosen], np.ones(chosen.sum()))
            result.append({"dataset": dataset, "seed": seed, "scope": scope, "model": name,
                           "status": "EXISTING_BASELINE_ONLY", "n_evaluable": int(chosen.sum()),
                           "n_dialogues": len({key[0] for key, keep in zip(keys, chosen) if keep}),
                           **{("ece15" if m == "ece" else m): metrics[m] for m in NAMES}})
    return result


def aggregate_scores(per_seed):
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[row["dataset"], row["scope"], row["model"]].append(row)
    out = []
    for (dataset, scope, model), rows in sorted(grouped.items()):
        target = {"dataset": dataset, "scope": scope, "model": model,
                  "status": "EXISTING_BASELINE_ONLY", "n_seeds": len(rows),
                  "n_evaluable_per_seed": rows[0]["n_evaluable"]}
        for name in ("brier", "nll", "ece15", "auroc", "auprc"):
            values = [r[name] for r in rows if r[name] is not None]
            target[name + "_mean"] = float(np.mean(values)) if values else None
            target[name + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        out.append(target)
    return out


def analyze(rows, original, canonical, comparator, private):
    availability, indicators, per_seed = [], [], []
    private_rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            subset = [r for r in rows[dataset] if r["seed"] == seed and r["condition"] not in {"TA", "TV", "AV", "TAV"}]
            matrix, mask, metadata = build_availability(subset, canonical[dataset], seed)
            selected = {key: {mode: bool(mask[i, 5 * m:5 * m + 5].any())
                              for m, mode in enumerate(MODALITIES)}
                        for i, key in enumerate(canonical[dataset])}
            technical_sets = {mode: {key for key in canonical[dataset] if selected[key][mode]}
                              for mode in MODALITIES}
            patterns = Counter("".join(letter for letter, mode in zip("TAV", MODALITIES)
                                       if flags[mode]) or "NONE" for flags in selected.values())
            for scope in ("technical_primary", "formal_reviewed"):
                for pattern in ("NONE", "T", "A", "V", "TA", "TV", "AV", "TAV"):
                    count = patterns[pattern] if scope == "technical_primary" else (
                        len(canonical[dataset]) if pattern == "NONE" else 0)
                    availability.append({"dataset": dataset, "seed": seed, "scope": scope,
                                         "type": "exclusive_pattern", "pattern": pattern,
                                         "n_utterances": count, "canonical_denominator": len(canonical[dataset]),
                                         "coverage": count / len(canonical[dataset]), "visual": "V0",
                                         "status": "DESCRIPTIVE_UNREVIEWED" if scope.startswith("technical") else BLOCKED})
            for mode, keys in technical_sets.items():
                availability.append({"dataset": dataset, "seed": seed, "scope": "technical_primary",
                                     "type": "modality_union", "pattern": mode, "n_utterances": len(keys),
                                     "canonical_denominator": len(canonical[dataset]),
                                     "coverage": len(keys) / len(canonical[dataset]), "visual": "V0",
                                     "status": "DESCRIPTIVE_UNREVIEWED"})
            by_condition = defaultdict(list)
            for row in subset:
                by_condition[row["condition"]].append(row)
            for condition, group in sorted(by_condition.items()):
                for metric in METRICS:
                    values = [abs(r["delta"]) if metric == "delta_absolute" else r[metric] for r in group]
                    indicators.append({"dataset": dataset, "seed": seed, "scope": "fixed_condition",
                                       "condition_or_modality": condition, "primary": condition in PRIMARY,
                                       "indicator": PUBLIC_NAMES[metric], "physical_versions": sum(r["k"] for r in group),
                                       "n_dialogues": len({r["dialogue_id"] for r in group}),
                                       "no_flip_but_D_nonzero": sum(r["mu"] == 0 and abs(r["drop"]) > 1e-10 for r in group),
                                       "status": "DESCRIPTIVE_UNREVIEWED", **summarize(values)})
            for m, mode in enumerate(MODALITIES):
                for j, metric in enumerate(METRICS):
                    observed = mask[:, 5 * m + j]
                    indicators.append({"dataset": dataset, "seed": seed, "scope": "modality_primary",
                                       "condition_or_modality": mode, "primary": True,
                                       "indicator": PUBLIC_NAMES[metric], "physical_versions": None,
                                       "status": "DESCRIPTIVE_UNREVIEWED",
                                       **summarize(matrix[observed, 5 * m + j])})
            union = set.union(*technical_sets.values())
            masks = {"full_validation_known_labels": set(original[dataset][seed]),
                     "technical_primary_union": union,
                     **{f"technical_primary_{mode}": keys for mode, keys in technical_sets.items()}}
            per_seed.extend(baseline_scores(dataset, seed, original[dataset][seed], comparator[dataset][seed], masks))
            for i, key in enumerate(canonical[dataset]):
                private_rows.append({"dataset": dataset, "seed": seed, "key": key, "split": "validation",
                                     "technical_primary": selected[key],
                                     "reviewed_formal": dict.fromkeys(MODALITIES, False),
                                     "conditions": metadata[i]["conditions"], "visual": "V0",
                                     "formal_route": "C0", "human_review": PENDING})
            np.savez_compressed(private / f"{dataset}_{seed}_descriptive_indicators.npz",
                                values=matrix, observed=mask)
    with (private / "UTTERANCE_AVAILABILITY.jsonl").open("w") as f:
        for row in private_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return availability, indicators, per_seed


def save_conditions(rows, private):
    """Keep recomputed independent conditions privately, without copying targets or E1."""
    path = private / "CONDITION_INDICATORS.jsonl"
    fields = ("seed", "dialogue_id", "utterance_id", "source_utterance_index",
              "condition", "role", "k", "c0", "js", "drop", "mu", "delta")
    with path.open("w") as f:
        for dataset in DATASETS:
            for row in rows[dataset]:
                if row["condition"] in {"TA", "TV", "AV", "TAV"}:
                    continue
                record = {name: row[name] for name in fields}
                record.update(dataset=dataset, split="validation", visual="V0",
                              delta_absolute=abs(row["delta"]), human_review=PENDING)
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def render_report(manifest, availability, comparison):
    lines = ["# CMERC 部分模态可用指标复算与正式筛选准入审计", "",
             f"状态：**{BLOCKED}**；`PENDING_HUMAN_REVIEW`。视觉固定为 **V0**。", "",
             "已完成既有签名 Validation 预测的描述性指标复算、逐话语可用性清单和 E0/E1 独立评价。"
             "正式监督拟合、单指标筛选、组合选择及系数稳定性实验均未运行。", "",
             "## 停止正式监督实验的原因", "",
             "实际审核档案中通过双人标签保持性审核的版本为 **0**。原正式协议也声明 `e2_training_allowed=false`。"
             "这项限制同样适用于用行为预测 Clean 正确性；旧报告的临时拟合不能作为本轮正式准入。", "",
             "Text 已有的是 ADJ 干扰预测和另一分支的 POS 覆盖率统计，后者没有生成新 POS 干扰。"
             "Audio 复用现有签名版本。MELD 视觉阈值扩展的新增 55 条是未审核技术探针；用户指定 V0，"
             "本轮不使用 V2/V3 重建特征或它们的覆盖率。不存在可直接声称三路扩展全部完成并已正式审核的来源。", "",
             "## 定义与冻结聚合", "",
             "对固定条件的 K 个物理版本，p 是 Clean 回放分布，q 是该版本分布，c 是原始 Clean Top-1：", "",
             "- JS = mean JS(p,q)，使用完整概率分布和自然对数。",
             "- D_pred = 原始 C0 − mean q[c]；未翻转也可非零。",
             "- μ = mean[1(argmax q ≠ argmax p) · max(q)]，严格保留原翻转加权定义。",
             "- δ_signed = 原始 C0 − mean max(q)；δ_absolute = abs(δ_signed)。", "",
             "先在同条件内平均不同物理版本，再等权平均该模态实际存在的主条件摘要。"
             "主条件：Text mild；Audio pitch_p1、pitch_m1、timbre_mild；Visual occlusion_20、blur_sigma2。"
             "辅助强度在 CSV 独立保留，不混入主条件。模态级 absolute 在有符号 δ 模态聚合之后取绝对值，"
             "不改成对每个版本绝对值求平均。条件级统计也单独报告，便于发现相互抵消。", "",
             "原始 C0 直接来自冻结 CMERC Validation 导出，监督目标 r0=1(Clean Top-1==原标签)。"
             "E1 在行为构建完成后单独打开，只做已有 OOF 指标对照。没有把 E1 输入行为矩阵或用于筛选。", "",
             "## 实际样本覆盖", "",
             "下表是**冻结主条件的技术可用并集**，不是正式人审覆盖；不同 Audio 强度的全集并集不能替代它。", "",
             "| 数据集 | Canonical | Text | Audio | V0 Visual | 至少一路 | 全部无效 | 三路共同 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        selected = [r for r in availability if r["dataset"] == dataset and r["seed"] == SEEDS[0]
                    and r["scope"] == "technical_primary"]
        modes = {r["pattern"]: r["n_utterances"] for r in selected if r["type"] == "modality_union"}
        patterns = {r["pattern"]: r["n_utterances"] for r in selected if r["type"] == "exclusive_pattern"}
        n = selected[0]["canonical_denominator"]
        lines.append(f"| {dataset} | {n} | {modes['text']} | {modes['audio']} | {modes['visual']} | {n-patterns['NONE']} | {patterns['NONE']} | {patterns['TAV']} |")
    lines += ["", "逐话语 Manifest 和 NaN+显式 mask 的数值矩阵仅存本地；公开文件只含聚合统计和来源哈希。"
              "五个 Seed 的技术可用键及模式一致。正式 reviewed mask 全 false，因此目前所有 Canonical 话语"
              "均应直接返回原始 C0；未把这种回退冒充训练后的 E2 成绩。", "",
              "IEMOCAP Canonical 有 647 条，其中 1 条原标签未知；完整可评价集合为 646 条，"
              "该话语保留在可用性 Manifest，不能虚构正确性标签。MELD 为 1109 条完整可评价话语。", "",
              "## 完整 Validation 既有基线", "",
              "以下均值 ± Seed 样本标准差只描述已有 E0/E1，不构成 E2 筛选；AUPRC 的正类是 Clean 预测正确。", "",
              "| 数据集 | 基线 | n/Seed | Brier | NLL | ECE15 | AUROC | AUPRC |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in comparison:
        if row.get("scope") != "full_validation_known_labels" or row.get("status") != "EXISTING_BASELINE_ONLY":
            continue
        values = [f"{row[k+'_mean']:.6f} ± {row[k+'_std']:.6f}" for k in ("brier", "nll", "ece15", "auroc", "auprc")]
        lines.append("| " + " | ".join([row["dataset"], row["model"], str(row["n_evaluable_per_seed"]), *values]) + " |")
    lines += ["", "各技术有效子集上的 E0/E1 配对基线和每个 Seed 见 PER_SEED_METRICS.csv。"
              "Bias-only 和所有 E2 的值留空并显式记录 BLOCKED，空白不表示零误差。", "",
              "## 共享 E2 协议与后续筛选边界", "",
              "P=sigmoid(logit(C0)+b+Σ m_j w_j z_j)。缺失原始指标是 NaN+mask；标准化仅拟合训练折有效观测。"
              "训练折完全无观测的特征不能借用留出折统计量。路由以当前方案选中指标的实际有效性判定；"
              "Bias-only 以任一路正式有效为路由依据；全部无效精确回退 C0。可用性 mask 只控制路由，"
              "不作为额外输入，不训练 Availability-only 或各组合单独校准器。", "",
              "五个 Seed 20261203–20261207。外层 Leave-One-Dialogue-Out；内层 3-Fold Dialogue。"
              "原 L2 候选 IEMOCAP 0.03/0.1/0.3，MELD 0.003/0.01/0.03；"
              "Binary Brier+0.5×L2×||w||²，截距不惩罚。所有方案共享完整 Canonical Dialogue 分组。"
              "缺正确性类别应标记不可估计，不改变协议。本轮未拟合，故没有折参数或可报告的系数稳定性。", "",
              "正式准入后应先筛单指标，再在训练折内进行数据依赖的组合筛选，避免把同一外层留出标签用于选择 Full。"
              "现有五 Seed 共享 Dialogue，只作描述性重复，不当作独立统计样本。Brier/NLL 均值同时下降且各至少"
              "4/5 Seed 改善的标准，须在相同方案有效子集上与同路由 Bias-only 配对核验；全 Validation 也须报告。", "",
              "## 科研判断", "",
              "目前**无法判定**哪些指标具有独立增量信息、哪个模态贡献稳定，或统一 E2 是否值得保留。"
              "D 在 μ=0 时仍有非零观测，证明定义和信息内容不同，但不是控制 C0 后预测收益的证据。"
              "δ 的负值与近零比例已记录，signed/absolute 不可互换。本轮不根据未审核描述性行为选择特征。", "",
              "**不具备进入 Test 的条件。** 下一步先补齐逐版本的来源绑定和标签保持性审核，再依冻结协议执行"
              "共享 E2 和 Bias-only 对照。视觉继续锁定 V0；升级视觉需作为独立数据版本另行验证。", "",
              "## 验证与交付", "", json.dumps(manifest.get("verification", {}), ensure_ascii=False, indent=2), "",
              "已生成全部约定 CSV。FEATURE_ABLATIONS、MODEL_COMPARISON、PER_SEED_METRICS 和"
              "COEFFICIENT_STABILITY 对未运行项保留显式状态。源媒体、文本、逐样本标签、Softmax、"
              "特征和权重不公开。本轮没有模型训练/前向、新干扰、特征提取或 Test 数据访问。", ""]
    return "\n".join(lines)


def publish(output, checkpoint, repo):
    output, repo = output.resolve(), repo.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables, manifest = checkpoint["tables"], checkpoint["manifest"]
    for name, rows in tables.items():
        write_csv(output / name, rows)
    (output / "FINAL_REPORT.md").write_text(render_report(manifest, tables["MODALITY_AVAILABILITY.csv"],
                                                         tables["MODEL_COMPARISON.csv"]))
    dump(output / "DATA_SOURCE_MANIFEST.json", manifest)
    paths = [p for p in output.iterdir() if p.name != "SHA256_MANIFEST.json"]
    paths += list((repo / "cmerc_availability_aware_indicator_screening").glob("*.py"))
    paths += [repo / "cmerc_availability_aware_indicator_screening/README.md",
              repo / "cmerc_availability_aware_indicator_screening/PROTOCOL.json"]
    dump(output / "SHA256_MANIFEST.json", {"algorithm": "sha256", "files": {
        str(p.relative_to(repo)): sha(p.read_bytes()) for p in sorted(paths)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--e1-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/cmerc_availability_aware_indicator_screening"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output exists; preserve historical results")
    stage = args.source_root / "formal_modality_interference/local"
    review, review_sha = verify_precheck(args.private / "PRECHECK_REVIEW_EVIDENCE.json", args.source_root)
    try:
        require_formal_ready(0, False, True)
    except ValueError as exc:
        gate_reason = str(exc)
    else:
        raise AssertionError("Zero-approval gate unexpectedly allowed formal fitting")
    behavior_rows, source = load_behavior(stage, repo, model_source_root=args.source_root)
    save_conditions(behavior_rows, args.private)
    original, canonical = full_original(stage, repo, args.source_root)
    # E1 is opened separately and never passed to indicator construction.
    e1, e1_source = load_e1(stage, repo, args.e1_dir, source, expected_behavior=behavior_rows)
    availability, indicators, per_seed = analyze(behavior_rows, original, canonical, e1, args.private)
    # Pair/condition identities and availability must be identical across model seeds.
    for dataset in DATASETS:
        signatures = []
        for seed in SEEDS:
            records = [r for r in behavior_rows[dataset] if r["seed"] == seed]
            signatures.append(sorted((prediction_key(r), r["condition"], r["k"]) for r in records))
        if any(s != signatures[0] for s in signatures[1:]):
            raise ValueError("Different physical condition coverage across CMERC seeds")
    ablations, stability = [], []
    comparison = aggregate_scores(per_seed)
    for dataset in DATASETS:
        for name, family, features in [("Bias-only", "bias", "intercept"), *schemes()]:
            row = {"dataset": dataset, "model": name, "family": family, "features": features,
                   "status": BLOCKED, "reason": "zero verified human-approved versions; expanded source not established",
                   "selection_performed": False, "formal_valid_utterances": 0,
                   "brier_improved_seeds": None, "nll_improved_seeds": None, "gain_criterion_met": None}
            ablations.append(row)
            comparison.append({**row, "scope": "full_validation_known_labels",
                               **dict.fromkeys([m + suffix for m in ("brier", "nll", "ece15", "auroc", "auprc")
                                                for suffix in ("_mean", "_std")])})
            stability.append({"dataset": dataset, "model": name, "status": BLOCKED,
                              "n_fitted_folds": 0, "n_fitted_seeds": 0,
                              "coefficient_mean": None, "coefficient_std": None,
                              "reason": "No formal fit; no coefficient stability inference"})
            for seed in SEEDS:
                per_seed.append({"dataset": dataset, "seed": seed, "scope": "full_validation_known_labels",
                                 "model": name, "status": BLOCKED,
                                 **dict.fromkeys(("brier", "nll", "ece15", "auroc", "auprc"))})
    tables = {"MODALITY_AVAILABILITY.csv": availability, "BEHAVIOR_INDICATORS.csv": indicators,
              "FEATURE_ABLATIONS.csv": ablations, "MODEL_COMPARISON.csv": comparison,
              "PER_SEED_METRICS.csv": per_seed, "COEFFICIENT_STABILITY.csv": stability}
    private_manifest = {p.name: sha(p.read_bytes()) for p in args.private.glob("*_descriptive_indicators.npz")}
    private_manifest["UTTERANCE_AVAILABILITY.jsonl"] = sha((args.private / "UTTERANCE_AVAILABILITY.jsonl").read_bytes())
    private_manifest["CONDITION_INDICATORS.jsonl"] = sha((args.private / "CONDITION_INDICATORS.jsonl").read_bytes())
    manifest = {"base_commit": BASE, "status": BLOCKED, "description_status": "COMPLETED_SIGNED_V0_ONLY",
                "visual_version": "V0", "human_review_status": PENDING, "human_approved_versions": 0,
                "formal_fit_runs": 0, "feature_selection_performed": False, "gate_reason": gate_reason,
                "expanded_source_completeness": False, "historical_indicator_definitions_verified": True,
                "allowed_data_split": "validation", "test_data_accessed": False,
                "cmerc_forwards": 0, "feature_extractions": 0, "new_perturbations": 0,
                "seeds": SEEDS, "source": source, "e1_comparator_only": e1_source,
                "review_precheck": review, "review_precheck_sha256": review_sha,
                "private_output_sha256": private_manifest,
                "analysis_code_sha256": {str(p.relative_to(repo)): sha(p.read_bytes())
                                         for p in (repo / "cmerc_availability_aware_indicator_screening").glob("*.py")},
                "runtime": {"python": platform.python_version(), "numpy": np.__version__},
                "verification": {"source_signature_checks": "PASS", "cross_seed_condition_roster": "PASS",
                                 "formal_gate": "CLOSED", "unit_tests": "pending execution"}}
    checkpoint = {"tables": tables, "manifest": manifest}
    dump(args.private / "DESCRIPTIVE_CHECKPOINT.json", checkpoint)
    publish(args.output, checkpoint, repo)
    print("Descriptive recomputation completed; formal fitting STOPPED: " + gate_reason, flush=True)


if __name__ == "__main__":
    main()
