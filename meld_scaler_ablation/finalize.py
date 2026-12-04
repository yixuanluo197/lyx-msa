"""Finalize the scaler decision after audited audio and paired Validation evidence exists."""

import argparse
import csv
from pathlib import Path

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256, write_json


CSV = "MELD_SCALER_DOWNSTREAM_VALIDATION.csv"
REPORT = "MELD_SCALER_ABLATION_REPORT.md"
DECISION = "MELD_SCALER_ABLATION_FINAL_DECISION.md"
MODELS = {"m3net": "M³Net", "cmerc": "CMERC"}
COHORTS = {"all_known": "全部已知话语", "common_audio_known": "共同有效音频", "common_visual_known": "共同有效视觉"}
ARMS = ("official_cache", "standard_a", "minmax_b")


def one(rows, **fields):
    result, = [row for row in rows if all(row[key] == value for key, value in fields.items())]
    return result


def fmt(row):
    return f"{float(row['weighted_f1']):.2f} ± {float(row['weighted_f1_sd']):.2f}"


def evidence(path):
    return {"path": path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path),
            "sha256": sha256(path), "bytes": path.stat().st_size}


def verify(stage, out):
    comparison = read_json(stage / "DOWNSTREAM_VALIDATION_RECEIPT.json")
    if (comparison["canonical_sha256"] != CANONICAL_SHA or comparison["test_opened"] is not False
            or comparison["new_trainings"] != 10 or comparison["reused_trainings"] != 20
            or len(comparison["models"]) != 30 or comparison["csv_sha256"] != sha256(out / CSV)
            or comparison["cohorts"] != {"all_known": 1109, "common_audio_known": 1108, "common_visual_known": 421}):
        raise ValueError("Incomplete paired Validation comparison")
    evidence_dir = out / "evidence"
    feature = read_json(evidence_dir / "feature_evaluation_receipt.json")
    a = read_json(evidence_dir / "feature_standard_head_and_replay.json")
    b = read_json(stage / "minmax/MINMAX_AUDIO_RECEIPT.json")
    waveform = read_json(stage / "minmax/WAV_EQUIVALENCE.json")
    scaler = read_json(out / "MELD_MINMAX_FIT_RECEIPT.json")
    if (a["test_accessed"] is not False or b["test_accessed"] is not False or waveform["test_accessed"] is not False
            or scaler["fit_role"] != "train" or scaler["fit_rows"] != 9988 or scaler["clip"] is not False
            or scaler["preserved_coordinate_order"] is not True or scaler["test_accessed"] is not False
            or scaler["scaler_sha256"] != b["scaler_sha256"] or b["scaler_sha256"] != sha256(stage / "minmax/scaler.npz")):
        raise ValueError("Unexpected scaler role, signature or held-out access")
    for role in ("train", "validation"):
        if (a["roles"][role]["signed_formula_reassembly_bitwise_equal"] is not True
                or a["roles"][role]["replayed_300d_archive_bitwise_equal"] is not True
                or b["roles"][role]["sha256"] != comparison["minmax"][role]["sha256"]
                or not waveform["checks"][role]["descriptors_and_300d_context_bitwise_equal"]):
            raise ValueError(f"{role}: complete replay or MinMax input lineage failed")
    with (out / CSV).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 216 or any(row["role"] != "validation" for row in rows):
        raise ValueError("Unexpected downstream report roster")
    return rows, feature, a, b


def summarize(rows, feature, a, b):
    distances = {}
    feature_arms = ("A_standard", "B_minmax")
    for role in ("train", "validation"):
        distances[role] = tuple(feature["roles"][role]["per_arm"][arm]["coordinates_1611"]
                                ["distance_to_historical_valid_same_utterances"]["pooled_quantile_w1_midpoint_4096"]
                                for arm in feature_arms)
    overshoot = feature["roles"]["validation"]["minmax_outside_0_1"]
    ridge = tuple(feature["audio_only_ridge"]["validation"][arm]["weighted_f1"] for arm in feature_arms)
    heads = (a["validation_head"]["weighted_f1"], 100 * b["validation_audio_head"]["weighted_f1"])
    gains = {model: one(rows, model=model, cohort="all_known", group="minmax_b", reference="standard_a",
                        aggregate="paired_mean") for model in MODELS}
    adopt = all(float(gain["paired_w_f1_ci95_low"]) > 0 for gain in gains.values())
    return distances, overshoot, ridge, heads, gains, adopt


def reports(out, rows, feature, a, b):
    distances, outside, ridge, heads, gains, adopt = summarize(rows, feature, a, b)
    counts = {k: one(rows, model="m3net", cohort=k, group="standard_a", aggregate="mean")["rows"] for k in COHORTS}
    closer = distances["validation"][1] < distances["validation"][0]
    choice = "采用 MinMax 作为新的 LYX 重建方案" if adopt else "继续使用 StandardScaler 方案"
    table = ["| 模型 | Validation 范围 | 官方音频缓存 | A StandardScaler | B MinMaxScaler | B−A |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model, name in MODELS.items():
        for cohort, label in COHORTS.items():
            scores = [one(rows, model=model, cohort=cohort, group=arm, aggregate="mean") for arm in ARMS]
            pair = one(rows, model=model, cohort=cohort, group="minmax_b", reference="standard_a", aggregate="paired_mean")
            table.append(f"| {name} | {label}（{counts[cohort]}） | " + " | ".join(fmt(row) for row in scores)
                         + f" | {float(pair['weighted_f1']):+.2f} ± {float(pair['weighted_f1_sd']):.2f} |")
    distribution = "更接近" if closer else "没有更接近"
    direct = ["# MELD 音频归一化单因素对照", "",
              "基准 `0652b761`。两组使用相同 6,373 维 ComParE、已签名的 1,611 个坐标、固定 33 步双向 GRU 和分类头。A 全量复跑的两个 300 维 NPZ 与签名基准逐字节相等。历史版本未保存独立的 1,611 维分片，本轮对签名变换与独立按键组装的 33 步张量逐位核对。B 在 Canonical Train 有效音频上拟合 MinMax，重新训练配套权重。两组均以完整对话计算前后向上下文。",
              "", "## 1611 维分布", "",
              f"以有效话语的合并标量经验分布计，MinMax 在 Validation 上{distribution}官方缓存。下表是按双方共同有效话语比较的合并分位数 Wasserstein-1 近似距离。距离越小表示整体量级和形状越接近。这项比较没有假定 LYX 第 i 列就是原作者第 i 列。", "",
              "| 角色 | A 对官方 | B 对官方 |", "| --- | ---: | ---: |"]
    for role, (std, minmax) in distances.items():
        direct.append(f"| {role} | {std:.6f} | {minmax:.6f} |")
    valid_distances = [feature["roles"]["validation"]["per_arm"][arm]["coordinates_1611"]
                       ["distance_to_historical_valid_same_utterances"] for arm in ("A_standard", "B_minmax")]
    norm_distances = [arm["utterance_l2_distribution_w1_midpoint_4096"] for arm in valid_distances]
    direct += ["", f"Train 和 Validation 分别用官方缓存与重建音频共同有效的 {feature['roles']['train']['joint_observed_for_historical_distance']:,} 和 {feature['roles']['validation']['joint_observed_for_historical_distance']:,} 条话语计算距离。Validation 的话语 L2 范数分布距离从 {norm_distances[0]:.4f} 变为 {norm_distances[1]:.4f}。"]
    fraction = 100 * outside["fraction_outside"]
    direct += ["", f"Validation 的 {outside['cells']:,} 个有效坐标中有 {outside['cells_outside']} 个（{fraction:.5f}%）超出 Train 的 `[0,1]` 区间，其中低于 0 有 {outside['cells_below']} 个，高于 1 有 {outside['cells_above']} 个，涉及 {outside['utterances_affected']} 条话语和 {outside['columns_affected']} 列。下越和上越的最大距离分别为 {outside['maximum_below_distance']:.5f} 和 {outside['maximum_above_distance']:.5f}。已保留原值。发布缓存的 `[0,1]` 端点为本轮候选提供依据，历史字段映射仍未恢复。 [分布汇总](MELD_SCALER_FEATURE_DISTRIBUTION.csv) · [分布与逐话语证据](evidence/feature_evaluation_receipt.json)",
               "", "## 音频单模态", "",
               "| 验证方法 | 指标 | A | B | B−A（百分点） |", "| --- | --- | ---: | ---: | ---: |"]
    classifiers = {"BiGRU 自带分类头": feature["audio_head_validation"],
                   "固定 Ridge": feature["audio_only_ridge"]["validation"]}
    for classifier, scores in classifiers.items():
        for name, metric in (("Accuracy", "accuracy"), ("W-F1", "weighted_f1"), ("Macro-F1", "macro_f1")):
            left, right = (scores[arm][metric] for arm in ("A_standard", "B_minmax"))
            direct.append(f"| {classifier} | {name} | {left:.2f}% | {right:.2f}% | {right-left:+.2f} |")
    direct += ["",
               "两项音频诊断的 Validation 样本均为 1,108 条共同有效话语。Ridge 对各自 300 维表示使用同样的 Train-only StandardScaler 和 `RidgeClassifier(alpha=1, solver=lsqr)`。A 保留原 10 轮训练损失及重算的选中轮 Validation 损失，B 记录每轮两项损失。逐情绪 P/R/F1 同见两组证据。 [A 重放和分类头](evidence/feature_standard_head_and_replay.json) · [B 拟合报告](MELD_MINMAX_BIGRU_TRAINING_REPORT.md)",
               "", "## 下游配对", "",
               "以下均为 Validation W-F1（百分数，`±` 为样本标准差），配对列使用同 Seed 的 B−A。官方对照组使用发布的音频缓存，三组使用相同的 COSMIC 文本、DenseFace 视觉及模态有效性。A 与官方音频组直接核验并复用现有模型。B 的每个 CMERC Seed 使用对应 B M³Net 重新计算的 Train Difficulty。", "", *table, ""]
    for model, name in MODELS.items():
        g = gains[model]
        direct.append(f"- {name} 全部已知话语的配对差，{g['positive_w_f1_pairs']}/5 个 Seed 为正，95% 配对区间为 [{float(g['paired_w_f1_ci95_low']):+.2f}, {float(g['paired_w_f1_ci95_high']):+.2f}] 个百分点。")
    direct += ["", "配对区间描述固定 Validation 上的训练种子波动。所有 216 行逐 Seed 分数、均值和配对差均在 CSV 中。 [下游对照](MELD_SCALER_DOWNSTREAM_VALIDATION.csv)", ""]
    (out / REPORT).write_text("\n".join(direct), encoding="utf-8")

    final = ["# MELD 音频 Scaler 最终决策", "", f"**{choice}。** 本轮仅在 Train 和 Validation 运行。下游分数均为 Validation W-F1（百分数），`±` 为五个 Seed 的样本标准差。", "",
             f"1. **数值分布。** 以不依赖坐标身份的合并距离衡量，Validation 从 {distances['validation'][0]:.6f} 变为 {distances['validation'][1]:.6f}，MinMax {distribution}发布缓存。",
             f"2. **音频单模态。** 固定 Ridge 从 {ridge[0]:.2f}% 到 {ridge[1]:.2f}%，BiGRU 自带分类头从 {heads[0]:.2f}% 到 {heads[1]:.2f}%。是否采用由下游配对结果决定。"]
    for number, (model, name) in enumerate(MODELS.items(), start=3):
        std = one(rows, model=model, cohort="all_known", group="standard_a", aggregate="mean")
        mm = one(rows, model=model, cohort="all_known", group="minmax_b", aggregate="mean")
        g = gains[model]
        delta = float(g["weighted_f1"])
        direction = "提高" if delta > 0 else "降低" if delta < 0 else "持平"
        final.append(f"{number}. **{name}。** {fmt(std)} → {fmt(mm)}，平均分{direction}，配对平均变化 {delta:+.2f} 个百分点（{g['positive_w_f1_pairs']}/5 个 Seed 改善）。")
    gaps = []
    for model, name in MODELS.items():
        vals = [float(one(rows, model=model, cohort="all_known", group=k, aggregate="mean")["weighted_f1"]) for k in ARMS]
        gaps.append(f"{name} 从 {abs(vals[0]-vals[1]):.2f} 到 {abs(vals[0]-vals[2]):.2f}")
    final += [f"5. **距官方缓存的差距。** {'，'.join(gaps)} 个百分点。",
              f"6. **冻结决策。** {'B 达到事前设置的两种下游模型均稳定改善的标准。' if adopt else 'B 未达到事前设置的两种下游模型均稳定改善的标准。'} A 和 B 的权重、坐标及验收证据各自保留。", "",
              "L2 选列来自论文路线，双向 GRU 结构由发布 HDF5 验证。Scaler、L2 的具体索引及两套配套权重属于 LYX 重建。结论基于固定的 1,611 个坐标、单个音频训练 Seed 和五个下游 Seed。后续配对实验应让 Clean 和 Corrupted 使用同一套选定的冻结前端和编码器。 [原论文](https://aclanthology.org/P19-1050.pdf#page=6) · [历史 HDF5 验证](../meld_audio_official_recovery/MELD_ORIGINAL_BIGRU_REPLAY.md) · [固定配方与决策规则](PROTOCOL.json)", ""]
    (out / DECISION).write_text("\n".join(final), encoding="utf-8")
    return adopt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage, out = args.stage.resolve(), args.out.resolve()
    rows, feature, a, b = verify(stage, out)
    adopt = reports(out, rows, feature, a, b)
    write_json(out / "evidence/decision_receipt.json", {
        "chosen": "minmax_b" if adopt else "standard_a", "canonical_sha256": CANONICAL_SHA, "test_used": False,
        "downstream": evidence(out / CSV),
        "published_sha256": {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
                             if p.is_file() and p.name != "decision_receipt.json"
                             and p.suffix in {".json", ".csv", ".md", ".py", ".sh"}},
    })
    print("Final scaler decision:", "minmax_b" if adopt else "standard_a", flush=True)


if __name__ == "__main__":
    main()
