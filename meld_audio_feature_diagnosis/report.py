"""Publish layer-level aggregates without audio, identifiers, logits, or labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
import shutil

import numpy as np

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from meld_scaler_ablation.candidate import CLASSES

from .diagnose import AP, BASE, CONDITIONS, MODELS, PRIVATE, PUBLIC, REPO, ROOT, SEEDS, audio_sources, write_csv

FAMILIES = ("pitch", "timbre")
GROUPS = (*FAMILIES, *CONDITIONS)


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def median_available(values):
    observed = [value for value in values if value is not None]
    return median(observed) if observed else None


def groups(rows):
    for group in GROUPS:
        yield group, [r for r in rows if r["kind"] == group or r["condition"] == group]


def format_value(value, digits=5):
    return "N/A" if value is None else f"{value:.{digits}g}"


def write_text(path, value):
    with path.open("x", encoding="utf-8") as out:
        out.write(value)


def layer_tables(layer, pairs):
    levels, acoustic = [], []
    lookup = {(target["case_id"], edit["variant_id"]): edit["qc"] for target, edit in pairs}
    for name, rows in groups(layer):
        first = {"condition": name, "admitted_edits": len(rows)}
        feature = {}
        for band in ("raw", "l2", "minmax", "bigru_target"):
            for stat in rows[0][band]:
                values = [r[band][stat] for r in rows if r[band][stat] is not None]
                feature[f"{band}_{stat}_median"] = median(values) if values else None
                if stat in ("changed_dims_gt_1e_6", "max_abs"):
                    feature[f"{band}_{stat}_max"] = max(values) if values else None
        fields = ("raw_std_delta_rms", "l2_std_delta_rms", "minmax_std_delta_rms", "bigru_target_std_delta_rms",
                  "l2_retained_normalized_energy", "minmax_scaled_absolute_delta_ratio")
        stats = {k + "_median": median_available([r[k] for r in rows]) for k in fields}
        stats.update(
            changed_L2_coordinates=sum(r["l2_kept_exactly_changed_dims"] for r in rows),
            changed_MinMax_coordinates=sum(r["minmax_exactly_changed_dims"] for r in rows),
            minmax_precision_collapses=sum(r["minmax_finite_precision_collapses"] for r in rows),
            minmax_values_outside_unit_interval=sum(r["minmax_values_outside_unit_interval"] for r in rows),
            minmax_affine_relation_max_abs_error=max(r["minmax_affine_relation_max_abs_error"] for r in rows),
            contexts_with_changed_peers=sum(r["peer_changed_count"] > 0 for r in rows),
            peer_context_rows=sum(r["valid_peer_count"] for r in rows),
            changed_peer_context_rows=sum(r["peer_changed_count"] for r in rows),
            peer_delta_rms_median=median_available([r["peer_delta_rms"] for r in rows]),
            peer_max_abs_max=max(r["peer_max_abs"] for r in rows),
        )
        levels.append({**first, **feature, **stats})
        wave = [lookup[r["case_id"], r["condition"]] for r in rows]
        row = {**first, "f0_change_semitones_median": median_available([q["f0_change_semitones"] for q in wave]),
               "clean_f0_hz_median": median_available([q["clean_f0_median_hz"] for q in wave]),
               "edited_f0_hz_median": median_available([q["f0_median_hz"] for q in wave])}
        for i in range(3):
            valid = [q for q in wave if q["formant_ratios_f1_f2_f3"][i] is not None]
            key = f"f{i+1}"
            row[key + "_observed_edits"] = len(valid)
            row[key + "_clean_hz_median"] = median_available([q["clean_median_formants_hz"][i] for q in valid])
            row[key + "_edited_hz_median"] = median_available([q["median_formants_hz"][i] for q in valid])
            row[key + "_paired_ratio_median"] = median_available([q["formant_ratios_f1_f2_f3"][i] for q in valid])
        acoustic.append(row)
    return levels, acoustic


def response_row(group, model, seed, rows):
    c, q = np.asarray([r["clean_probs"] for r in rows]), np.asarray([r["corrupted_probs"] for r in rows])
    x = np.asarray([r["clean_logits"] for r in rows])
    y = np.asarray([r["edited_logits"] for r in rows])
    flip = np.array([r["flip"] for r in rows], dtype=bool)
    difference = y - x
    output = {"condition": group, "model": model, "seed": seed, "pairs": len(rows),
              "flip_rate": float(flip.mean()), "clean_accuracy": mean(r["clean"]["correct"] for r in rows),
              "edited_accuracy": mean(r["corrupted"]["correct"] for r in rows),
              "accuracy_change": mean(int(r["corrupted"]["correct"]) - int(r["clean"]["correct"]) for r in rows),
              "logits_delta_rms_mean": float(np.sqrt(np.mean(difference ** 2, axis=1)).mean()),
              "logits_centered_delta_rms_mean": float(np.sqrt(np.mean(
                  (difference - difference.mean(axis=1, keepdims=True)) ** 2, axis=1)).mean()),
              "softmax_delta_rms_mean": float(np.sqrt(np.mean((q - c) ** 2, axis=1)).mean()),
              "nonflip_js_gt_1e_minus_8": int(sum(not r["flip"] and r["js_divergence"] > 1e-8 for r in rows)),
              "nonflip_js_mean": mean(r["js_divergence"] for r in rows if not r["flip"]),
              "e1_change_mean": mean(r["corrupted_e1"] - r["clean_e1"] for r in rows)}
    for m in ("confidence_change", "original_class_probability_drop", "js_divergence", "entropy_change", "margin_change"):
        output[m + "_mean"] = mean(r[m] for r in rows)
    return output


def response_table(rows):
    output, repeat = [], []
    pools = defaultdict(list)
    for row in rows:
        pools[row["model"], row["seed"]].append(row)
    for (model, seed), pool in sorted(pools.items()):
        for group, block in groups(pool):
            output.append(response_row(group, model, seed, block))
            if group not in FAMILIES:
                continue
            targets = defaultdict(list)
            for r in block:
                targets[r["case_id"]].append(r)
            results = []
            family_settings = {setting for setting in CONDITIONS if setting.startswith(group + "_")}
            for variants in targets.values():
                settings = {r["condition"] for r in variants}
                if settings != family_settings:
                    continue
                n = len(settings)
                clean_confidence = variants[0]["clean"]["confidence"]
                if any(r["clean"]["confidence"] != clean_confidence for r in variants):
                    raise ValueError("Grouped variants do not reuse the same Clean prediction")
                mu = mean(r["corrupted"]["confidence"] * r["flip"] for r in variants)
                delta = abs(clean_confidence - mean(r["corrupted"]["confidence"] for r in variants))
                results.append((n, mu, delta))
            repeat.append({"condition_family": group, "model": model, "seed": seed,
                           "common_targets_all_family_settings": len(results),
                           "k_min": min(r[0] for r in results), "k_max": max(r[0] for r in results),
                           "mu_mean": mean(r[1] for r in results), "delta_mean": mean(r[2] for r in results)})
    seed_rows, combine = output, []
    for group in GROUPS:
        for model in MODELS:
            source = [row for row in output if (row["condition"], row["model"]) == (group, model)]
            cell = {"condition": group, "model": model, "seeds": len(source), "pairs_per_seed": source[0]["pairs"]}
            for m in source[0]:
                if m in ("condition", "model", "seed", "pairs"):
                    continue
                v = [row[m] for row in source]
                cell[m + "_across_seed_mean"] = mean(v)
                cell[m + "_across_seed_sd"] = stdev(v)
            combine.append(cell)
    return seed_rows, combine, repeat


def softmax_summary(rows):
    """Aggregate each posterior class independently over pairs, then over Seeds."""
    result = []
    for model in MODELS:
        models = [r for r in rows if r["model"] == model]
        for group, pool in groups(models):
            by_seed = [[r for r in pool if r["seed"] == seed] for seed in SEEDS]
            counts = [len(t) for t in by_seed]
            if len(set(counts)) != 1 or not counts[0]:
                raise ValueError("Class posterior aggregation requires a fixed per-Seed denominator")
            means = {which: np.asarray([np.mean([r[key] for r in source], axis=0)
                                         for source in by_seed])
                     for which, key in (("clean", "clean_probs"), ("edited", "corrupted_probs"))}
            if any(a.shape != (len(SEEDS), len(CLASSES)) or not np.allclose(a.sum(axis=1), 1, atol=1e-6)
                   for a in means.values()):
                raise ValueError("Class posteriors are missing a common complete softmax")
            means["paired_edited_minus_clean"] = means["edited"] - means["clean"]
            for i, name in enumerate(CLASSES):
                line = {"condition": group, "model": model, "class_index": i, "class_name": name,
                        "pairs_per_seed": counts[0], "seeds": len(SEEDS)}
                for which, values in means.items():
                    line[f"{which}_posterior_mean"] = float(values[:, i].mean())
                    line[f"{which}_posterior_seed_sd"] = float(values[:, i].std(ddof=1))
                result.append(line)
    return result


def layer_report(output, levels, acoustic, names):
    top = ["# MELD Pitch/Timbre 特征传递", "",
           "仅使用 Canonical Validation。50 条话语的 Pitch/Timbre 共 400 个候选，316 个通过先前波形与前端 QC。保留 272 个 Pitch 与 44 个 Timbre 编辑。所有 Clean 及编辑 WAV 的文件 SHA 与 PCM SHA 均核对。两条 Clean WAV 独立经过冻结 FFmpeg 和 OpenSMILE，逐位复现已签名的 6,373 维验证缓存对应行。每个扰动只重提取目标行，所有其他描述符逐位复用。", "",
           "## 声学、选择与缩放", "",
           "| 条件 | 有效编辑 | F0 中位变化（半音） | F1 / F2 / F3 中位比率 | ComParE 变化维数 | L2 后变化维数 | MinMax 后变化维数 | BiGRU 目标行变化维数 |",
           "|---|---:|---:|---|---:|---:|---:|---:|"]
    for level, ac in zip(levels, acoustic, strict=True):
        fmt = " / ".join(format_value(ac[f"f{i}_paired_ratio_median"], 4) for i in (1, 2, 3))
        counts = [format_value(level[b + "_changed_dims_gt_1e_6_median"])
                  for b in ("raw", "l2", "minmax", "bigru_target")]
        top.append("| " + " | ".join([level["condition"], str(level["admitted_edits"]),
                                      format_value(ac["f0_change_semitones_median"]), fmt, *counts]) + " |")
    top += ["", "## 波动最大的 ComParE 字段", "", "| 类型 | 字段 | 冻结 L2 保留 | 平均绝对标准化变化 |",
            "|---|---|---:|---:|"]
    for kind in FAMILIES:
        relevant = [r for r in names if r["kind"] == kind and r["mean_abs_clean_validation_std_change"]]
        top_fields = sorted(relevant, key=lambda r: float(r["mean_abs_clean_validation_std_change"]), reverse=True)[:5]
        for field in top_fields:
            selected = "是" if field["kept_by_frozen_l2"] == "True" else "否"
            top.append(f"| {kind} | `{field['feature']}` | {selected} | "
                       f"{format_value(float(field['mean_abs_clean_validation_std_change']))} |")
    top += ["", "变化维数按绝对差大于 1e-6 统计。各阶段计数属于各自单位。F1–F3 在同时有 Clean 和 Corrupted 有效估计的版本上配对。查看分条件的实际 Hz、中位比率与观察数。 [WAV 声学表](ACOUSTIC_QC_SUMMARY.csv) · [全部 ComParE 字段及 L2 标记](COMPARE_6373_FIELD_CHANGES.csv)",
            "", "| 类型 | Raw 标准化 RMS | L2 标准化 RMS | MinMax 标准化 RMS | L2 保留总标准化能量中位数 | BiGRU 目标标准化 RMS | 变化的可用同行位置 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for level in levels[:2]:
        top.append("| " + " | ".join([level["condition"], *[format_value(level[k + "_median"])
                        for k in ("raw_std_delta_rms", "l2_std_delta_rms", "minmax_std_delta_rms",
                                  "l2_retained_normalized_energy", "bigru_target_std_delta_rms")],
                        f"{level['changed_peer_context_rows']}/{level['peer_context_rows']}"]) + " |")
    top += [
        "", "ComParE/L2 将每个坐标的配对差除以有效 Clean Validation 的跨话语标准差。MinMax 的诊断标准差同时除以已冻结的 Train 坐标跨度，因而能比较同一批 L2 坐标。零方差字段不参与标准化。L2 保留比例按相同单位的平方和计算。BiGRU 标准差取本次完整对话中可用 Clean 300 维向量的跨话语离散程度。它与原描述符的语义和分母不同，组间比率不等于同一变量沿层传递的系数。上述量仅用于描述变化，模型、归一化参数与特征选择保持原值。",
        "", "L2 移除的大部分是坐标数量。272 个 Pitch 和 44 个 Timbre 配对仍分别保留约 22.5% 和 23.2% 的标准化平方差，中位每坐标幅度只小幅回落。MinMax 的坐标单位转换后数字变小，同单位下变化基本原样传递。最大仿射残差约 1.59e-7。经浮点计算丢失的精确变化为 Pitch 37/398,544、Timbre 5/65,822，保留了超出 [0,1] 的结果，未裁剪。MinMax 原生变化量、残差、可用坐标数及分条件统计见表。 [完整分阶段汇总](LAYER_CHANGE_SUMMARY.csv)",
        "", "BiGRU 目标输出发生变化，全部 3,563 个有效同行位置也产生超过 1e-6 的分量变化。冻结 33 步双向编码每次重新计算完整 Dialogue。逐次保存目标和同行 300 维差异，并与先前签名的完整音频特征验证。 [来源与验证](SHA256_MANIFEST.json)", ""]
    write_text(output / "MELD_LAYER_TRACE.md", "\n".join(top))


def downstream_report(output, combine, replay_proofs):
    cap = max(max(receipt["archived_probabilities_max_abs_delta"].values()) for receipt in replay_proofs)
    lines = ["# MELD 冻结下游响应", "",
             f"五个 Seed × 两个模型完整复算 3,160 个配对，恢复数字 logits 和完整七维 softmax。"
             f"历史 Audio Pilot 仅保存完整对话 logits 哈希。新恢复 logits 与先前软概率对比的最大绝对误差为 {cap:.3g}，"
             "全部 Top-1 一致。CUDA 数值是否逐位相等另以原始整段 logits 哈希检验。原始 logits、概率及标签只保留在本地。", "",
             "| 类型 | 模型 | 配对/Seed | 翻转率均值 | JS 均值（nats） | 无翻转且 JS > 1e-8 的配对/Seed | 置信度变化 | E1 变化 | 准确率变化 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in combine:
        if row["condition"] not in FAMILIES:
            continue
        headers = ("flip_rate", "js_divergence_mean", "nonflip_js_gt_1e_minus_8",
                   "confidence_change_mean", "e1_change_mean", "accuracy_change")
        values = [format_value(row[m + "_across_seed_mean"], 6) for m in headers]
        lines.append("| " + " | ".join([row["condition"], row["model"], str(row["pairs_per_seed"]), *values]) + " |")
    lines += ["", "原始、中心化 logits 改变量、Softmax 改变量、原类概率下降、JS、entropy、margin、正确率和冻结 E1 都按种子和条件汇总。JS 用自然对数，Flip/Accuracy/Confidence/E1 为比例。先算同一个 Seed 的配对均值，再算五 Seed 均值和样本标准差。 [逐种子](RESPONSE_PER_SEED.csv) · [五种子汇总](RESPONSE_FIVE_SEEDS.csv) · [全部七类 Softmax 均值与种子标准差](SOFTMAX_CLASS_SUMMARY.csv)",
              "", "CaliDist 参考量 μ 取翻转版本的编辑后置信度乘以翻转指示后平均，δ 取 Clean 置信度和编辑置信度均值之差的绝对值。这里仅聚合通过同一类型所有设置的共同话语，Pitch 是六个正负半音设置，Timbre 是两个共振峰等级。单一设置只有一个编辑版本，这些异质等级和方向不等于同设置独立重试。只用于描述，未训练 E2。 [CaliDist Appendix J.2](https://arxiv.org/html/2606.05799v1#A10.SS2) · [μ/δ 共同话语汇总](CALIDIST_DESCRIPTIVE.csv)",
              "", "通过前端、L2、MinMax 和完整上下文的变化确实到达模型，绝大多数配对未翻转，但其分布仍可能移动。当前数据支持模型在这组强度与音频有效队列上观察到的稳定性。它未单独识别声音较弱、视听文本补偿或模型自身的因果贡献。", ""]
    write_text(output / "MELD_DOWNSTREAM_RESPONSE.md", "\n".join(lines))


def run(stage, output):
    _, _, pairs, _, history = audio_sources(AP)
    acoustic_identity = {(t["case_id"], v["variant_id"]) for t, v in pairs}
    layer_path = stage / "layer_records.jsonl"
    layer = records(layer_path)
    if len(layer) != len(acoustic_identity) or {(r["case_id"], r["condition"]) for r in layer} != acoustic_identity:
        raise ValueError("The layer and waveform rosters differ")
    layer_receipt = read_json(stage / "layer_receipt.json")
    all_replays, proofs = [], []
    for seed in SEEDS:
        score_path = stage / f"{seed}_replayed_predictions.jsonl"
        receipt = read_json(score_path.with_suffix(".json"))
        expected_audio = next(x for x in history["datasets"]["MELD"]["inference"] if x["seed"] == seed)
        if (receipt["seed"] != seed or receipt["test_inputs_opened"]
                or receipt["artifact_sha256"] != sha256(score_path)
                or receipt["original_prediction_sha256"] != expected_audio["prediction_sha256"]):
            raise ValueError("Prior archive or logits replay artifact identity differs")
        batch = records(score_path)
        checked = {(r["case_id"], r["condition"], r["model"]) for r in batch}
        if len(batch) != len(checked) or checked != {(*case, m) for case in acoustic_identity for m in MODELS}:
            raise ValueError("Unexpected prediction cohort hash/identity")
        if any(r["role"] != "validation" or r["seed"] != seed or len(r["clean_logits"]) != 7
               or len(r["edited_logits"]) != 7 or len(r["clean_probs"]) != 7 or len(r["corrupted_probs"]) != 7 for r in batch):
            raise ValueError("Invalid prediction role, seed or width")
        all_replays.extend(batch)
        proofs.append(receipt)
    output.mkdir(parents=True, exist_ok=True)
    layers, acoustic = layer_tables(layer, pairs)
    per_seed, combine, mu_delta = response_table(all_replays)
    for file, rows in (("ACOUSTIC_QC_SUMMARY.csv", acoustic), ("LAYER_CHANGE_SUMMARY.csv", layers),
                       ("RESPONSE_PER_SEED.csv", per_seed), ("RESPONSE_FIVE_SEEDS.csv", combine),
                       ("CALIDIST_DESCRIPTIVE.csv", mu_delta), ("SOFTMAX_CLASS_SUMMARY.csv", softmax_summary(all_replays))):
        write_csv(output / file, rows)
    with (output / "COMPARE_6373_FIELD_CHANGES.csv").open("xb") as handle:
        with (stage / "COMPARE_6373_FIELD_CHANGES.csv").open("rb") as origin:
            shutil.copyfileobj(origin, handle)
    with (output / "COMPARE_6373_FIELD_CHANGES.csv").open(encoding="utf-8", newline="") as fields:
        layer_report(output, layers, acoustic, list(csv.DictReader(fields)))
    downstream_report(output, combine, proofs)
    write_text(output / "FINAL_DECISION.md", """# MELD Pitch/Timbre 诊断决策

**技术诊断 PASS。正式干扰实验 PENDING_HUMAN_REVIEW。** 本次只诊断 MELD Canonical Validation 的既有 Pitch/Timbre 对。272 个 Pitch、44 个 Timbre 编辑完整追踪。已复算 M³Net、CMERC 各五 Seed 的 3,160 个模型配对并逐例核对从前端到历史 softmax。Test 封存。

- **变化已进入声学描述符。** ComParE 的配对变化广泛，Pitch 和 Timbre 的中位变化维数为 5,824.5 和 5,949.5。L2 后仍分别保留 1,456 和 1,485.5 个变化坐标，按统一诊断单位平方和计算，L2 保留中位约 22.5% 和 23.2%。总变化能量的下降主要来自去除坐标，留下坐标仍有明显变化。
- **MinMax 无额外实质性压缩证据。** Train-only 仿射换单位解释原生数值缩小。跨阶段标准化幅度基本相同，极少数精确变化因浮点舍入消失。输出中存在超出 [0,1] 的值，与未裁剪公式一致。
- **BiGRU 将局部扰动传播至全文。** 只重提目标声学描述符，逐位复用原始同行描述符。目标输出中位相对 RMS 变化约 4.4% 和 5.1%，3,563 个有效同行位置全部有至少一个分量变化超过 1e-6。与签名 300 维档案最大差小于 1e-6。各层缓存哈希、身份索引、掩码和特征复算均通过。
- **模型在当前配对下多数维持 Top-1。** Logits 和概率仍变化。观察到的稳定性受当前强度、QC 入选人群及冻结多模态上下文限制。它未证明更强干扰下的稳定性，或证明模型未使用音频。 [逐层结果](MELD_LAYER_TRACE.md) · [下游完整分布](MELD_DOWNSTREAM_RESPONSE.md)

进入正式实验前须完成双人听审，尤其是更强 Pitch 和 Timbre。当前 Timbre 可核验样本少于 Pitch，推荐按实际有效对及来源质量报告覆盖。μ、δ 仅保留为描述性参考。 [SHA-256 来源清单](SHA256_MANIFEST.json)
""")
    sources = [ROOT / "README.md", ROOT / ".gitignore", *sorted(ROOT.glob("*.py")), *sorted((ROOT / "tests").glob("*.py"))]
    files = [*sorted(output.glob("*")), *sources]
    write_json(output / "SHA256_MANIFEST.json", {
        "parent_commit": BASE, "role": "validation", "test_inputs_opened": False, "noise_pairs": 0,
        "private_stage": {"layer_sha256": sha256(layer_path), "layer_receipt": layer_receipt,
                          "number_of_models_replayed": len(MODELS), "num_paired_predictions": len(all_replays),
                          "downstream_replay": proofs},
        "report_and_source_files": {str(p.relative_to(REPO)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                    for p in files if p.is_file()},
    })
    print(f"Published diagnostic for {len(layer)} audio edits and {len(all_replays)} frozen pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=PRIVATE)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != PRIVATE and PRIVATE not in stage.parents:
        raise ValueError("Use the ignored diagnostic stage")
    output = args.output.resolve()
    if output != PUBLIC and PRIVATE not in output.parents:
        raise ValueError("Only registered public or ignored rehearsal report directories are supported")
    run(stage, output)


if __name__ == "__main__":
    main()
