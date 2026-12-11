"""Three-Seed Validation confirmation with the unchanged Phase 2 receipt audit.

Only aggregate receipts, logs and source hashes are read. Checkpoints are hashed
as bytes, never deserialized; no prediction/label/media archive is opened.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from baseline_protocol_repair import report as previous
from baseline_protocol_repair.protocol import configuration as phase2_configuration
from baseline_protocol_repair.protocol import jobs as phase2_jobs
from baseline_protocol_repair.provenance import sha256

SEEDS = {"IEMOCAP": (20261203, 1475, 20261204), "MELD": (20261203, 67137, 20261204)}
REPLICATES = {"official": {"IEMOCAP": 1475, "MELD": 67137},
              "additional": {"IEMOCAP": 20261204, "MELD": 20261204}}
STATUS = "VALIDATION_SEED_CONFIRMATION_NOT_TEST_EVALUATION"
METRICS = previous.METRICS
OUTPUTS = ("SEED_CONFIRMATION_REPORT.md", "PER_SEED_RESULTS.csv", "LOSS_COMPARISON.csv",
           "SEED_STABILITY.csv", "LOSS_GRADIENT_DIAGNOSTIC.csv", "DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextmanager
def scoped_previous(dataset, seed, status, config):
    """Adapt the existing validator for one dataset; always restore its globals.

    The old MELD selector is irrelevant to an IEMOCAP-only collection. Its
    replacement returns no choice; final three-Seed analysis never uses a
    single-Seed selector to choose a method.
    """
    names = ("SEED", "STATUS", "configuration", "jobs", "choose_meld")
    saved = {name: getattr(previous, name) for name in names}
    try:
        previous.SEED, previous.STATUS = seed, status
        previous.configuration = config
        previous.jobs = lambda: [j for j in phase2_jobs() if j[0] == dataset]
        if dataset == "IEMOCAP":
            previous.choose_meld = lambda rows: {"not_applicable": "IEMOCAP has no MELD loss selection"}
        yield
    finally:
        for name, value in saved.items():
            setattr(previous, name, value)


def collect_dataset(private, snapshot, dataset, seed, status, config):
    require(dataset in SEEDS and seed in SEEDS[dataset][1:], "Only the two authorized new Seeds may be collected")
    with scoped_previous(dataset, seed, status, config):
        return previous.collect(private, snapshot, verify_checkpoints=True)


def verify_reused(audit, phase2_reports):
    """Bind reused results to the committed Phase 2 aggregate publication."""
    root = Path(phase2_reports)
    manifest = read(root/"SOURCE_HASH_MANIFEST.json")
    require(manifest["seed"] == 20261203 and manifest["test_labels_read"] is False, "Wrong reused experiment")
    for name, expected in manifest["public_files_sha256"].items():
        require(sha256(root/name) == expected, "Changed Phase 2 published report: "+name)
    code = manifest["publication_code_sha256"]
    require(set(code) == {"report.py", "test_report.py"}, "Phase 2 validator code closure changed")
    for name, expected in code.items():
        require(sha256(Path(previous.__file__).parent/name) == expected, "Changed Phase 2 validator code: "+name)
    require(manifest["source_lock_sha256"] == audit["source_lock_sha256"], "Phase 2 source lock changed")
    for name, expected in audit["private_receipts_sha256"].items():
        require(manifest["private_receipts_sha256"].get(name) == expected, "Changed reused private receipt: "+name)
    with (root/"PILOT_RESULTS.csv").open() as stream:
        published = list(csv.DictReader(stream))
    key = lambda r: (r["dataset"], r["objective"], r["model"], int(r["seed"]))
    table = {key(r): r for r in published}
    require(len(table) == len(published) == 8, "Reused Phase 2 table must contain eight unique jobs")
    require(set(table) == {key(r) for r in audit["results"]}, "Reused job set changed")
    for row in audit["results"]:
        old = table[key(row)]
        for name in METRICS + ("elapsed_seconds",):
            require(float(old[name]) == row[name], "Reused metric changed: "+name)
        for name in ("selected_epoch", "epochs_completed", "optimizer_updates", "canonical_rows", "known_rows", "unknown_context_rows"):
            require(int(old[name]) == row[name], "Reused selected epoch/count changed: "+name)
        for name in ("source_commit", "source_lock_sha256", "input_sha256", "config_sha256", "selection_sha256", "checkpoint_sha256"):
            require(old[name] == row[name], "Reused provenance changed: "+name)
    return {"source_report_path": str(root), "source_manifest_sha256": sha256(root/"SOURCE_HASH_MANIFEST.json"),
            "pilot_results_sha256": sha256(root/"PILOT_RESULTS.csv"), "reused_seed": 20261203,
            "reused_model_runs": 8, "all_reused_metrics_identical": True}


def complete_rows(rows):
    expected = {(d, o, m, s) for d, o, m in phase2_jobs() for s in SEEDS[d]}
    keys = [(r["dataset"], r["objective"], r["model"], r["seed"]) for r in rows]
    require(len(keys) == len(set(keys)) == 24 and set(keys) == expected, "Require all 24 unique three-Seed results")
    for row in rows:
        for metric in METRICS:
            x = row[metric]
            require(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 and
                    (metric == "nll" or x <= 1), "Invalid aggregate metric")
        require(row["test_labels_read"] is False and row["split"] == "validation", "Only Validation results allowed")


def statistics_tables(rows):
    """All means/SDs use three Seeds; paired changes use each Seed's own Legacy."""
    complete_rows(rows)
    comparisons, stability = [], []
    by_key = {(r["dataset"], r["objective"], r["model"], r["seed"]): r for r in rows}
    for dataset, objective, model in phase2_jobs():
        group = [by_key[dataset, objective, model, seed] for seed in SEEDS[dataset]]
        summary = {"dataset": dataset, "model": model, "objective": objective, "seeds": ";".join(map(str, SEEDS[dataset])),
                   "seed_count": 3, "status": STATUS, "split": "validation"}
        for metric in METRICS:
            values = [r[metric] for r in group]
            summary.update({metric+"_mean": statistics.fmean(values), metric+"_sd_ddof1": statistics.stdev(values),
                            metric+"_min": min(values), metric+"_max": max(values)})
        comparisons.append(summary)
        item = {"dataset": dataset, "model": model, "objective": objective, "seed_count": 3,
                "seeds": summary["seeds"], "status": STATUS, "reference": "same_seed_legacy" if dataset == "MELD" else "NO_UNREPAIRED_MATCHED_CONTROL"}
        for metric in ("weighted_f1", "ece", "nll"):
            changes = {seed: by_key[dataset, objective, model, seed][metric]-by_key[dataset, "legacy", model, seed][metric]
                       for seed in SEEDS[dataset]} if dataset == "MELD" else None
            lower = metric != "weighted_f1"
            values = list(changes.values()) if changes is not None else []
            improvements = [(-x if lower else x) for x in values]
            item.update({metric+"_paired_delta_by_seed_json": json.dumps(changes, sort_keys=True) if changes is not None else "NOT_ESTIMABLE_WITHOUT_UNREPAIRED_CONTROL",
                         metric+"_paired_delta_mean": statistics.fmean(values) if values else "",
                         metric+"_paired_delta_sd_ddof1": statistics.stdev(values) if values else "",
                         metric+"_improved_seeds": sum(x > 0 for x in improvements) if values else "",
                         metric+"_tied_seeds": sum(x == 0 for x in improvements) if values else "",
                         metric+"_worse_seeds": sum(x < 0 for x in improvements) if values else "",
                         metric+"_improvement_direction": "lower" if lower else "higher"})
        if dataset == "MELD" and objective != "legacy":
            mean = item["weighted_f1_paired_delta_mean"]
            wins = item["weighted_f1_improved_seeds"]
            consistent = mean > 0 and wins == 3
            potential = mean > 0 and wins >= 2
            label = "DIRECTIONALLY_CONSISTENT_3_OF_3" if consistent else (
                "MAJORITY_GAIN_ONLY_NOT_STABLE" if potential else "NO_CONSISTENT_GAIN")
        else:
            consistent = potential = False
            label = "REFERENCE_ONLY" if dataset == "MELD" else "EXECUTION_CONFIRMATION_WITHOUT_UNREPAIRED_CONTROL"
        item.update(weighted_f1_direction_consistent_3_of_3=consistent,
                    weighted_f1_majority_gain_2_of_3=potential, descriptive_conclusion=label,
                    statistical_significance_claim=False)
        stability.append(item)
    return comparisons, stability


def summarize_gradients(diagnostics, results):
    """Batch-weighted run/component aggregates; detailed epoch rows stay private."""
    grouped = {}
    for r in diagnostics:
        key = (r["dataset"], r["objective"], r["model"], r["seed"], r["component"])
        grouped.setdefault(key, []).append(r)
    result_lookup = {(r["dataset"], r["objective"], r["model"], r["seed"]): r for r in results}
    result = []
    for key, group in sorted(grouped.items()):
        dataset, objective, model, seed, component = key
        selection = result_lookup[key[:4]]
        require(len(group) == selection["epochs_completed"] and len({r["epoch"] for r in group}) == len(group), "Missing gradient epochs")
        batches = sum(r["batches"] for r in group)
        require(batches > 0 and all(r["canonical_unknown_eligible"] == 0 for r in group), "Invalid gradient eligibility")
        row = {"dataset": dataset, "objective": objective, "model": model, "seed": seed, "component": component,
               "epochs": len(group), "batch_component_records": batches, "selected_epoch": selection["selected_epoch"],
               "gradient_domain": "all_trainable_model_parameters", "all_raw_scaled_losses_and_gradients_finite": True,
               "canonical_unknown_eligible": 0, "status": STATUS}
        for name in ("scale", "raw_loss", "scaled_loss", "raw_gradient_l2", "scaled_gradient_l2"):
            row[name+"_batch_weighted_mean"] = sum(r[name+"_mean"]*r["batches"] for r in group)/batches
            row[name+"_min"] = min(r[name+"_min"] for r in group)
            row[name+"_max"] = max(r[name+"_max"] for r in group)
            picked = next(r for r in group if r["epoch"] == selection["selected_epoch"])
            row[name+"_selected_epoch_batch_mean"] = picked[name+"_mean"]
        for name in ("eligible_samples", "positive_support", "negative_support", "real_utterances", "supervised_utterances", "canonical_unknown_real_utterances"):
            row[name+"_sum"] = sum(r[name+"_sum"] for r in group)
        row["zero_raw_gradient_batch_components"] = sum(r["zero_raw_gradient_batches"] for r in group)
        row["support_definition"], row["eligibility_unit"] = group[0]["support_definition"], group[0]["eligibility_unit"]
        views = {}
        for epoch in group:
            for view, counts in json.loads(epoch["view_support_sums_json"]).items():
                target = views.setdefault(view, {})
                for name, value in counts.items():
                    require(isinstance(value, int) and value >= 0, "Invalid view support aggregate")
                    target[name] = target.get(name, 0)+value
        row["view_support_sums_json"] = json.dumps(views, sort_keys=True, separators=(",", ":"))
        result.append(row)
    require(len(result) == 84, "Expected 84 run/component gradient summaries")
    return result


def collect_all(private, snapshot, phase2_private, phase2_snapshot, phase2_reports):
    from baseline_seed_confirmation import protocol
    require(protocol.REPLICATES == REPLICATES, "Authorized seed grid changed")
    base = previous.collect(phase2_private, phase2_snapshot, verify_checkpoints=True)
    reused = verify_reused(base, phase2_reports)
    audits = {"phase2_reused": base}
    rows, diagnostics = [], []
    for row in base["results"]:
        rows.append({**row, "seed_origin": "phase2_reused", "reused_from_phase2": True})
    diagnostics.extend(base["diagnostics"])
    for replicate, dataset_seeds in REPLICATES.items():
        for dataset, seed in dataset_seeds.items():
            def config(d, m, o, rep=replicate):
                value = protocol.configuration(d, m, o, rep)
                original = phase2_configuration(d, m, o)
                require({k: v for k, v in value.items() if k not in {"seed", "status"}} ==
                        {k: v for k, v in original.items() if k not in {"seed", "status"}}, "Non-Seed training protocol changed")
                require(value["seed"] == REPLICATES[rep][d], "Wrong effective seed")
                return value
            audit = collect_dataset(Path(private)/replicate, snapshot, dataset, seed, protocol.STATUS, config)
            audits[replicate+"/"+dataset] = audit
            for row in audit["results"]:
                rows.append({**row, "seed_origin": "official_example" if replicate == "official" else "additional_seed",
                             "reused_from_phase2": False})
            diagnostics.extend(audit["diagnostics"])
    complete_rows(rows)
    reference_inputs = {d: next(v for k, v in base["input_manifests"].items() if k.startswith(d+"/")) for d in SEEDS}
    external = {}
    for audit in audits.values():
        for key, value in audit["input_manifests"].items():
            require(value == reference_inputs[key.split("/")[0]], "Input cohort or reconstructed feature bytes changed across Seeds")
        for path, value in audit["runtime_verification"]["external_module_files_sha256"].items():
            require(path not in external or external[path] == value, "External runtime source changed across confirmation")
            external[path] = value
    comparisons, stability = statistics_tables(rows)
    gradient = summarize_gradients(diagnostics, rows)
    return {"results": rows, "comparisons": comparisons, "stability": stability, "gradients": gradient,
            "audits": audits, "reused": reused, "input_manifests": reference_inputs,
            "external_module_files_sha256": dict(sorted(external.items())), "new_runs": 16, "reused_runs": 8}


def csv_write(path, rows):
    require(rows and all(set(r) == set(rows[0]) for r in rows), "Inconsistent public CSV schema")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def report_text(result):
    c, stability = result["comparisons"], result["stability"]
    text = ["# Phase 2.1：官方示例 Seed 与三 Seed Validation 确认", "", STATUS, "",
            "复用 Phase 2 的 Seed=20261203 八项模型结果，新增16项训练；共24项、每个数据集/模型/损失3个Seed。"
            "IEMOCAP Seeds为20261203、1475、20261204；MELD为20261203、67137、20261204。"
            "所有checkpoint仍仅按各Seed的Validation Weighted-F1选取，精确并列取最早epoch。", "",
            "LR=1e-4、Adam、WD=3e-5、Batch16、FP32，IEMOCAP80轮/MELD40轮；Dropout、类别权重、"
            "CC/MSCL/CSCL系数、BN、未pack BiGRU、发布顺序和有效性规则保持Phase2。"
            "IEMOCAP固定自建D，MELD固定自建MinMax B+COSMIC+DenseFace V0。未使用官方特征或V3，未提取新特征。", "",
            "## 三 Seed 汇总", "", "W-F1/Macro-F1/Accuracy/ECE在Markdown中为百分数，SD为样本标准差(ddof=1)；NLL不缩放。CSV中前四项为0–1比例。", "",
            "| 数据集 | 模型 | 分类损失 | W-F1均值±SD % | Macro-F1均值±SD % | Accuracy均值±SD % | ECE均值±SD % | NLL均值±SD |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in c:
        values = [f"{r[m+'_mean']*100:.4f}±{r[m+'_sd_ddof1']*100:.4f}" for m in METRICS[:-1]]
        # METRICS order is W-F1, Macro-F1, Accuracy, ECE, NLL.
        text.append(f"| {r['dataset']} | {r['model']} | {r['objective']} | "+" | ".join(values)+f" | {r['nll_mean']:.6f}±{r['nll_sd_ddof1']:.6f} |")
    text += ["", "## MELD：逐模型的配对损失判断", "",
             "以下差值均为同模型、同Seed相对Legacy的W-F1百分点；只用三Seed整体结果描述，不能用单个Seed最高值决定最终方法。"]
    for model in ("m3net", "cmerc"):
        group = [r for r in c if r["dataset"] == "MELD" and r["model"] == model]
        high = max(group, key=lambda r: r["weighted_f1_mean"])
        text += ["", f"{model} 三Seed平均W-F1最高条件为 **{high['objective']}**（{high['weighted_f1_mean']*100:.4f}%）；这是描述性排序，不是最终方法冻结。"]
        for s in [r for r in stability if r["dataset"] == "MELD" and r["model"] == model and r["objective"] != "legacy"]:
            changes = {k: v*100 for k, v in json.loads(s['weighted_f1_paired_delta_by_seed_json']).items()}
            consistent = s['weighted_f1_direction_consistent_3_of_3']
            verdict = "三Seed方向一致，但仍不构成统计显著或泛化证明" if consistent else "未达到三Seed方向一致，不能称为稳定优势"
            text.append(f"- {s['objective']}：配对均值Δ={s['weighted_f1_paired_delta_mean']*100:+.4f}pp，改善{s['weighted_f1_improved_seeds']}/3；逐SeedΔ={json.dumps(changes,ensure_ascii=False,sort_keys=True)}。{verdict}。ECE改善{s['ece_improved_seeds']}/3、NLL改善{s['nll_improved_seeds']}/3。")
    ce = [s for s in stability if s["dataset"] == "MELD" and s["objective"] == "ce"]
    both = all(s["weighted_f1_direction_consistent_3_of_3"] for s in ce)
    text += ["", "## CE 的共同优势是否成立", "",
             ("CE在两个模型上均取得本队列三Seed一致W-F1方向，但仍须保留校准代价和单划分限制。" if both else
              "CE未在两个模型上同时满足三Seed一致W-F1增益，不能把Phase2的极小均值优势升级成跨模型稳定优势。"),
             "ECE/NLL另行报告，不以W-F1代替置信度质量。任何模型若W-F1改善而ECE/NLL变差，均需保留该代价；辅助指标不用于事后切换checkpoint。", "",
             "## 监督修复与梯度复核", "",
             "IEMOCAP保留5163条Train上下文，5112条已知标签参与监督；51条未知标签不参与分类、CC、MSCL/CSCL或Difficulty的标签相关项。"
             "Validation保留647条上下文，仅646条已知标签评价。上下文结构长度和speaker归一化仍按原Difficulty公式。"
             "本轮没有为新增Seed补跑未修复对照，因此只能确认修复协议的执行和跨Seed表现，不能估计修复的独立净收益。", "",
             f"已验证全部原始诊断的有限性、正负支持数、全参数梯度、未知eligible=0和各轮完整性；公开{len(result['gradients'])}条run/component汇总，完整逐轮/逐批日志保留私有。"
             "梯度均值按batch/component记录数加权，不能将分项范数相加成总范数或解释为因果贡献。", "",
             "每种CMERC均使用同数据集、同Seed、同分类损失条件新M³Net的冻结Train-only Difficulty。"
             "因此MELD对比衡量完整成对协议，Teacher/curriculum也随相应M³Net变化，不能把全部变化归为分类损失的独立效应。", "",
             "## 解释与停止边界", "",
             "三个Seed共享同一Dialogue划分；均值与SD只描述训练随机性，不能将它们作为独立数据样本宣称显著性。"
             "3/3方向一致只描述当前三个Seed，2/3仅可称多数或有潜力。官方Seed是官方示例参数，不代表官方特征、官方其他超参或官方论文性能已经复现。"
             "IEMOCAP与MELD的Validation分数不跨数据集比较方法优劣；本轮也不能与历史Test均值混作同口径提升。", "",
             "结果来自完整800轮新增训练及400轮复用历史训练，不是全部重新运行。没有读取Test标签、Test预测或执行Test前向；"
             "没有学习率搜索、特征重提或覆盖历史报告。本阶段保存结果后停止，等待下一步学习率搜索指令。", ""]
    return "\n".join(text)


def publish(private, snapshot, phase2_private, phase2_snapshot, phase2_reports, output):
    result = collect_all(private, snapshot, phase2_private, phase2_snapshot, phase2_reports)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    require(not any((output/n).exists() for n in OUTPUTS), "Preserve existing seed-confirmation results")
    csv_write(output/"PER_SEED_RESULTS.csv", result["results"])
    csv_write(output/"LOSS_COMPARISON.csv", result["comparisons"])
    csv_write(output/"SEED_STABILITY.csv", result["stability"])
    csv_write(output/"LOSS_GRADIENT_DIAGNOSTIC.csv", result["gradients"])
    (output/"SEED_CONFIRMATION_REPORT.md").write_text(report_text(result))
    audits = result["audits"]
    sources = {name: {"source_lock_sha256": a["source_lock_sha256"], "source_commit": a["source_lock"]["git_commit"],
                      "source_files_sha256": a["source_lock"]["files_sha256"], "private_receipts_sha256": a["private_receipts_sha256"],
                      "difficulty_aggregates": a["difficulty_aggregates"],
                      "runtime_verification": {k: v for k, v in a["runtime_verification"].items() if k != "external_module_files_sha256"}}
               for name, a in audits.items()}
    manifest = {"status": STATUS, "datasets_and_seeds": SEEDS, "new_model_runs": 16, "reused_model_runs": 8,
                "new_training_epochs": 800, "reused_training_epochs": 400, "test_labels_read": False,
                "test_forward_runs": 0, "learning_rate_search_runs": 0, "checkpoint_tensors_deserialized": 0,
                "reuse_verification": result["reused"], "input_manifests": result["input_manifests"],
                "sources": sources, "external_module_files_sha256": result["external_module_files_sha256"],
                "statistical_scope": "Three Seeds share Dialogues; sample SD describes training randomness, no significance claim"}
    (output/"DATA_SOURCE_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    package = Path(__file__).parent
    code = {str(p.relative_to(package.parent)): sha256(p) for p in sorted(package.iterdir()) if p.suffix in {".py", ".json"}}
    public = {}
    for path in sorted(output.iterdir()):
        require(path.is_file() and not path.is_symlink() and path.suffix in {".md", ".csv", ".json"}, "Only aggregate text outputs are publishable")
        if path.name != "SHA256_MANIFEST.json": public[path.name] = sha256(path)
    checksum = {"status": STATUS, "public_files_sha256": public, "publication_code_sha256": code,
                "self_hash": "Excluded; Git commit binds this manifest", "data_source_manifest_sha256": public["DATA_SOURCE_MANIFEST.json"]}
    (output/"SHA256_MANIFEST.json").write_text(json.dumps(checksum,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private",required=True);p.add_argument("--snapshot",required=True)
    p.add_argument("--phase2-private",required=True);p.add_argument("--phase2-snapshot",required=True)
    p.add_argument("--phase2-reports",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();r=publish(a.private,a.snapshot,a.phase2_private,a.phase2_snapshot,a.phase2_reports,a.output)
    print(json.dumps({"new_runs":r["new_runs"],"reused_runs":r["reused_runs"],"rows":len(r["results"]),"output":a.output}))

if __name__ == "__main__": main()
