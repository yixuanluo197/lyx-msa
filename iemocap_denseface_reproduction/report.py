"""Verify the IEMOCAP DenseFace control experiment and publish aggregate metrics."""
import argparse
import csv
from itertools import product
from hashlib import sha256 as bytes_sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from downstream_v2.metrics import CLASSES, VIEWS
from downstream_v2.report import verify_calibration, verify_classification
from downstream_v2.run import MANIFEST, PROTOCOL
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, COUNTS, REPO, read_json, sha256, write_json

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = REPO / "features_reconstructed_v2/denseface_20261203"
ARMS = ("c100", "denseface")
WIDTH = {"c100": 100, "denseface": 342}
MODEL = {"m3net": "M³Net Baseline", "cmerc": "CMERC"}
ROLES = ("train", "validation", "test")
OBSERVATIONS = ("shared", "native")
DISPLAY = {"shared": "共同视觉有效", "native": "各自原生覆盖"}
METRICS = {"accuracy": "Accuracy (%)", "weighted_f1": "Weighted-F1 (%)", "macro_f1": "Macro-F1 (%)",
           "ece": "ECE (%)", "mce": "MCE (%)", "nll": "NLL", "brier": "Brier（多分类）",
           "cel": "CEL（概率和）", "cel_logp": "CEL（发布 log-p 和）"}
HISTORICAL = {"m3net": (58.369, 1.820), "cmerc": (59.100, 1.831)}
PAPER = {"m3net": 69.61, "cmerc": 71.98}
PAPER_LINK = "https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5"
VALIDATION_CSV = "C100_VS_DENSEFACE_VALIDATION.csv"
ALL_CSV = "IEMOCAP_ALL_ROLE_METRICS.csv"
ARTIFACTS = "DENSEFACE_ARTIFACT_SHA256.json"


def require(condition, context):
    if not condition:
        raise ValueError(context)


def job_name(arm, model, seed):
    return f"{arm}_{model}_{seed}"


def digest(path, expected=None):
    actual = sha256(path)
    require(expected is None or expected == actual, f"SHA-256 changed: {path}")
    return actual


def selection(root, arm, model, seed, protocol, feature_sha, alignment_sha):
    directory = root / arm / "runs" / f"{model}_IEMOCAP_{seed}"
    receipt = read_json(directory / "selection.json")
    effective = read_json(directory / "effective.json")
    require((receipt["dataset"], receipt["model"], receipt["seed"]) == ("IEMOCAP", model, seed)
            and receipt["test_labels_read"] is False and receipt["feature_manifest_sha256"] == feature_sha
            and receipt["criterion"] == protocol["selection"] and receipt["epochs_completed"] == 80,
            f"Unexpected selection receipt for {job_name(arm, model, seed)}")
    require(all(effective[key] == value for key, value in {
        **protocol["base"], **protocol["dataset"]["IEMOCAP"], "visual": WIDTH[arm], "arm": arm,
        "visual_observation": "shared", "alignment_manifest_sha256": alignment_sha,
        "feature_manifest_sha256": feature_sha, "started_from_baseline_weights": False, "test_labels_read": False,
    }.items()), f"Unexpected effective training settings for {directory}")
    history_path = directory / "epochs.jsonl"
    hashes = {
        "best": digest(directory / "checkpoint_best.pt", receipt["checkpoint_sha256"]),
        "last": digest(directory / "checkpoint_last.pt", receipt["last_checkpoint_sha256"]),
        "history": digest(history_path, receipt["epochs_sha256"]),
        "effective": digest(directory / "effective.json", receipt["effective_config_sha256"]),
        "selection": digest(directory / "selection.json"),
    }
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    require([entry["epoch"] for entry in history] == list(range(1, 81)), f"Missing epoch in {history_path}")
    best = max(history, key=lambda entry: entry["validation"]["weighted_f1"])
    require(best["epoch"] == receipt["selected_epoch"]
            and best["validation"]["weighted_f1"] == receipt["selected_validation_weighted_f1"],
            f"Selection is not the earliest Validation W-F1 maximum in {directory}")
    for row in history:
        ratio = 1.0 if model == "m3net" else min(1.0, round(row["epoch"] * .15, 2))
        require(row["course_ratio"] == ratio and row["train_dialogues"] == int(108 * ratio)
                and row["validation"]["known"] == 646 and all(isfinite(value) for value in row["train"].values())
                and (ratio != 1.0 or row["train_utterances"] == 5163), f"Invalid epoch in {history_path}: {row['epoch']}")
    return receipt, hashes, effective


def verify_teacher(root, arm, seed, record, teacher, feature_sha, alignment_sha, train_ids):
    path = root / arm / "difficulty" / "IEMOCAP" / f"{seed}.json"
    difficulty = read_json(path)
    require((difficulty["dataset"], difficulty["model"], difficulty["seed"], difficulty["arm"], difficulty["role"])
            == ("IEMOCAP", "m3net", seed, arm, "train")
            and difficulty["test_labels_read"] is False
            and difficulty["visual_observation"] == "shared"
            and difficulty["alignment_manifest_sha256"] == alignment_sha
            and difficulty["feature_manifest_sha256"] == feature_sha
            and difficulty["m3net_checkpoint_sha256"] == teacher["best"] == record["teacher_sha256"]
            and difficulty["m3net_validation_selection_sha256"] == teacher["selection"]
            and [row["id"] for row in difficulty["dialogues"]] == train_ids
            and sum(row["utterances"] for row in difficulty["dialogues"]) == 5163,
            f"Difficulty has wrong cohort or teacher: {path}")
    return digest(path, record["sha256"])


def scalar_metrics(record):
    result = {key: record["classification"][key] for key in tuple(METRICS)[:3]}
    calibration = record["calibration"]
    for key in ("ece", "mce", "nll"):
        result[key] = calibration[key]
    return {**result, "brier": calibration["brier_multiclass"], "cel": calibration["cel"]["total"],
            "cel_logp": calibration["cel_reference_logp"]["total"]}


def verify_metric_file(path, key, receipt, role, observation, role_alignment, lock_sha):
    arm, model, seed = key
    record = read_json(path)
    require((record["arm"], record["model"], record["seed"], record["dataset"], record["role"], record["observation"])
            == (*key, "IEMOCAP", role, observation)
            and record["checkpoint_sha256"] == receipt["checkpoint_sha256"]
            and record["selected_epoch"] == receipt["selected_epoch"]
            and record["final_selection_lock_sha256"] == lock_sha, f"Invalid metric binding for {path}")
    rows = record["rows"]
    require((record["dialogue_count"], rows) == COUNTS["IEMOCAP"][ROLES.index(role)]
            and rows == role_alignment["utterances"]
            and record["native_visual_valid_rows"] == role_alignment[f"{arm}_native_valid"]
            and record["shared_visual_valid_rows"] == role_alignment["shared_valid"], f"Coverage drift for {path}")
    classes = record["classification"]
    known = classes["labeled_rows"]
    require(known + classes["excluded_rows"] == rows, f"Unscored rows for {path}")
    if observation == "native":
        require(known == {"train": 5112, "validation": 646, "test": 1622}[role], f"Unexpected targets for {path}")
    else:
        require(known <= role_alignment["shared_valid"], f"Private coverage entered common metrics in {path}")
    verify_predictions(path, record)
    require(all(isfinite(value) and value >= 0 for value in scalar_metrics(record).values()), f"Non-finite metric in {path}")
    cal = record["calibration"]
    require(cal["n_bins"] == 15 and sum(row["count"] for row in cal["bins"]) == known,
            f"Calibration coverage mismatch in {path}")
    for cel_key in ("cel", "cel_reference_logp"):
        cel = cal[cel_key]
        by_removal = cel["by_removal"]
        require(set(by_removal) == set(VIEWS) and isclose(cel["total"], sum(by_removal.values()), abs_tol=1e-8),
                f"CEL removal accounting differs in {path}")
    return record


def keys_sha256(keys):
    return bytes_sha256(json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def verify_predictions(metric_path, record):
    predictions = metric_path.with_name(metric_path.name.replace("_metrics.json", "_predictions.csv"))
    digest(predictions, record["prediction_sha256"])
    classes = CLASSES["IEMOCAP"]
    counts, keys, included, probabilities = [0] * len(classes), [], [], []
    coverage = [0, 0, 0, 0]
    binary_fields = ("label_mask", "metric_include", "visual_valid", "visual_native_valid", "visual_shared_valid")
    columns = ["dialogue_id", "utterance_id", "utterance_index", *binary_fields, "predicted_class", *[f"p_{n}" for n in classes]]
    with predictions.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == columns, f"Prediction columns changed or expose targets: {predictions}")
        for row in reader:
            key = (row["dialogue_id"], row["utterance_id"], int(row["utterance_index"]))
            keys.append(key)
            flags = [int(row[name]) for name in binary_fields]
            require(all(flag in (0, 1) for flag in flags), f"Unexpected observation flags in {predictions}")
            known, use, seen, native, shared = flags
            common = record["observation"] == "shared"
            require(shared <= native and seen == (shared if common else native) and use == (known & shared if common else known),
                    f"Inconsistent scoring mask in {predictions}")
            p = [float(row[f"p_{name}"]) for name in classes]
            i = max(range(len(p)), key=p.__getitem__)
            require(all(isfinite(value) and 0 <= value <= 1 for value in p) and isclose(sum(p), 1, abs_tol=2e-6)
                    and row["predicted_class"] == classes[i], f"Invalid probabilities in {predictions}")
            coverage = [a + b for a, b in zip(coverage, (known, seen, native, shared))]
            if use:
                included.append(key)
                probabilities.append(p[i])
                counts[i] += 1
    require(len(keys) == len(set(keys)) == record["rows"]
            and keys_sha256(keys) == record["canonical_utterance_keys_sha256"]
            and keys_sha256(included) == record["metric_include_sha256"]
            and coverage == [record[name] for name in ("known_rows", "visual_valid_rows", "native_visual_valid_rows", "shared_visual_valid_rows")],
            f"Predictions are not aligned with scoring receipts: {predictions}")
    classification = record["classification"]
    verify_classification(classification, classes, counts)
    verify_calibration(record["calibration"], classification["accuracy"], len(included), probabilities)


def mean_sd(values):
    return mean(values), stdev(values)


def formatted(values):
    avg, sd = mean_sd(values)
    return f"{avg:.3f} ± {sd:.3f}"


def group_scored(rows, role=None):
    for (arm, model, seed, part, observation), result in rows.items():
        if role is not None and part != role:
            continue
        yield {
            "arm": arm, "model": model, "seed": seed, "role": part, "observation": observation,
            "checkpoint_epoch": result["selected_epoch"], "checkpoint_sha256": result["checkpoint_sha256"],
            "canonical_rows": result["rows"], "rows_scored": result["classification"]["labeled_rows"],
            "native_visual_valid_rows": result["native_visual_valid_rows"], "shared_visual_valid_rows": result["shared_visual_valid_rows"],
            "metric_include_sha256": result["metric_include_sha256"],
            **scalar_metrics(result),
            **{f"{item['class_name']}_{key}": item[key] for item in result["classification"]["classwise"]
               for key in ("precision", "recall", "f1", "support")},
        }


def report_csv(path, observations):
    observations = list(observations)
    numbers = tuple(METRICS) + tuple(f"{name}_{k}" for name in CLASSES["IEMOCAP"] for k in ("precision", "recall", "f1"))
    all_rows = [dict(row, summary="seed") for row in observations]
    keys = tuple(dict.fromkeys((row["arm"], row["model"], row["role"], row["observation"]) for row in observations))
    for arm, model, role, observation in keys:
        chosen = [row for row in observations if (row["arm"], row["model"], row["role"], row["observation"])
                  == (arm, model, role, observation)]
        base = {key: value for key, value in chosen[0].items()
                if key not in (*numbers, "checkpoint_epoch", "checkpoint_sha256", "seed")}
        statistics = {name: mean_sd([row[name] for row in chosen]) for name in numbers}
        all_rows.append({**base, "summary": "three_seed_mean", **{name: pair[0] for name, pair in statistics.items()}})
        all_rows.append({**base, "summary": "three_seed_sample_sd", **{name: pair[1] for name, pair in statistics.items()}})
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)


def score_list(results, arm, model, role, observation, seeds, metric):
    return [scalar_metrics(results[(arm, model, seed, role, observation)])[metric] for seed in seeds]


def training_report(model, records, results, artifacts, seeds):
    lines = [f"# IEMOCAP DenseFace 342 {MODEL[model]} 训练报告", "",
             "C100 和 DenseFace 均从新初始化训练。两组共享 Canonical Train／Validation、文本和音频、话语时间顺序、"
             "说话人、标签与观察掩码。两组仅改变视觉值与视觉投影输入维度。每组运行 3 个固定种子、80 轮，"
             "Validation Weighted-F1 同分时取最早轮次。选模评分覆盖全部 646 条 Validation 已知标签，视觉输入保持共同掩码。"
             " [训练配置](../downstream_v2/protocol.json) · [对齐审计](OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md)", "",
             "配对使用相同 Seed 和原始初始化规则。原构造器先初始化视觉投影，再初始化部分共享层；输入宽度改变会消耗不同的随机数，"
             "因此两组共享层的初始权重没有逐参数锁定。", ""]
    if model == "cmerc":
        lines += ["每组使用对应视觉和种子的本轮 M³Net 最佳权重逐对话重算 Train Difficulty。CMERC 主网络独立初始化，"
                  "沿用课程学习、五路原始训练对照、HSCL 与置信约束。12 个新权重统一锁定后才读取 Test 标签。", ""]
    else:
        lines += ["模型保留 GRU、说话人嵌入、低频超图、高频图与 concat_DHT 融合。使用 Adam（lr 0.0001，"
                  "weight decay 0.00003）、batch size 16、类加权 NLL、dropout 0.5。M³Net 的共同缺失掩码沿用 V2。", ""]
    lines += ["| 视觉 | Seed | 最佳轮 | Validation 选模 W-F1 | 共同 Validation W-F1 | 原生 Test W-F1 | 最佳权重 SHA-256 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for arm, seed in product(ARMS, seeds):
        key = (arm, model, seed)
        receipt = records[key]
        shared = scalar_metrics(results[(*key, "validation", "shared")])["weighted_f1"]
        native = scalar_metrics(results[(*key, "test", "native")])["weighted_f1"]
        lines.append(f"| {arm} | {seed} | {receipt['selected_epoch']} | {100*receipt['selected_validation_weighted_f1']:.3f} | "
                     f"{shared:.3f} | {native:.3f} | `{artifacts[key]['best']}` |")
    lines += ["", "权重、配置和逐轮日志的 SHA-256 见产物清单。实验目录保留最后一轮权重和最佳权重。"
              " [运行产物 SHA-256](DENSEFACE_ARTIFACT_SHA256.json) · [完整指标](IEMOCAP_ALL_ROLE_METRICS.csv)"]
    return "\n".join(lines) + "\n"


def summary_report(results, alignment, seeds):
    lines = ["# IEMOCAP 发布版 DenseFace 与 C100 对照", "",
             "共同条件保持完整对话。两组训练与选模使用相同的视觉有效槽，先比较共同有效且有标签的话语，"
             "再用同一批锁定权重按各组原生覆盖评价所有已知标签。原生结果同时反映表示和覆盖率，"
             "并包含相对训练掩码新增的视觉观测。共同 Validation 表保留锁定前的原始结果。"
             "最终重新评分的分类统计完全一致，概率指标允许数值运算造成的微小波动。均值和样本标准差基于三个 Seed。"
             " [索引和掩码对齐](OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md) · [逐 Seed 和分类别指标](IEMOCAP_ALL_ROLE_METRICS.csv)", "",
             "| 划分 | 对话／话语 | C100 原生有效 | DenseFace 原生有效 | 共同有效 |",
             "|---|---:|---:|---:|---:|"]
    for role in ROLES:
        tile = alignment["roles"][role]
        count = tile["utterances"]
        values = [f"{tile[name]:,} ({tile[name]/count:.2%})" for name in ("c100_native_valid", "denseface_native_valid", "shared_valid")]
        lines.append(f"| {role} | {tile['dialogues']}／{count:,} | {' | '.join(values)} |")
    for observation, role in product(OBSERVATIONS, ROLES):
        common = results[("c100", "m3net", seeds[0], role, observation)]["classification"]["labeled_rows"]
        lines += ["", f"## {DISPLAY[observation]} · {role}", "", f"每个 Seed 计分 {common:,} 条话语。", "",
                  "| 指标 | M³Net C100 | M³Net DenseFace | CMERC C100 | CMERC DenseFace |",
                  "|---|---:|---:|---:|---:|"]
        for key, title in METRICS.items():
            nums = [formatted(score_list(results, arm, model, role, observation, seeds, key))
                    for model, arm in product(MODEL, ARMS)]
            lines.append(f"| {title} | {' | '.join(nums)} |")
    lines += ["", "## Test Weighted-F1 与历史结果", "",
              "| 方法 | 历史 C100 | 本轮 C100 原生 | 本轮 DenseFace 原生 | 论文 Table 4 | DenseFace 距论文 |",
              "|---|---:|---:|---:|---:|---:|"]
    for model, title in MODEL.items():
        baseline = score_list(results, "c100", model, "test", "native", seeds, "weighted_f1")
        published = score_list(results, "denseface", model, "test", "native", seeds, "weighted_f1")
        historical_avg, historical_sd = HISTORICAL[model]
        lines.append(f"| {title} | {historical_avg:.3f} ± {historical_sd:.3f} | {formatted(baseline)} | {formatted(published)} | "
                     f"{PAPER[model]:.2f} | {PAPER[model]-mean(published):+.3f} 点 |")
    lines += ["", "历史 C100 权重采用 C100 原生视觉覆盖训练。本轮两组使用共同掩码训练，故历史列仅作参照。"
              "论文的输入和实际作者验证名单无法完整恢复。 [历史训练结果](../downstream_v2/FINAL_BASELINE_COMPARISON.md)"
              f" · [论文 Table 4]({PAPER_LINK})", "",
              "CEL 为五路原始消融下真实类概率正向差的总和，并保留发布代码 log-p 和。CEL 的总和受行数影响，"
              "应在相同角色和计分群体内比较。ECE／MCE 用 15 个等宽置信区间，NLL 和 Brier 使用六类完整概率。"
              " [统一指标实现](../downstream_v2/metrics.py)"]
    return "\n".join(lines) + "\n"


def differences(results, role, observation, seeds):
    return {model: [b - a for a, b in zip(score_list(results, "c100", model, role, observation, seeds, "weighted_f1"),
                                         score_list(results, "denseface", model, role, observation, seeds, "weighted_f1"))]
            for model in MODEL}


def decision_report(results, seeds):
    common = differences(results, "validation", "shared", seeds)
    native = differences(results, "test", "native", seeds)
    lines = ["# IEMOCAP 发布版 DenseFace 复现决策", "",
             "已完成两个视觉条件、两个模型、三个固定 Seed 共 12 次重新训练。所有配置按 Validation 锁定。"
             "原版 342 维缓存按 ID 恢复，并用于当前 IEMOCAP 冻结文本、音频和 Canonical 协议。"
             " [模型与覆盖对照](OFFICIAL_FEATURE_REPRODUCTION_COMPARISON.md)", "",
             "| 方法 | 共同 Validation Δ W-F1（DenseFace − C100） | 原生 Test Δ W-F1（DenseFace − C100） | DenseFace 原生 Test W-F1 | 论文 Table 4 |",
             "|---|---:|---:|---:|---:|"]
    for model, title in MODEL.items():
        value = score_list(results, "denseface", model, "test", "native", seeds, "weighted_f1")
        lines.append(f"| {title} | {formatted(common[model])} | {formatted(native[model])} | {formatted(value)} | {PAPER[model]:.2f} |")
    paper_gap = {model: PAPER[model] - mean(score_list(results, "denseface", model, "test", "native", seeds, "weighted_f1"))
                 for model in MODEL}
    native_gain = {arm: [c - m for m, c in zip(score_list(results, arm, "m3net", "test", "native", seeds, "weighted_f1"),
                                             score_list(results, arm, "cmerc", "test", "native", seeds, "weighted_f1"))]
                   for arm in ARMS}
    reached = [MODEL[model] for model, gap in paper_gap.items() if gap <= 0]
    outcome = f"本轮达到 Table 4 W-F1 数值的方法为 {'、'.join(reached)}。" if reached else "两套模型均未达到 Table 4 的 W-F1。"
    directions = "，".join(f"{MODEL[model]} {sum(delta > 0 for delta in common[model])}/{len(seeds)} 个 Seed 改善"
                          for model in MODEL)
    lines.extend(["", f"共同 Validation 中，{directions}。原生 Test 的同 Seed CMERC−M³Net W-F1 变化在 C100 为 "
                  f"{formatted(native_gain['c100'])} 点，在 DenseFace 为 {formatted(native_gain['denseface'])} 点。论文为 +2.37 点。",
                  "", f"{outcome} 论文值减本轮 DenseFace 均值分别为 {paper_gap['m3net']:+.3f} 和 {paper_gap['cmerc']:+.3f} 个百分点。"
                  "本轮验证的是发布视觉表示在固定 V2 协议中的效果。原始 RoBERTa 任务权重、OpenSMILE 数值来源和作者实际选模记录仍有未恢复项。",
                  "", "正式结果按视觉条件分别归档。共同 Validation 对照隔离了覆盖率。原生 Test 同时反映表示与覆盖差异。"
                  "本轮根据预先锁定的方案报告 Test 指标，未据此选择任何视觉版本或训练超参数。"
                  " [共同 Validation 指标](C100_VS_DENSEFACE_VALIDATION.csv) · [产物 SHA-256](DENSEFACE_ARTIFACT_SHA256.json)"])
    return "\n".join(lines) + "\n"


def load_artifacts(root, aligned, manifest, pretest_only):
    alignment_path = aligned / "ALIGNMENT_RECEIPT.json"
    alignment_sha = digest(alignment_path, (aligned / "ALIGNMENT_RECEIPT.sha256").read_text().strip())
    alignment = read_json(alignment_path)
    protocol = read_json(PROTOCOL)
    feature_sha = digest(manifest, protocol["feature_manifest_sha256"])
    source = {"canonical_sha256": CANONICAL_SHA, "feature_manifest_sha256": feature_sha,
              "alignment_manifest_sha256": alignment_sha, "protocol_sha256": sha256(PROTOCOL)}
    require(alignment["canonical_sha256"] == CANONICAL_SHA and alignment["feature_manifest_sha256"] == feature_sha
            and alignment["test_label_access"] is False, "Alignment source receipt differs")
    canonical = REPO / "canonical_split/canonical_split_manifest.json"
    digest(canonical, CANONICAL_SHA)
    train_ids = read_json(canonical)["datasets"]["IEMOCAP"]["splits"]["train"]["dialogue_ids"]
    seeds = protocol["seeds"]
    roster = tuple(product(ARMS, MODEL, seeds))
    records, artifacts, pretest, results, measures, common_masks = {}, {}, {}, {}, {}, {}
    lock, lock_sha = None, None
    if not pretest_only:
        lock_path = root / "FINAL_TEST_ONLY.json"
        lock_sha = digest(lock_path, (root / "FINAL_TEST_ONLY.sha256").read_text().strip())
        lock = read_json(lock_path)
        require(all(lock[key] == value for key, value in source.items()) and lock["phase"] == "FINAL_TEST_ONLY"
                and lock["test_labels_opened_at_lock"] is False
                and set(lock["checkpoints"]) == {f"{arm}/{model}/{seed}" for arm, model, seed in roster}, "Invalid Test barrier")
    for arm, model, seed in roster:
        key = (arm, model, seed)
        record, proof, effective = selection(root, *key, protocol, feature_sha, alignment_sha)
        records[key], artifacts[key] = record, proof
        if model == "m3net":
            require(record["difficulty"] is None, f"M³Net has a curriculum receipt: {key}")
        else:
            proof["difficulty"] = verify_teacher(root, arm, seed, record["difficulty"], artifacts[(arm, "m3net", seed)],
                                                feature_sha, alignment_sha, train_ids)
        require(effective["difficulty"] == record["difficulty"], f"Effective configuration changed difficulty for {key}")
        folder = job_name(*key)
        path = root / "pretest" / folder / "shared_validation_metrics.json"
        pretest[key] = verify_metric_file(path, key, record, "validation", "shared", alignment["roles"]["validation"], None)
        proof["pretest_metrics"] = digest(path)
        candidate = pretest[key]
        require(candidate["label_audit"] is None and all(candidate[key] == value for key, value in source.items()),
                f"Pre-Test Validation contains unexpected labels or provenance: {path}")
        if lock is None:
            results[(*key, "validation", "shared")] = candidate
            continue
        entry = lock["checkpoints"][f"{arm}/{model}/{seed}"]
        require(entry["checkpoint_sha256"] == proof["best"] and entry["selection_sha256"] == proof["selection"]
                and entry["common_validation_receipt_sha256"] == proof["pretest_metrics"]
                and entry["selected_epoch"] == record["selected_epoch"]
                and lock["common_validation_include_sha256"] == candidate["metric_include_sha256"]
                and lock["common_validation_scored_rows"] == candidate["classification"]["labeled_rows"],
                f"Selection or pretest receipts changed after Test lock: {key}")
        proof["evaluation"] = {}
        for role, observation in product(ROLES, OBSERVATIONS):
            path = root / "evaluation" / folder / f"{observation}_{role}_metrics.json"
            metrics = verify_metric_file(path, key, record, role, observation, alignment["roles"][role], lock_sha)
            require(all(metrics[key] == value for key, value in source.items()), f"Evaluation provenance changed: {path}")
            if role == "test":
                audit = metrics["label_audit"]
                require(audit["known_labels"] == metrics["known_rows"] and audit["unknown_labels"] == metrics["rows"] - metrics["known_rows"]
                        and audit["target_seal_sha256"] == (root / "FINAL_TEST_LABELS.sha256").read_text().strip()
                        and len(audit["source_files_sha256"]) == 31,
                        f"Final source-label provenance differs: {path}")
            else:
                require(metrics["label_audit"] is None, f"Test supervision appeared in {role}: {path}")
            if role == "validation" and observation == "shared":
                candidate_scores = scalar_metrics(candidate)
                check_scores = {name: isclose(value, candidate_scores[name], rel_tol=0,
                                              abs_tol=1e-3 if name in ("cel", "cel_logp") else 2e-5)
                                for name, value in scalar_metrics(metrics).items()}
                require(metrics["metric_include_sha256"] == candidate["metric_include_sha256"]
                        and metrics["classification"] == candidate["classification"] and all(check_scores.values()),
                        f"Locked Validation result changed: {path}")
            results[(*key, role, observation)] = metrics
            proof["evaluation"][f"{observation}_{role}"] = {"metrics_sha256": digest(path),
                                                             "predictions_sha256": metrics["prediction_sha256"]}
    for key, metrics in results.items():
        role, observation = key[-2:]
        canonical_digest = metrics["canonical_utterance_keys_sha256"]
        require(common_masks.setdefault(role, canonical_digest) == canonical_digest,
                f"Canonical row order differs for {key}")
        ordered_scored = (metrics["metric_include_sha256"], metrics["classification"]["labeled_rows"],
                          tuple(item["support"] for item in metrics["classification"]["classwise"]))
        require(measures.setdefault((role, observation), ordered_scored) == ordered_scored,
                f"Arms or Seed differ in the scored rows or class supports: {key}")
    require(len(results) == (12 if pretest_only else 72), "Incomplete run roster")
    return records, results, pretest, artifacts, alignment, seeds, source, lock_sha


def publish(root, aligned, manifest, output, pretest_only):
    records, results, pretest, artifacts, alignment, seeds, source, lock_sha = load_artifacts(root, aligned, manifest, pretest_only)
    output.mkdir(parents=True, exist_ok=True)
    names = (VALIDATION_CSV,) if pretest_only else (VALIDATION_CSV, ALL_CSV, ARTIFACTS, "DENSEFACE_M3NET_TRAINING_REPORT.md",
        "DENSEFACE_CMERC_TRAINING_REPORT.md", "OFFICIAL_FEATURE_REPRODUCTION_COMPARISON.md", "FINAL_IEMOCAP_REPRODUCTION_DECISION.md")
    require(not any((output / name).exists() for name in names), "Publication would replace a prior result")
    with TemporaryDirectory(dir=output) as staging:
        target = Path(staging)
        validation = {**results, **{(*key, "validation", "shared"): record for key, record in pretest.items()}}
        report_csv(target / VALIDATION_CSV, group_scored(validation, "validation"))
        if not pretest_only:
            report_csv(target / ALL_CSV, group_scored(results))
            for model, path in (("m3net", names[3]), ("cmerc", names[4])):
                (target / path).write_text(training_report(model, records, results, artifacts, seeds), encoding="utf-8")
            (target / names[5]).write_text(summary_report(validation, alignment, seeds), encoding="utf-8")
            (target / names[6]).write_text(decision_report(results, seeds), encoding="utf-8")
            write_json(target / ARTIFACTS, {**source, "test_lock_sha256": lock_sha,
                       "role_alignment_counts": alignment["roles"],
                       "training_and_evaluation": {"/".join(str(x) for x in key): value for key, value in artifacts.items()},
                       "release_sha256": {name: sha256(target / name) for name in names if name != ARTIFACTS}})
        for name in names:
            (target / name).replace(output / name)
    print(f"Verified {len(records)} selections and {len(results)} aggregate metric receipts; wrote {len(names)} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--pretest-only", action="store_true")
    args = parser.parse_args()
    publish(args.root, args.aligned or args.root / "aligned", args.manifest, args.output, args.pretest_only)


if __name__ == "__main__":
    main()
