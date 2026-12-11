"""Publish aggregate V0/independent-V3/Official representation diagnostics."""

import csv
from hashlib import sha256
import json
from pathlib import Path


REVIEW = "PENDING_HUMAN_REVIEW"
TABLES = ("V0_V3_FEATURE_COMPARISON", "OFFICIAL_V3_FEATURE_COMPARISON", "FEATURE_DISTRIBUTION",
          "UTTERANCE_ALIGNMENT_AUDIT", "V3_UNIFORM_COVERAGE")
PUBLIC = ("FINAL_REPORT.md", *(name + ".csv" for name in TABLES), "DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json")
FORBIDDEN = {"utterance_id", "dialogue_id", "source_utterance_index", "ground_truth", "label", "labels",
             "feature_vector", "features", "probabilities", "text", "transcript", "speaker_embedding"}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


def _write_json(path, value):
    path.write_text(_json(value) + "\n", encoding="utf-8")


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: _json(v) if isinstance(v, (dict, list, tuple)) else v for k, v in r.items()} for r in rows)


def _value(value):
    if value is None:
        return "不可估计"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _table(fields, rows):
    header = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    body = ["| " + " | ".join(_value(r.get(k)).replace("|", "\\|").replace("\n", " ") for k in fields) + " |" for r in rows]
    return "\n".join(header + body)


def _selected_table(rows, preferred):
    fields = [key for key in preferred if any(key in row for row in rows)]
    return _table(fields, rows) if rows and fields else "当前没有可展示的完整聚合记录。"


def _checks(manifest):
    names = ("encoder_same_crop_check", "same_crop_encoder_check", "encoder_consistency", "same_crop_replay")
    return next((manifest[name] for name in names if name in manifest), None)


def _source_files(package):
    excluded = {"private", "local", "cache", "caches", "__pycache__", "weights", "runtime", "artifacts", "outputs", "runs"}
    return sorted(path for path in package.rglob("*") if path.is_file() and not path.is_symlink()
                  and path.suffix.lower() in {".py", ".md", ".json"}
                  and not any(part.lower() in excluded or part.startswith(".") for part in path.relative_to(package).parts[:-1])
                  and not path.name.startswith(".")
                  and (path.suffix.lower() == ".py" or not any(x in path.stem.lower() for x in ("cache", "private"))))


def _findings(tables, manifest):
    lines = []
    paired = [r for r in tables["V0_V3_FEATURE_COMPARISON"] if r.get("record_type") == "paired_summary"]
    for row in paired:
        lines.append(f"- {row.get('split', '未记录 split')} / {row.get('cohort', '共同有效队列')}："
                     f"配对 {row.get('n_rows', '未记录')} 条，cosine 均值 {_value(row.get('cosine_mean'))}、"
                     f"MAE {_value(row.get('mae'))}、RMSE {_value(row.get('rmse'))}、"
                     f"linear CKA {_value(row.get('linear_cka'))}。这些值描述同话语在不同视觉处理路径下的表示差异。")
    if not paired:
        lines.append("- 尚无完整 V0/独立 V3 配对汇总，不能推断表示一致或不一致。")
    lines += ["相同 encoder 的证据必须来自同一 crop 的 CPU/GPU 或实现回放比较。V0/V3 数值不同可能来自人脸选择、框/对齐、时间采样与池化，"
              "不能从不同 crop 的特征差异反推 encoder 错误。低 cosine 或非逐维相等也不能单独证明新表示失败。"
              "反之，真实独立编码可能恰好数值相等；这类行不能强制剔除，是否拷贝必须由无 V0 copy 的来源谱系证明。",
              "是否统一 V3 与是否值得启动 CMERC 再训练须结合独立重算覆盖、配对分布偏移及冻结线性诊断一起判断。"
              "本轮没有训练 CMERC，也不以 Official 逐维相等作为接受标准。"]
    checks = _checks(manifest)
    if checks is not None:
        lines += ["同 crop encoder 核验的实际记录：", "```json\n" + _json(checks) + "\n```"]
    return lines


def _linear_section(tables, manifest):
    diagnostics = manifest.get("linear_diagnostics", manifest.get("linear_probe"))
    rows = [r for name in ("V0_V3_FEATURE_COMPARISON", "OFFICIAL_V3_FEATURE_COMPARISON")
            for r in tables[name] if r.get("record_type") == "linear_probe"]
    if diagnostics is None and not rows:
        return ["## 冻结线性诊断与决策边界", "尚未提供完成的线性诊断记录，不据特征相似度替代下游证据。"]
    return ["## 冻结线性诊断与决策边界",
            _selected_table(rows, ("comparison", "train_n", "validation_n", "train_source", "evaluation_source", "scaler_source",
                                   "accuracy", "weighted_f1", "macro_f1", "status")),
            "```json\n" + _json(diagnostics) + "\n```",
            "该诊断属于固定 Train/Validation 协议下的轻量表示比较。其指标不等于 CMERC 多模态性能，不证明人物匹配或情绪标签保持正确。"
            "标准化、超参数和样本口径须以记录为准，不能用 Test 或反复选择 Validation 最好结果扩张结论。"]



def _geometry_section(tables):
    rows = [r for r in tables["V0_V3_FEATURE_COMPARISON"] if r.get("record_type") == "selected_frame_track_comparison"]
    alignment = [r for r in tables["UTTERANCE_ALIGNMENT_AUDIT"] if r.get("record_type") == "geometry_alignment_summary"]
    if not rows and not alignment:
        return []
    return ["## 所选框、帧与轨迹的几何对比",
            _selected_table(rows, ("split", "cohort", "n_cases", "v0_geometry_verified_cases", "geometry_comparable_cases", "uncomparable_cases",
                                   "matched_frames", "v0_frame_matching_denominator", "v3_frame_matching_denominator", "utterance_mean_iou_n",
                                   "box_iou_frame_weighted_mean", "box_iou_utterance_mean")),
            "n_cases 是该队列话语数，geometry_comparable_cases 是具备可比较几何记录的话语数；matched_frames 为时间邻近的一对一匹配帧数，"
            "其 V0/V3 帧分母分别列出。IoU 只在实际时间匹配帧上计算，frame-weighted 与 utterance-weighted 均值分开。"
            "utterance_mean_iou_n 是确有时间匹配帧的话语分母；不可比较或未匹配的样本不被赋零 IoU。这是所选框的几何重合，不是人工说话人匹配率。",
            _selected_table(rows, ("split", "cohort", "n_cases", "v0_frame_count_n", "v0_frame_count_mean", "v3_frame_count_n", "v3_frame_count_mean",
                                   "v0_selected_track_count_n", "v0_selected_track_count_mean", "v3_selected_track_count_n", "v3_selected_track_count_mean")),
            "帧数和轨迹数各自的 _n 是可观测话语分母，尤其旧轨迹数只统计可验证旧几何的话语，不能统一以 n_cases 解释。完整数量与可比较性见 CSV；同一句的轨迹碎片不当作不同真实人物。",
            _selected_table(alignment, ("split", "cohort", "n_cases", "selected_v3_tracks_with_any_sface_fallback",
                                        "selected_v3_track_observation_sface_fallback_events", "alignment_pixel_error_status")),
            "SFace fallback 事件覆盖所选轨迹内全部观测，不是至多 32 个实际编码 crop 中的精确事件数；"
            "缺少全部 V3 所选灰度 crop 时，逐像素对齐误差不可估计，不能补成零误差。"]


def _distribution_section(rows):
    source = [r for r in rows if r.get("record_type") == "source_summary"]
    shifts = [r for r in rows if r.get("record_type") == "train_validation_shift_summary"]
    source.sort(key=lambda r: (r.get("cohort") != "official_v3_common", r.get("split", ""), r.get("cohort", ""), r.get("source", "")))
    return ["## 特征分布与 Train/Validation 漂移",
            _selected_table(source, ("split", "source", "cohort", "n_rows", "n_dimensions", "coordinate_mean", "coordinate_std",
                                     "coordinate_minimum", "coordinate_maximum", "row_l2_mean", "row_l2_median", "row_std_mean", "row_std_median",
                                     "zero_norm_rows", "constant_dimensions", "status")),
            "Official 与 V3 的分布主比较使用 official_v3_common 的相同样本；own_valid 是各自不同的有效队列，只作各来源描述，不能直接判断哪条表示更好。",
            _selected_table(shifts, ("source", "cohort", "n_train", "n_validation", "js_divergence_mean", "js_distance_mean", "wasserstein_mean",
                                     "validation_outside_train_envelope_fraction_mean", "relative_covariance_difference", "covariance_shift_status",
                                     "standardized_mean_shift_undefined_dimensions", "status")),
            "分布和漂移的各维记录保存在 FEATURE_DISTRIBUTION.csv。固定分箱及标准化参数仅由 Train 拟合；Validation 的超界观测保留在尾部桶。"
            "JS divergence 与 sqrt(JS) distance 分开，协方差差异与样本分母一起解释。分布偏移不自动等于有害偏移；是否影响预测需结合固定线性诊断。"]


def render_report(tables, manifest):
    paired = [r for r in tables["V0_V3_FEATURE_COMPARISON"] if r.get("record_type") == "paired_summary"]
    official = [r for r in tables["OFFICIAL_V3_FEATURE_COMPARISON"] if r.get("record_type") == "paired_summary"]
    official.sort(key=lambda r: (not (r.get("cohort") == "all_joint_valid" and r.get("left") == "official" and r.get("right") == "v3"),
                                 r.get("split", ""), r.get("cohort", ""), r.get("right", "")))
    alignment = [r for r in tables["UTTERANCE_ALIGNMENT_AUDIT"] if r.get("record_type") != "geometry_alignment_summary"]
    lines = ["# MELD V0 / 独立 V3 / Official DenseFace 特征一致性审计",
             f"`Train/Validation` · `{REVIEW}` · `human_annotations=0`",
             "本轮审计冻结 DenseFace 表示、话语对齐与独立 V3 覆盖。Official 是来源不同的参考表示，不是逐维真值。"
             "独立 V3 的每行必须来自无 V0 回填的独立编码来源；可复用已验证的独立 raw pool 并补编码缺失项，不能用 combined 继承 V0 的特征制造数值相等。",
             "## 真实配对结果与研究判断", *_findings(tables, manifest),
             *([manifest["scientific_judgment_markdown"]] if manifest.get("scientific_judgment_markdown") else []),
             "## 样本对齐与比较队列",
             _selected_table(alignment,
                             ("split", "record_type", "cohort", "n_rows", "n_canonical_rows", "n_total", "count", "common", "old_only", "new_only", "both_invalid",
                              "keys_equal", "keys_unique", "order_equal", "status")),
             "逐话语对应使用完整 Canonical 键和顺序核验，公开文件只保留聚合计数与签名。共同有效、仅旧有效、仅新有效与双方无效分开统计；"
             "缺失特征的零向量不应混入共同有效队列的相似度。Official 比较还须与其自身有效 mask 取交集。",
             "## V0 与独立 V3：同话语配对",
             _selected_table(paired, ("split", "cohort", "left", "right", "source_left", "source_right", "n_rows", "n_dimensions",
                                     "cosine_defined_rows", "cosine_undefined_rows", "cosine_mean", "cosine_median", "cosine_minimum", "cosine_min",
                                     "pearson_row_mean", "mae", "rmse", "max_abs", "row_l1_mean", "row_l2_mean", "linear_cka", "bitwise_equal_rows", "within_tolerance_rows")),
             "余弦/Pearson 未定义的行数须与有效分母一同解释。bitwise_equal_rows 与固定容差内行数仅描述数值接近程度，不是拷贝来源判定或接受门槛。中心化 CKA 描述整体表示结构，不等于逐话语匹配准确率。"
             "完整分位数、协方差比较和各维统计见 V0_V3_FEATURE_COMPARISON.csv；不因部分维度近似相同就宣称全表示一致。",
             *_geometry_section(tables),
             "## Official 对比：参考而非接受门槛",
             "优先报告 all_joint_valid 中 official→v3 的完整共同有效主比较；其它共同/旧有/新增分层及 official→v0 行作为参考单独标识。",
             _selected_table(official, ("split", "cohort", "left", "right", "source_left", "source_right", "n_rows", "n_dimensions",
                                       "cosine_mean", "cosine_median", "pearson_row_mean", "mae", "rmse", "linear_cka", "interpretation")),
             "Official 的历史编码流程、人物选择和预处理不等同于本轮独立 V3。对其相似或不相似仅作参考，不能据此强迫 V3 改成相同数值，"
             "也不能把低相似度当作恢复错误或 encoder 错误的直接证据。",
             *_distribution_section(tables["FEATURE_DISTRIBUTION"]),
             "## 独立统一 V3 覆盖",
             _selected_table(tables["V3_UNIFORM_COVERAGE"], ("split", "method", "cohort", "emotion", "total", "accepted", "coverage", "v0_accepted", "retained_v0_cohort_independently", "independently_recomputed",
                                                          "reused_v0_rows", "new_vs_v0", "lost_vs_v0", "invalid", "status")),
             "统一 V3 的候选有效行应来自独立编码，原 V0 保留策略本身不证明新编码一致。公开覆盖统计不能替代私有档案的完整行键、dtype、shape、"
             "有限性、mask 与 invalid 零值核验；编码失败须显式记录，不能以 V0 数值回填。",
             *_linear_section(tables, manifest), "## 决策与局限",
             "优先区分 encoder 实现一致性、crop/时间选择引起的表示变化、样本覆盖变化及预测诊断。只有同 crop 回放一致、独立 V3 完整性与覆盖证据齐全，"
             "才具备讨论统一输入表示的基础；CMERC 再训练是否有价值仍需研究判断，不能把本轮线性诊断说成已训练 CMERC。",
             "人审标注为零，所有匹配与可靠覆盖结论保持 PENDING_HUMAN_REVIEW。保留原接受不等于人工重新认证，新的技术可用性不等于人物身份正确。",
             "本轮源访问限定显式 Train/Validation 白名单，不读取 Test。报告不复制原文、逐样本标签、完整特征、媒体、身份向量或模型权重。"]
    verification = manifest.get("verification")
    if verification:
        lines += ["## 验证", "```json\n" + _json(verification) + "\n```"]
    lines += ["## 公共产物", "[V0/V3](V0_V3_FEATURE_COMPARISON.csv) · [Official 参考](OFFICIAL_V3_FEATURE_COMPARISON.csv) · "
              "[分布](FEATURE_DISTRIBUTION.csv) · [对齐](UTTERANCE_ALIGNMENT_AUDIT.csv) · [独立 V3 覆盖](V3_UNIFORM_COVERAGE.csv) · "
              "[来源](DATA_SOURCE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)"]
    return "\n\n".join(lines) + "\n"


def publish(output, tables, manifest):
    output = Path(output)
    if set(tables) != set(TABLES):
        raise ValueError("Expected exactly the five aggregate feature-audit tables")
    for rows in tables.values():
        for row in rows:
            if FORBIDDEN & set(row):
                raise ValueError("Public feature audit cannot contain per-utterance data")
            if str(row.get("split", "")).lower() == "test":
                raise ValueError("Feature audit is restricted to Train/Validation")
    output.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        _csv(output / (name + ".csv"), tables[name])
    (output / "FINAL_REPORT.md").write_text(render_report(tables, manifest), encoding="utf-8")
    provenance = {**manifest, "human_review_status": REVIEW, "human_annotations_received": 0,
                  "official_interpretation": "reference_only_not_dimensionwise_ground_truth",
                  "public_output_sha256": {p: sha256((output / p).read_bytes()).hexdigest() for p in PUBLIC
                                           if p not in ("DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json")}}
    _write_json(output / "DATA_SOURCE_MANIFEST.json", provenance)
    repo = Path(__file__).resolve().parents[1]
    files = [output / p for p in PUBLIC if p != "SHA256_MANIFEST.json"] + _source_files(Path(__file__).parent)
    inventory = {}
    for path in files:
        try:
            key = str(path.resolve().relative_to(repo))
        except ValueError:
            key = str(path.resolve())
        inventory[key] = sha256(path.read_bytes()).hexdigest()
    _write_json(output / "SHA256_MANIFEST.json", {"algorithm": "sha256", "files": inventory})
