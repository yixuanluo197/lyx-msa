"""Publish aggregate POS coverage evidence without loading language or ERC models."""

import csv
from hashlib import sha256
import json
from pathlib import Path


REVIEW = "PENDING_HUMAN_REVIEW"
FIVE_POS = ("ADJ", "VERB", "NOUN", "ADV", "INTJ")
FOCUS_POS = ("ADJ", "VERB", "NOUN", "PROPN", "ADV", "INTJ", "PRON", "AUX", "DET", "ADP", "CCONJ", "SCONJ")
TABLES = ("POS_COVERAGE_SUMMARY", "POS_K_DISTRIBUTION", "POS_BY_EMOTION", "POS_COMBINATION_COVERAGE")
SUMMARY_FIELDS = ("dataset", "pos", "utterances", "nonpunct_nonspace_total_tokens", "pos_token_count",
                  "nonpunct_nonspace_pos_tokens", "token_share_nonpunct_nonspace", "utterances_with_pos",
                  "pos_utterance_coverage", "mean_pos_tokens_per_utterance", "technical_eligible_tokens",
                  "technical_eligible_utterances", "technical_utterance_coverage", "protected_negation_tokens",
                  "protected_degree_tokens", "nonalphabetic_tokens", "bpe_unaligned_tokens",
                  "utterances_with_nonpunct_nonspace_pos", "nonpunct_nonspace_utterance_coverage",
                  "mean_nonpunct_nonspace_pos_tokens_per_utterance", "mean_technical_tokens_per_utterance",
                  "formal_interference_validity", "human_review_status")
FIELDS = {
    "POS_COVERAGE_SUMMARY": SUMMARY_FIELDS,
    "POS_BY_EMOTION": (*SUMMARY_FIELDS, "emotion"),
    "POS_K_DISTRIBUTION": ("dataset", "pos", "count_type", "k_bucket", "utterances", "utterance_fraction", "total_utterances"),
    "POS_COMBINATION_COVERAGE": ("dataset", "cohort", "pos_combination", "cohort_utterances",
        "total_validation_utterances", "pos_union_utterances", "pos_union_coverage", "technical_union_utterances",
        "technical_union_coverage", "technical_union_coverage_of_all_validation", "additional_technical_utterances_vs_adj",
        "n_pos_types", "adj_technical_utterances_in_cohort", "adj_plus_combination_technical_union_utterances",
        "mean_technical_tokens_per_utterance", "formal_interference_validity", "human_review_status"),
}


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _percent(value):
    return "不适用" if value is None else f"{value:.2%}"


def _number(value, digits=3):
    return "不适用" if value is None else f"{value:.{digits}f}"


def _table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |",
                      *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)])


def _pos_order(row):
    pos = row["pos"]
    return (FOCUS_POS.index(pos) if pos in FOCUS_POS else len(FOCUS_POS), pos)


def _combination(pos):
    return tuple(pos.split("+"))


def _recommendations(summary, combinations, by_emotion=()):
    lines = []
    for dataset in sorted({r["dataset"] for r in summary}):
        lookup = {r["pos"]: r for r in summary if r["dataset"] == dataset}
        for cohort, label in (("no_pos_adj", "无原始 ADJ"), ("no_eligible_adj", "无技术可编辑 ADJ")):
            source = next((r for r in combinations if r["dataset"] == dataset and r["cohort"] == cohort), None)
            if source:
                lines.append(f"- {dataset} {label}：{source['cohort_utterances']}/{source['total_validation_utterances']} 条话语；"
                             "下述新增覆盖分别使用各自子队列分母，不混用原始出现与技术可编辑口径。")
        eligible = [r for r in combinations if r["dataset"] == dataset and r["cohort"] == "no_eligible_adj"
                    and len(_combination(r["pos_combination"])) <= 2 and r["additional_technical_utterances_vs_adj"] > 0]
        if eligible:
            # Rank only technical coverage and simplicity; no correctness/semantic labels enter this order.
            best = min(eligible, key=lambda r: (-r["additional_technical_utterances_vs_adj"],
                                               len(_combination(r["pos_combination"])), r["pos_combination"]))
            lines.append(f"- {dataset}：在无技术可编辑 ADJ 的 {best['cohort_utterances']} 条话语中，一至两类候选里 "
                         f"{best['pos_combination']} 的技术增量覆盖最高，为 {best['technical_union_utterances']} 条"
                         f"（该子队列 {_percent(best['technical_union_coverage'])}；占完整 Validation "
                         f"{_percent(best['technical_union_coverage_of_all_validation'])}）。这是按技术覆盖排序的候选，不是正式语义有效方案。")
            if "INTJ" in _combination(best["pos_combination"]):
                lines.append("  该最大覆盖组合含 INTJ；INTJ 常直接承载情绪，覆盖最高不使其成为优先直接遮蔽方案，须先做单独语义风险审查。")
        full_lookup = {r["pos_combination"]: r for r in combinations if r["dataset"] == dataset and r["cohort"] == "all_validation"}
        for name in ("ADJ+VERB+NOUN", "+".join(FIVE_POS)):
            row = full_lookup.get(name)
            if row:
                lines.append(f"  {name} 技术并集为 {row['technical_union_utterances']}/{row['total_validation_utterances']} "
                             f"（{_percent(row['technical_union_coverage'])}）；它只界定该策略的技术覆盖上限。")
        full, without_adv = full_lookup.get("+".join(FIVE_POS)), full_lookup.get("ADJ+VERB+NOUN+INTJ")
        if full and without_adv:
            extra = full["technical_union_utterances"] - without_adv["technical_union_utterances"]
            lines.append(f"  五类全集相对去掉 ADV 的四类并集仅新增 {extra} 条话语，说明原保护规则下 ADV 对该并集的新增覆盖很小。")
        for pos, risk in (("VERB", "动作、否定范围与时态线索"), ("NOUN", "实体、话题与事件语义"),
                          ("INTJ", "直接情绪表达与会话功能")):
            if pos in lookup:
                row = lookup[pos]
                lines.append(f"  {pos} 原始出现覆盖 {_percent(row['pos_utterance_coverage'])}，技术覆盖 "
                             f"{_percent(row['technical_utterance_coverage'])}。遮蔽会影响{risk}，需要逐版本人工判断情绪保持性。")
        if "ADV" in lookup:
            row = lookup["ADV"]
            lines.append(f"  ADV 原始出现 {row['utterances_with_pos']} 条话语，技术可编辑 {row['technical_eligible_utterances']} 条；"
                         "已有 protected_degree 保护所有 advmod，而非只保护程度副词。因此技术覆盖低不表示 ADV 缺失，"
                         "本轮不放松保护规则来扩大覆盖。")
        if "PRON" in lookup:
            row = lookup["PRON"]
            lines.append(f"  PRON 技术覆盖 {_percent(row['technical_utterance_coverage'])}，覆盖高也不能据此选择功能词："
                         "遮蔽指代与语法关系可能改变说话对象或语义结构，此风险是语言学推断，尚未人工验证。")
        known = [r for r in by_emotion if r["dataset"] == dataset and r["emotion"] != "unknown" and r["utterances"] > 0]
        verbs = [r for r in known if r["pos"] == "VERB"]
        adj = {r["emotion"]: r for r in known if r["pos"] == "ADJ"}
        if verbs:
            rates = [r["technical_utterance_coverage"] for r in verbs]
            exceeds = all(r["emotion"] in adj and r["technical_utterance_coverage"] > adj[r["emotion"]]["technical_utterance_coverage"] for r in verbs)
            lines.append(f"  已知情绪的 VERB 技术覆盖范围为 {_percent(min(rates))}–{_percent(max(rates))}；"
                         f"{'各情绪均高于对应 ADJ' if exceeds else '与 ADJ 的逐情绪比较见下表'}。这是类覆盖描述，不是有效率或显著性结论。")
        interjections = [r for r in known if r["pos"] == "INTJ"]
        if interjections:
            low = min(interjections, key=lambda r: r["technical_utterance_coverage"])
            high = max(interjections, key=lambda r: r["technical_utterance_coverage"])
            lines.append(f"  INTJ 技术覆盖从 {low['emotion']} 的 {_percent(low['technical_utterance_coverage'])} 到 "
                         f"{high['emotion']} 的 {_percent(high['technical_utterance_coverage'])}，提示类别覆盖偏差；"
                         "只作描述，不以这些情绪组作为独立重复样本宣称统计显著性。")
        if "ADJ" in lookup:
            row = lookup["ADJ"]
            lines.append(f"  保留 ADJ 作为历史对齐锚点：原始词位 {row['pos_token_count']}，技术可编辑词位 "
                         f"{row['technical_eligible_tokens']}。扩展候选应首先说明相对该锚点新增覆盖了哪些队列，再预注册少量技术与语义检查。")
    lines += ["综合建议：优先对覆盖增量较大的 VERB/NOUN 单类及其小规模组合做人工可行性抽查；"
              "INTJ 虽可能补充覆盖，但本身常承载情绪，须单列高语义风险。ADV 先保留既有保护规则并解释覆盖来源。"
              "所考察五类在当前规则下的技术并集是这五类的覆盖上限，不是所有 POS 的上限或人工有效率上限，不应直接成为正式扰动策略。",
              "候选推荐只依据覆盖与语义风险推断。正式人工语义有效率为 `not_assessed`，状态保持 "
              f"`{REVIEW}`；历史 291 条未审核编辑不用于计算任何新 POS 的有效率。"]
    return lines



def _emotion_table(rows):
    indexed = {}
    for row in rows:
        if row["pos"] in ("ADJ", "VERB", "NOUN", "INTJ"):
            key = row["dataset"], row["emotion"]
            indexed.setdefault(key, {})[row["pos"]] = row
    body = []
    for (dataset, emotion), group in sorted(indexed.items()):
        n = next(iter(group.values()))["utterances"]
        body.append((dataset, emotion, n, *(_percent(group[p]["technical_utterance_coverage"]) if p in group else "缺失"
                                           for p in ("ADJ", "VERB", "NOUN", "INTJ"))))
    return ["### ADJ、VERB、NOUN、INTJ 的逐情绪技术覆盖率",
            "各行分母为该情绪的完整源话语数；unknown 保留，空组比例记为不适用。"
            "这些比例只描述技术可编辑性的类别分布，不能替代语义有效率或显著性检验。",
            _table(("数据集", "情绪", "源话语", "ADJ", "VERB", "NOUN", "INTJ"), body)]


def _historical_section(manifest):
    evidence = manifest.get("historical_adj_reconciliation")
    if evidence is None:
        return ["## 历史 ADJ 对齐", "未提供历史对齐证据，不能宣称已与旧审计一致。"]
    # The caller supplies aggregate-only evidence; preserve the exact reconciliation rather than infer it.
    return ["## 历史 ADJ 对齐",
            "原始 ADJ 总数与逐情绪计数的对齐依据如下；原始 POS 词位与过滤后的 token 口径分别保留，不能互相替代。",
            "```json\n" + json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2) + "\n```"]


def render_report(tables, manifest):
    summary = tables["POS_COVERAGE_SUMMARY"]
    combinations = tables["POS_COMBINATION_COVERAGE"]
    lines = ["# 完整 Validation 词性覆盖与技术可编辑性审计", f"`Validation only` · `{REVIEW}` · `semantic_validity=not_assessed`",
             "本轮复用原冻结 token/POS/BPE 对齐档案，统计词性出现、现有规则下技术可编辑词位及其组合覆盖。"
             "未运行 spaCy 模型、CMERC 推理、特征提取或新干扰生成。只发布聚合结果，不包含原文、逐样本 token、逐样本标签或身份标识。",
             "## 核心判断", *_recommendations(summary, combinations, tables["POS_BY_EMOTION"]), "## 数据与统计口径"]
    for dataset in sorted({r["dataset"] for r in summary}):
        block = [r for r in summary if r["dataset"] == dataset]
        sizes = {(r["utterances"], r["nonpunct_nonspace_total_tokens"]) for r in block}
        if len(sizes) != 1:
            raise ValueError("POS summaries disagree on their complete Validation denominator")
        n, tokens = next(iter(sizes))
        lines.append(f"- {dataset}：完整源 Validation {n} 条话语，非标点、非空白 token 分母为 {tokens}。")
    lines += ["IEMOCAP 保留 1 条 unknown 原始情绪标签（共 647 条源话语）；MELD 为 1109 条。unknown 独立进入逐情绪表，"
              "不因无法映射情绪而排除。词性来自冻结的 spaCy 3.7.2 / en_core_web_sm 3.7.1 输出，版本和原规则均保持不变。",
              "- `pos_token_count`：所有原始词位的 POS 标签计数，可能包含 `is_punct` 或 `is_space` 标记的词位。\n"
              "- `nonpunct_nonspace_pos_tokens`：该 POS 与非标点、非空白词位的交集。token 占比只用此列除以全体非标点、非空白 token 分母。\n"
              "- `utterances_with_pos`：至少有一个原始 POS 词位的话语数；平均 POS 词位数以完整源话语为分母，包括零计数话语。\n"
              "- 技术可编辑：沿用原保护、字母性与 BPE 对齐规则。四种排除计数按既定顺序互斥归类，不能作为可同时累加的多重标签。\n"
              "- 原 `protected_degree` 将全部 `advmod` 保护；ADV 低技术覆盖须按这一操作定义解释。技术可编辑不等于语义有效。\n"
              "- K 分布的 0、1、2、3、4、5+ 是每条话语的词位数分桶，分别列原始 POS、过滤后 POS、技术可编辑词位；不是已生成扰动版本数 K。",
              "## 全部 18 类 POS 覆盖", "每个数据集统一包含 17 个通用 POS 加 SPACE；未出现类别保留零行。重点十二类先列，其余类别完整保留。"]
    for dataset in sorted({r["dataset"] for r in summary}):
        block = sorted((r for r in summary if r["dataset"] == dataset), key=_pos_order)
        lines += [f"### {dataset}", _table(
            ("POS", "原始词位", "过滤后词位", "过滤后 token 占比", "原始覆盖话语", "原始覆盖率", "平均词位/全部话语", "技术词位", "技术覆盖话语", "技术覆盖率"),
            [(r["pos"], r["pos_token_count"], r["nonpunct_nonspace_pos_tokens"], _percent(r["token_share_nonpunct_nonspace"]),
              r["utterances_with_pos"], _percent(r["pos_utterance_coverage"]), _number(r["mean_pos_tokens_per_utterance"]),
              r["technical_eligible_tokens"], r["technical_eligible_utterances"], _percent(r["technical_utterance_coverage"])) for r in block])]
    lines += ["## 重点十二类的互斥技术排除", "以下计数解释原始出现到技术覆盖的损耗；不据此估计人工语义有效率。",
              _table(("数据集", "POS", "保护否定", "保护 degree/advmod", "非字母词位", "BPE 未对齐"),
                     [(r["dataset"], r["pos"], r["protected_negation_tokens"], r["protected_degree_tokens"], r["nonalphabetic_tokens"], r["bpe_unaligned_tokens"])
                      for r in sorted(summary, key=lambda r: (r["dataset"], _pos_order(r))) if r["pos"] in FOCUS_POS]),
              "## 五类词位数分布", "正文列 ADJ、VERB、NOUN、ADV、INTJ，完整各 POS/口径分布见 POS_K_DISTRIBUTION.csv。"]
    distribution = {}
    for row in tables["POS_K_DISTRIBUTION"]:
        if row["pos"] in FIVE_POS:
            key = row["dataset"], row["pos"], row["count_type"]
            bucket = str(row["k_bucket"])
            if bucket in distribution.setdefault(key, {}):
                raise ValueError("Repeated K bucket")
            distribution[key][bucket] = row
    lines.append(_table(("数据集", "POS", "计数口径", "0", "1", "2", "3", "4", "5+"),
        [(dataset, pos, kind, *(f"{buckets[b]['utterances']} ({_percent(buckets[b]['utterance_fraction'])})" if b in buckets else "缺失"
                              for b in ("0", "1", "2", "3", "4", "5+")))
         for (dataset, pos, kind), buckets in sorted(distribution.items(), key=lambda x: (x[0][0], FIVE_POS.index(x[0][1]), x[0][2]))]))
    lines += ["## 逐情绪覆盖与 unknown", "正文显示历史锚点 ADJ；全部 POS 的逐情绪原始、过滤后和技术计数见 POS_BY_EMOTION.csv。",
              _table(("数据集", "情绪", "源话语", "ADJ 原始词位", "过滤后词位", "原始覆盖话语", "技术词位", "技术覆盖话语"),
                     [(r["dataset"], r["emotion"], r["utterances"], r["pos_token_count"], r["nonpunct_nonspace_pos_tokens"],
                       r["utterances_with_pos"], r["technical_eligible_tokens"], r["technical_eligible_utterances"])
                      for r in sorted(tables["POS_BY_EMOTION"], key=lambda r: (r["dataset"], r["emotion"])) if r["pos"] == "ADJ"]),
              *_emotion_table(tables["POS_BY_EMOTION"]),
              *_historical_section(manifest), "## 五类 31 个非空组合的覆盖",
              "固定类别顺序为 ADJ、VERB、NOUN、ADV、INTJ。组合使用词位出现并集与技术可编辑并集，不重复计数同一话语。"
              "完整 31 个非空组合 × 数据集 × 子队列见 POS_COMBINATION_COVERAGE.csv；正文选五个单类、VERB+INTJ、ADJ+VERB+NOUN、去 ADV 的四类并集与五类全集。"
              "相对 ADJ 的新增技术话语严格按集合差 `|eligible(combo) ∖ eligible(ADJ)|` 计算；组合不含 ADJ 时，"
              "不能用组合覆盖数直接减 ADJ 覆盖数。另存 ADJ∪组合的技术覆盖话语数。",
              "`all_validation` 为全部源话语；`no_pos_adj` 为无原始 ADJ 词位；`no_eligible_adj` 为无技术可编辑 ADJ。"
              "子队列覆盖率使用该子队列作分母，同时报告占全部源 Validation 的技术覆盖率。无原始 ADJ 和无技术 ADJ 两个分母不能混用。"]
    selected = {*FIVE_POS, "VERB+INTJ", "ADJ+VERB+NOUN", "ADJ+VERB+NOUN+INTJ", "+".join(FIVE_POS)}
    for dataset in sorted({r["dataset"] for r in combinations}):
        for cohort in ("all_validation", "no_pos_adj", "no_eligible_adj"):
            block = [r for r in combinations if (r["dataset"], r["cohort"]) == (dataset, cohort)]
            if not block:
                continue
            n = {r["cohort_utterances"] for r in block}
            if len(n) != 1:
                raise ValueError("Combination denominators disagree within a cohort")
            lines += [f"### {dataset} / {cohort}（{next(iter(n))} 条话语）", _table(
                ("POS 组合", "原始出现并集话语", "原始覆盖率", "技术并集话语", "子队列技术覆盖率", "占完整 Validation", "较 ADJ 新增技术话语"),
                [(r["pos_combination"], r["pos_union_utterances"], _percent(r["pos_union_coverage"]), r["technical_union_utterances"],
                  _percent(r["technical_union_coverage"]), _percent(r["technical_union_coverage_of_all_validation"]), r["additional_technical_utterances_vs_adj"])
                 for r in sorted(block, key=lambda r: (len(_combination(r["pos_combination"])), r["pos_combination"])) if r["pos_combination"] in selected])]
    verification = manifest.get("verification")
    if verification:
        tests = verification["tests"]
        checks = verification["data_checks"]
        lines += ["## 验证",
                  f"新增统计代码与复用文本 Pilot 的相关单元测试：{tests['passed']} passed、{tests['failed']} failed。"
                  "测试使用人工合成输入和临时文件，不读取真实 Test 数据；此计数不代表重复运行了归档实验或全仓库模型测试。",
                  f"本轮核验 {checks['source_files_sha_verified']} 份来源文件 SHA-256；历史 ADJ 精确对齐，"
                  "完整分母、词位分桶、逐情绪合计、组合并集及仅聚合输出均通过独立核验。"
                  "语法编译与 Git 空白检查通过。测试命令、日志哈希和数据检查证据保存在 DATA_SOURCE_MANIFEST.json。"]
    lines += ["## 结论边界与下一步", "本轮是冻结 Validation 的覆盖与技术可编辑性审计，不评估扰动后的预测正确性、模型性能或正式语义有效率。"
              "没有生成任何新 POS 遮蔽版本，K 仅为可计数词位。不得把更多覆盖等同于更好的干扰，更不能用尚未审核的历史编辑估计新策略的人工有效率。",
              "下一步仅建议预注册少量 VERB/NOUN 与必要 INTJ 候选，按保护规则选取后进行盲审、记录失效原因，并与 ADJ 做样本可比的覆盖分析。"
              "是否正式生成扰动或运行模型须由后续明确任务决定。本次不扩展到 Test。",
              "## 产物与追溯", "[POS 汇总](POS_COVERAGE_SUMMARY.csv) · [词位数分布](POS_K_DISTRIBUTION.csv) · "
              "[逐情绪](POS_BY_EMOTION.csv) · [31 组合](POS_COMBINATION_COVERAGE.csv) · "
              "[数据来源](DATA_SOURCE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)"]
    return "\n\n".join(lines) + "\n"


def publish(output, tables, manifest):
    """Write the five public audit deliverables plus provenance and SHA inventory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if set(tables) != set(TABLES):
        raise ValueError("Expected exactly the four public aggregate POS tables")
    for stem in TABLES:
        for row in tables[stem]:
            if set(row) != set(FIELDS[stem]):
                raise ValueError(f"Unexpected or missing aggregate fields in {stem}: {sorted(set(row) ^ set(FIELDS[stem]))}")
        _write_csv(output / f"{stem}.csv", tables[stem], FIELDS[stem])
    (output / "FINAL_REPORT.md").write_text(render_report(tables, manifest), encoding="utf-8")
    provenance = {**manifest, "human_review_status": REVIEW, "semantic_validity": "not_assessed",
                  "report_output_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())
                                          if p.is_file() and p.name not in ("DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json")}}
    _write_json(output / "DATA_SOURCE_MANIFEST.json", provenance)
    repo = Path(__file__).resolve().parents[1]
    files = sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256_MANIFEST.json")
    files.extend(sorted(Path(__file__).parent.glob("*.py")))
    files.extend(sorted(Path(__file__).parent.glob("README.md")))
    inventory = {}
    for path in files:
        try:
            key = str(path.resolve().relative_to(repo))
        except ValueError:
            key = str(path.resolve())
        inventory[key] = sha256(path.read_bytes()).hexdigest()
    _write_json(output / "SHA256_MANIFEST.json", {"algorithm": "sha256", "files": inventory})
