"""Verify paired IEMOCAP selections and publish classification-only reports."""
import argparse
import csv
import hashlib
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_RUNTIME = ROOT / 'features_reconstructed_v2/official_iemocap_20261203'
ARMS = ('official_cache', 'official_lyx', 'mask_cache', 'mask_lyx')
MODELS = ('m3net', 'cmerc')
SEEDS = tuple(range(20261203, 20261208))
ROLES = ('train', 'validation', 'test')
SCORING = ('raw_known', 'official_cache')
CLASSES = ('happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated')
KEYS = ('accuracy', 'weighted_f1', 'macro_f1')
PAPER = {'m3net': 69.61, 'cmerc': 71.98}
PAPER_F1 = {'m3net': (57.05, 76.70, 70.55, 66.08, 77.37, 64.37),
            'cmerc': (60.73, 81.89, 71.65, 69.51, 77.45, 67.02)}
PRIOR_DF = {'m3net': (60.757, 2.267), 'cmerc': (60.370, 1.579)}
PROP = {'m3net': 'M³Net Baseline', 'cmerc': 'CMERC'}
PAPER_URL = 'https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5'
VALID_CSV = 'OFFICIAL_VS_MASK_AWARE_VALIDATION.csv'
UNKNOWN_CSV = 'UNKNOWN_LABEL_SENSITIVITY.csv'
FULL_CSV = 'OFFICIAL_IEMOCAP_CLASSIFICATION.csv'
MANIFEST = 'OFFICIAL_RUN_SHA256.json'
MD_NAMES = {'m3net': 'OFFICIAL_M3NET_TRAINING_REPORT.md', 'cmerc': 'OFFICIAL_CMERC_TRAINING_REPORT.md'}
COMPARISON = 'FINAL_TABLE4_REPRODUCTION_COMPARISON.md'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path, expected=None):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    value = h.hexdigest()
    require(expected is None or expected == value, f'Hash mismatch for {path}')
    return value


def roster():
    return tuple(product(ARMS, MODELS, SEEDS))


def job_name(key):
    return '_'.join(map(str, key))


def selection(root, key, aligned):
    from . import train

    arm, model, seed = key
    checkpoint, selected = train.selection(root, arm, model, seed, aligned)
    directory = checkpoint.parent
    selection_path = directory / 'selection.json'
    effective_path = directory / 'effective.json'
    history_path = directory / 'epochs.jsonl'
    effective = read_json(effective_path)
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    require([row['epoch'] for row in history] == list(range(1, 81)), f'Wrong epoch roster {key}')
    best = max(history, key=lambda row: row['validation']['weighted_f1'])
    require(best['epoch'] == selected['selected_epoch'] and
            best['validation']['weighted_f1'] == selected['selected_validation_weighted_f1'],
            f'Wrong best epoch {key}')
    for row in history:
        ratio = 1.0 if model == 'm3net' else min(1.0, round(row['epoch'] * .15, 2))
        require(row['validation']['known'] == 646 and row['course_ratio'] == ratio and
                row['train_dialogues'] == int(108 * ratio) and
                (ratio != 1.0 or (row['train_utterances'] == 5163 and row['train_batches'] == 7
                                  and row['train_supervised'] == (5163 if arm.endswith('_cache') else 5112))),
                f'Wrong snapshot cohort {key}: {row["epoch"]}')
    proof = {'best': digest(checkpoint, selected['checkpoint_sha256']),
             'last': digest(directory / 'checkpoint_last.pt', selected['last_checkpoint_sha256']),
             'selection': digest(selection_path), 'history': digest(history_path, selected['epochs_sha256']),
             'effective': digest(effective_path, selected['effective_config_sha256'])}
    return selected, proof, effective


def teacher_proof(root, arm, seed, selected, teacher, train_ids):
    path = root / arm / 'difficulty' / f'{seed}.json'
    value = read_json(path)
    require((value['arm'], value['seed'], value['role'], value['test_labels_read']) == (arm, seed, 'train', False)
            and value['m3net_checkpoint_sha256'] == teacher['best']
            and value['m3net_selection_sha256'] == teacher['selection'],
            f'Difficulty teacher drifted: {path}')
    rows = value['dialogues']
    require([row['id'] for row in rows] == train_ids and sum(row['utterances'] for row in rows) == 5163
            and all(isfinite(row['difficulty']) for row in rows), f'Difficulty member drift: {path}')
    proof = selected['difficulty']
    require(proof['teacher_sha256'] == teacher['best'], f'Wrong used difficulty teacher: {path}')
    return digest(path, proof['sha256'])


def validate_scores(values, count):
    require(values['num_samples'] == count, 'Incorrect classification denominator')
    confusion = values['confusion_matrix']
    require(len(confusion) == len(CLASSES) and all(len(row) == len(CLASSES) for row in confusion),
            'Incorrect confusion dimensions')
    require(all(type(n) is int and n >= 0 for row in confusion for n in row), 'Invalid confusion counts')
    require(len(values['per_class']) == len(CLASSES), 'Incorrect class roster')
    correct = n_support = 0
    weighted = 0.0
    f1 = []
    for i, entry in enumerate(values['per_class']):
        tp = confusion[i][i]
        support = sum(confusion[i])
        detected = sum(row[i] for row in confusion)
        require(entry['class_id'] == i and entry['class_name'] == CLASSES[i] and entry['support'] == support,
                'Class label or support drifted')
        precision = 100 * tp / detected if detected else 0.0
        recall = 100 * tp / support if support else 0.0
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        require(all(isclose(entry[k], v, abs_tol=1e-8) for k, v in
                    [('precision', precision), ('recall', recall), ('f1', score)]), 'Class metric drifted')
        correct += tp
        n_support += support
        weighted += score * support
        f1.append(score)
    require(n_support == count and all(isclose(values[k], v, abs_tol=1e-8) for k, v in
            [('accuracy', 100 * correct / count), ('weighted_f1', weighted / count), ('macro_f1', mean(f1))]),
            'Aggregate classification drifted')


def metrics_receipt(path, key, selected, hashes, role, count, alignment_sha, test_lock, seal=None):
    result = read_json(path)
    require((result['arm'], result['model'], result['seed'], result['role']) == (*key, role)
            and result['checkpoint_sha256'] == hashes['best'] and result['selection_sha256'] == hashes['selection']
            and result['alignment_sha256'] == alignment_sha and result['rows'] == count
            and result['selected_epoch'] == selected['selected_epoch'] and result['final_lock_sha256'] == test_lock,
            f'Invalid metric identity: {path}')
    expected_raw = {'train': 5112, 'validation': 646, 'test': 1622}[role]
    validate_scores(result['raw_known'], expected_raw)
    validate_scores(result['official_cache'], count)
    if role == 'validation':
        require(isclose(result['raw_known']['weighted_f1'] / 100, selected['selected_validation_weighted_f1'],
                        rel_tol=1e-6, abs_tol=1e-7), f'Selected and replayed Validation scores differ: {path}')
    require(result['label_seal_sha256'] == (seal if role == 'test' else None),
            f'Sealed supervision is not isolated to Test: {path}')
    prediction = path.with_name(f'{role}_predictions.csv')
    keys, known_keys = [], []
    counts, known_counts = [0] * len(CLASSES), [0] * len(CLASSES)
    with prediction.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ['dialogue_id', 'utterance_id', 'utterance_index', 'raw_known', 'predicted_class'],
                f'Prediction schema changed: {prediction}')
        for row in reader:
            key = (row['dialogue_id'], row['utterance_id'], int(row['utterance_index']))
            flag = row['raw_known']
            require(flag in ('0', '1') and row['predicted_class'] in CLASSES, f'Prediction row invalid: {prediction}')
            index = CLASSES.index(row['predicted_class'])
            keys.append(key)
            counts[index] += 1
            if flag == '1':
                known_keys.append(key)
                known_counts[index] += 1
    def hash_keys(items):
        return hashlib.sha256(json.dumps(items, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    require(len(keys) == len(set(keys)) == count and len(known_keys) == expected_raw and
            hash_keys(keys) == result['canonical_utterance_keys_sha256'] == result['official_cache_keys_sha256'] and
            hash_keys(known_keys) == result['raw_known_keys_sha256'], f'Unpaired prediction rows: {prediction}')
    for scoring, expected in [('official_cache', counts), ('raw_known', known_counts)]:
        require([sum(column) for column in zip(*result[scoring]['confusion_matrix'])] == expected,
                f'Prediction counts drifted: {prediction}')
    return result, {'metrics': digest(path), 'predictions': digest(prediction, result['prediction_sha256'])}


def cohort_identity(result):
    return tuple(result[key] for key in ('canonical_utterance_keys_sha256', 'raw_known_keys_sha256',
                                        'official_cache_keys_sha256'))


def load(root, aligned, pretest_only):
    alignment_path = aligned / 'ALIGNMENT_RECEIPT.json'
    alignment = read_json(alignment_path)
    alignment_sha = digest(alignment_path, (aligned / 'ALIGNMENT_RECEIPT.sha256').read_text().split()[0])
    counts = {role: alignment['roles'][role]['utterances'] for role in ROLES}
    require(counts == {'train': 5163, 'validation': 647, 'test': 1623}, 'Canonical counts changed')
    lock_sha, lock, seal = None, None, None
    if not pretest_only:
        lock_path = root / 'FINAL_TEST_ONLY.json'
        lock_sha = digest(lock_path, (root / 'FINAL_TEST_ONLY.sha256').read_text().strip())
        lock = read_json(lock_path)
        require(lock['alignment_sha256'] == alignment_sha and lock['canonical_sha256'] == alignment['canonical_sha256']
                and lock['phase'] == 'FINAL_TEST_ONLY' and lock['test_labels_opened_at_lock'] is False
                and set(lock['checkpoints']) == {'/'.join(map(str, key)) for key in roster()} and
                lock['validation_rows'] == 647, 'Global selection lock changed')
        seal = (root / 'FINAL_TEST_LABELS.sha256').read_text().strip()
    results, selected, proofs, cohorts = {}, {}, {}, {}
    for key in roster():
        arm, model, seed = key
        record, proof, _ = selection(root, key, aligned)
        if model == 'cmerc':
            proof['teacher'] = teacher_proof(root, arm, seed, record, proofs[(arm, 'm3net', seed)],
                                              alignment['roles']['train']['dialogue_ids'])
        path = root / 'pretest' / job_name(key) / 'validation_metrics.json'
        pretest, checked = metrics_receipt(path, key, record, proof, 'validation', counts['validation'], alignment_sha, None)
        proof['pretest'] = checked
        selected[key], proofs[key] = record, proof
        identity = cohort_identity(pretest)
        require(cohorts.setdefault('validation', identity) == identity, 'Validation cohort differs between runs')
        if pretest_only:
            results[(*key, 'validation')] = pretest
            continue
        locked = lock['checkpoints']['/'.join(map(str, key))]
        require(locked['checkpoint_sha256'] == proof['best'] and locked['selection_sha256'] == proof['selection']
                and locked['selected_epoch'] == record['selected_epoch']
                and locked['pretest_metrics_sha256'] == checked['metrics']
                and locked['pretest_predictions_sha256'] == checked['predictions']
                and lock['raw_known_keys_sha256'] == pretest['raw_known_keys_sha256']
                and lock['official_cache_keys_sha256'] == pretest['official_cache_keys_sha256'], 'Pre-Test evidence drifted')
        proof['evaluation'] = {}
        for role in ROLES:
            path = root / 'evaluation' / job_name(key) / f'{role}_metrics.json'
            result, checked = metrics_receipt(path, key, record, proof, role, counts[role], alignment_sha, lock_sha, seal)
            identity = cohort_identity(result)
            require(cohorts.setdefault(role, identity) == identity, f'{role} cohort differs between runs')
            if role == 'validation':
                require(all(pretest[k] == result[k] for k in SCORING) and
                        proof['pretest']['predictions'] == checked['predictions'], 'Validation changed after Test lock')
            results[(*key, role)] = result
            proof['evaluation'][role] = checked
    return results, selected, proofs, alignment, alignment_sha, lock_sha


def aggregate(values):
    return {'mean': mean(values), 'sample_sd': stdev(values)}


def format_sd(values):
    summary = aggregate(values)
    return f'{summary["mean"]:.3f} ± {summary["sample_sd"]:.3f}'


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def row_metrics(metric):
    return {**{k: metric[k] for k in KEYS},
            **{f'{entry["class_name"]}_{field}': entry[field] for entry in metric['per_class']
               for field in ('precision', 'recall', 'f1', 'support')}}


def full_rows(results, roles):
    rows = []
    for arm, model, role, scoring in product(ARMS, MODELS, roles, SCORING):
        group = []
        for seed in SEEDS:
            result = results[(arm, model, seed, role)]
            classification = result[scoring]
            identity = {'arm': arm, 'model': model, 'role': role, 'scoring_labels': scoring,
                        'rows_scored': classification['num_samples']}
            metrics = row_metrics(classification)
            group.append(metrics)
            rows.append({**identity, 'summary': 'seed', 'seed': seed, 'epoch': result['selected_epoch'], **metrics})
        for statistic in ('mean', 'sample_sd'):
            fields = {key: aggregate([row[key] for row in group])[statistic] for key in group[0]}
            rows.append({**identity, 'summary': statistic, **fields})
    return rows


def contrasts(results, factor, roles):
    designs = {'labels': [('official', 'official_cache', 'official_lyx'), ('mask', 'mask_cache', 'mask_lyx')],
               'forward': [('cache', 'official_cache', 'mask_cache'), ('lyx', 'official_lyx', 'mask_lyx')]}
    rows = []
    for (control, first, second), model, role, scoring in product(designs[factor], MODELS, roles, SCORING):
        group = []
        for seed in SEEDS:
            a = results[(first, model, seed, role)][scoring]
            b = results[(second, model, seed, role)][scoring]
            identity = {'factor': factor, 'fixed_factor': control, 'model': model, 'role': role,
                        'scoring_labels': scoring, 'first_arm': first, 'second_arm': second,
                        'rows_scored': a['num_samples']}
            metrics = {**{f'first_{k}': a[k] for k in KEYS}, **{f'second_{k}': b[k] for k in KEYS},
                       **{f'delta_{k}_pp': a[k] - b[k] for k in KEYS}}
            group.append(metrics)
            rows.append({**identity, 'summary': 'seed', 'seed': seed, **metrics})
        for statistic in ('mean', 'sample_sd'):
            rows.append({**identity, 'summary': statistic,
                         **{k: aggregate([row[k] for row in group])[statistic] for k in group[0]}})
    return rows


def scoring_label_deltas(results, roles):
    rows = []
    for arm, model, role in product(ARMS, MODELS, roles):
        group = []
        for seed in SEEDS:
            result = results[(arm, model, seed, role)]
            first, second = (result[policy] for policy in ('official_cache', 'raw_known'))
            identity = {'factor': 'evaluation_labels', 'fixed_factor': arm, 'model': model, 'role': role,
                        'scoring_labels': 'official_cache_minus_raw_known', 'first_arm': arm, 'second_arm': arm,
                        'rows_scored_first': first['num_samples'], 'rows_scored_second': second['num_samples']}
            metrics = {**{f'first_{k}': first[k] for k in KEYS}, **{f'second_{k}': second[k] for k in KEYS},
                       **{f'delta_{k}_pp': first[k] - second[k] for k in KEYS}}
            group.append(metrics)
            rows.append({**identity, 'summary': 'seed', 'seed': seed, **metrics})
        for statistic in ('mean', 'sample_sd'):
            rows.append({**identity, 'summary': statistic,
                         **{k: aggregate([row[k] for row in group])[statistic] for k in group[0]}})
    return rows


def number_list(results, arm, model, role, scoring='raw_known', metric='weighted_f1'):
    return [results[(arm, model, seed, role)][scoring][metric] for seed in SEEDS]


def model_report(model, results, selected, proofs, root):
    label = PROP[model]
    lines = [f'# IEMOCAP 官方特征 {label} 训练报告', '',
             '正式训练覆盖四组，每组五个固定 Seed，每次 80 Epoch。所有组使用官方三模态缓存和同一 Canonical 数据，'
             '按发布 Train 遍历和话语顺序组织批次。最佳权重由共同 646 条 Validation 的 Weighted-F1 决定，同分取最早。'
             '四组 Seed 20261203 先完成从 M³Net、难度到 CMERC 的端到端验收，通过后运行其余四个 Seed。', '',
             '固定参数为两层双向 GRU、四路 BN、低频三层／高频四层、dropout 0.5、最多每批 16 个对话、'
             'Adam 学习率 1e-4、weight decay 3e-5、IEMOCAP 六类加权 NLL。 [正式配置](train.py)', '']
    if model == 'cmerc':
        lines.extend(['每个 CMERC 从头初始化。课程难度来自同组、同 Seed 新训练的 M³Net Validation 最佳权重，逐一绑定 108 个 Train 对话。'
                      '每轮取最低难度前缀，再恢复原遍历次序。比例从 0.15 逐轮增加，到第七轮覆盖完整 Train。'
                      'HSCL、置信约束是 CMERC 原始训练损失。 [训练入口](train.py) · [前向复现](OFFICIAL_M3NET_FORWARD_RECONSTRUCTION.md)', ''])
    lines.extend(['| 组别 | Seed | 最佳轮 | Validation W-F1（共同） | Test W-F1（共同） | Test W-F1（缓存） | best SHA-256 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | --- |'])
    for arm, seed in product(ARMS, SEEDS):
        key = arm, model, seed
        receipt = selected[key]
        score = results[(*key, 'test')]
        lines.append(f'| {arm} | {seed} | {receipt["selected_epoch"]} | {100 * receipt["selected_validation_weighted_f1"]:.3f} | '
                     f'{score["raw_known"]["weighted_f1"]:.3f} | {score["official_cache"]["weighted_f1"]:.3f} | `{proofs[key]["best"]}` |')
    if model == 'cmerc':
        first = {}
        for arm, seed in product(ARMS, SEEDS):
            rows = read_json(root / arm / 'difficulty' / f'{seed}.json')['dialogues']
            first[arm, seed] = {row['id'] for row in sorted(rows, key=lambda row: row['difficulty'])[:16]}
        lines.extend(['', '## 已用课程首轮交集', '', '按发布顺序稳定处理同难度的并列项，统计每个 Seed 的首轮 16 个对话交集。', '',
                      '| 配对 | 20261203 | 20261204 | 20261205 | 20261206 | 20261207 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for a, b in [('official_cache', 'mask_cache'), ('official_lyx', 'mask_lyx'),
                     ('official_cache', 'official_lyx'), ('mask_cache', 'mask_lyx')]:
            overlap = [str(len(first[a, seed] & first[b, seed])) for seed in SEEDS]
            lines.append(f'| {a} ／ {b} | {" | ".join(overlap)} |')
        lines.extend(['', '这些计数使用已保存的 M³Net 难度表，描述条件变化如何传递到 CMERC 早期课程。'])
    lines.extend(['', '模型、末轮权重、有效配置、逐轮损失和选择收据按组与 Seed 保存。报告只发布分类指标及校验摘要。 '
                  f'[全量指标]({FULL_CSV}) · [产物 SHA-256]({MANIFEST})', ''])
    return '\n'.join(lines)


def comparison(results, lock_sha, padding):
    lines = ['# IEMOCAP 官方特征与 CMERC Table 4 复现对照', '',
             '本轮恢复了发布文本四层 1024 维、音频 IS10 1582 维与视觉 DenseFace 342 维，三模态按发布话语 ID 与顺序核验。'
             '四个条件仅改变前向处理和 Train 中的未知标签口径。每组五个固定 Seed，两种方法共 40 个正式检查点。 '
             '[官方特征审计](OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md) · [前向复现](OFFICIAL_M3NET_FORWARD_RECONSTRUCTION.md)', '',
             '| 方法 | 组别 | Validation W-F1（共同 646 条） | Test W-F1（共同 1622 条） | Test W-F1（发布缓存 1623 条） | 距 Table 4（缓存口径） |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for model, arm in product(MODELS, ARMS):
        val = number_list(results, arm, model, 'validation')
        raw = number_list(results, arm, model, 'test')
        cache = number_list(results, arm, model, 'test', 'official_cache')
        lines.append(f'| {PROP[model]} | {arm} | {format_sd(val)} | {format_sd(raw)} | {format_sd(cache)} | '
                     f'{PAPER[model] - mean(cache):+.3f} pp |')
    lines.extend(['', '表中为 Seed 均值 ± 样本标准差。差距取论文 W-F1 减当前结果。'
                  f'论文为 M³Net {PAPER["m3net"]:.2f}%、CMERC {PAPER["cmerc"]:.2f}%。 '
                  f'[原文 Table 4]({PAPER_URL}) · [全角色和分类别指标]({FULL_CSV})', '',
                  '## Validation 受控归因', '',
                  '| 对照 | 固定因素 | M³Net W-F1 差（pp） | CMERC W-F1 差（pp） | 首项较高的 Seed 数（M³Net／CMERC） |',
                  '| --- | --- | ---: | ---: | ---: |'])
    for factor, control, first, second in [('官方前向 − Mask-aware', '缓存监督', 'official_cache', 'mask_cache'),
                                            ('官方前向 − Mask-aware', '屏蔽未知', 'official_lyx', 'mask_lyx'),
                                            ('缓存监督 − 屏蔽未知', '官方前向', 'official_cache', 'official_lyx'),
                                            ('缓存监督 − 屏蔽未知', 'Mask-aware', 'mask_cache', 'mask_lyx')]:
        differences = [[a - b for a, b in zip(number_list(results, first, m, 'validation'),
                                              number_list(results, second, m, 'validation'))] for m in MODELS]
        lines.append(f'| {factor} | {control} | {format_sd(differences[0])} | {format_sd(differences[1])} | '
                     f'{sum(x > 0 for x in differences[0])}/5 ／ {sum(x > 0 for x in differences[1])}/5 |')
    lines.extend(['', '配对差使用同一 Seed、同一问题定义及同一已知 Validation 集。官方前向与 Mask-aware 同时改变文本 Padding 和缺失视觉语义。'
                  '该行估计两种行为的整体净变化。缓存监督把 Train 中的 51 条 `xxx` 视为发布缓存中的 `hap`。原始标签组只屏蔽监督，保留上下文。'
                  'Validation 的 1 条 `xxx` 在所有组均排除选模分母，缓存评分单列。 '
                  f'[前向对照]({VALID_CSV}) · [未知标签敏感性]({UNKNOWN_CSV})', ''])
    if padding:
        lines.extend(['同一冻结权重上的额外右填充对照验证了输入 Padding 对预测的即时影响。'
                      '完整训练中 BN 统计、双向 GRU、缺失视觉和课程会相互作用，不能用单次前向差值分摊跨论文性能差。 '
                      '[Padding 诊断](PADDING_BATCH_ORDER_REPRODUCTION.md)', ''])
    lines.extend(['## 与历史结果和论文的对应关系', '',
                  '| 方法 | 上轮 DenseFace Test W-F1 | 本轮官方前向／历史缓存 Test W-F1 | 本轮与上轮均值差（pp） |',
                  '| --- | ---: | ---: | ---: |'])
    for model in MODELS:
        history_avg, history_sd = PRIOR_DF[model]
        scores = number_list(results, 'official_cache', model, 'test')
        lines.append(f'| {PROP[model]} | {history_avg:.3f} ± {history_sd:.3f} | {format_sd(scores)} | '
                     f'{mean(scores) - history_avg:+.3f} |')
    lines.extend(['', '### 发布缓存口径的逐类 Test F1', '',
                  '| 类别 | M³Net 本轮 | M³Net Table 4 | CMERC 本轮 | CMERC Table 4 |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for index, name in enumerate(CLASSES):
        group = [[results[('official_cache', model, seed, 'test')]['official_cache']['per_class'][index]['f1']
                  for seed in SEEDS] for model in MODELS]
        lines.append(f'| {name} | {format_sd(group[0])} | {PAPER_F1["m3net"][index]:.2f} | '
                     f'{format_sd(group[1])} | {PAPER_F1["cmerc"][index]:.2f} |')
    lines.extend(['', f'[Table 4 原表]({PAPER_URL})', ''])
    for model in MODELS:
        current = mean(number_list(results, 'official_cache', model, 'test', 'official_cache'))
        gap = PAPER[model] - current
        relation = f'低 {gap:.3f} 个百分点' if gap > 0.0 else f'高 {-gap:.3f} 个百分点'
        lines.append(f'- 按发布缓存标签评分，本轮官方前向的 {PROP[model]} 为 {current:.3f}%，较 Table 4 {relation}。')
    lines.extend(['', '跨版本差值包含特征、发布顺序、Padding、训练遍历、原始全零视觉语义和 Seed 数变化。'
                  '它不能单独估计文本或音频替换的贡献。当前资料仍未公开作者 Table 4 的实际 Validation 名单、完整执行记录及逐 Seed 权重。'
                  '公开入口使用 120 个训练池对话并在训练过程中查看 Test，本轮遵守冻结 108／12／31 与独立 Validation 选模。'
                  'README 给出 1475 的示例，论文完整五 Seed 未公开。本轮固定使用 20261203–20261207。'
                  'Python 3.10.13、PyTorch 1.13.1+cu117 与 PyG 2.4.0 和 CMERC README 对齐。其 `torch-sparse` 版本、GPU 与扩展算子路径未完全对齐，'
                  '本轮使用通过发布前向和梯度对照的张量图算子。 '
                  '[上一轮 DenseFace 对照](../iemocap_denseface_reproduction/OFFICIAL_FEATURE_REPRODUCTION_COMPARISON.md) · '
                  '[原始划分审计](../audits/cmerc_original_paper_split_20261128/ORIGINAL_PAPER_SPLIT_AUDIT.md)', '',
                  f'共同 Validation 先核验，40 个选择锁 SHA-256 为 `{lock_sha}`。锁定后才读取 Test 标签。'
                  '本轮只发布分类评价，Test 未参与调参、特征或协议选择。', ''])
    return '\n'.join(lines)


def publish(root, aligned, output, pretest_only, padding_path):
    results, selected, proofs, alignment, alignment_sha, lock_sha = load(root, aligned, pretest_only)
    output.mkdir(parents=True, exist_ok=True)
    names = [VALID_CSV, UNKNOWN_CSV]
    if not pretest_only:
        names += [FULL_CSV, *MD_NAMES.values(), COMPARISON, MANIFEST]
    require(not any((output / name).exists() for name in names), 'Publication would overwrite prior results')
    with TemporaryDirectory(dir=output) as scratch:
        target = Path(scratch)
        write_csv(target / VALID_CSV, contrasts(results, 'forward', ('validation',)))
        roles = ('validation',) if pretest_only else ROLES
        write_csv(target / UNKNOWN_CSV, contrasts(results, 'labels', roles) + scoring_label_deltas(results, roles))
        if not pretest_only:
            write_csv(target / FULL_CSV, full_rows(results, ROLES))
            for model, name in MD_NAMES.items():
                (target / name).write_text(model_report(model, results, selected, proofs, root), encoding='utf-8')
            (target / COMPARISON).write_text(comparison(results, lock_sha, padding_path.is_file()), encoding='utf-8')
            evidence = {'canonical_sha256': alignment['canonical_sha256'], 'alignment_sha256': alignment_sha,
                        'lock_sha256': lock_sha,
                        'padding_diagnostic_sha256': digest(padding_path) if padding_path.is_file() else None,
                        'release_sha256': {name: digest(target / name) for name in names if name != MANIFEST},
                        'runs': {'/'.join(map(str, key)): proof for key, proof in proofs.items()}}
            (target / MANIFEST).write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in names:
            (target / name).replace(output / name)
    print(f'Published {len(names)} verified reports for {len(proofs)} selections and {len(results)} evaluations.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument('--aligned', type=Path)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--padding', type=Path)
    parser.add_argument('--pretest-only', action='store_true')
    args = parser.parse_args()
    publish(args.root, args.aligned or args.root / 'aligned', args.output, args.pretest_only,
            args.padding or args.root / 'PADDING_DIAGNOSTIC.json')


if __name__ == '__main__':
    main()
