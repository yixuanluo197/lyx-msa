"""Validation-only six-Seed IEMOCAP audit and additive aggregate publication.

No model or checkpoint tensor is loaded. Historical checkpoint/epoch/teacher
receipts are audited using the unchanged Phase 2 validator. Only signed
Canonical Train/Validation metadata and existing Validation prediction caches
are decoded to add the previously unreported multiclass Brier score.
"""
import argparse
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from baseline_protocol_repair import report as previous
from baseline_protocol_repair import protocol as phase2
from baseline_protocol_repair.data import HISTORICAL_ROOT, _evidence, _members, _source_path
from baseline_protocol_repair.provenance import sha256
from baseline_seed_confirmation import protocol as phase2_1
from downstream_v2.metrics import evaluate

SEEDS = (1475, 20261203, 20261204, 20261205, 20261206, 20261207)
METRICS = ('weighted_f1', 'macro_f1', 'accuracy', 'ece', 'brier_multiclass', 'nll')
HIGHER = frozenset(('weighted_f1', 'macro_f1', 'accuracy'))
STATUS = 'VALIDATION_SIX_SEED_CONFIRMATION_NOT_TEST_EVALUATION'
OUTPUTS = ('IEMOCAP_SEED_EXTENSION_REPORT.md', 'IEMOCAP_PER_SEED_RESULTS.csv',
           'SEED_20261203_DIAGNOSIS.md', 'IEMOCAP_SEED_SUMMARY.csv',
           'IEMOCAP_PAIRED_DIFFERENCES.csv', 'IEMOCAP_LEAVE_ONE_SEED_OUT.csv',
           'IEMOCAP_GRADIENT_SUMMARY.csv', 'SEED_20261203_CURVES.csv',
           'IEMOCAP_SOURCE_MANIFEST.json')


def require(condition, message):
    if not condition: raise ValueError(message)


def read(path): return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


@contextmanager
def scoped_validator(seed, status, configuration):
    names = ('SEED', 'STATUS', 'configuration', 'jobs', 'choose_meld')
    saved = {k: getattr(previous, k) for k in names}
    try:
        previous.SEED, previous.STATUS, previous.configuration = seed, status, configuration
        previous.jobs = lambda: [('IEMOCAP', 'weighted_nll', m) for m in ('m3net', 'cmerc')]
        previous.choose_meld = lambda _: {'not_applicable': 'IEMOCAP-only audit'}
        yield
    finally:
        for name, value in saved.items(): setattr(previous, name, value)


def canonical_metadata(source_root, role):
    require(role in ('train', 'validation'), 'Test metadata is not addressable')
    evidence = _evidence()
    recorded = HISTORICAL_ROOT / f'features_reconstructed_v2/hybrid_text_20261204/aligned/IEMOCAP/{role}.npz'
    signature = evidence['sources'][str(recorded)]['sha256']
    path = _source_path(source_root, recorded)
    members = ('dialogue_id', 'utterance_id', 'source_utterance_index', 'masked_labels')
    values = _members(path, members, signature, metadata=True)
    keys = [(str(d), str(u)) for d, u in zip(values['dialogue_id'], values['utterance_id'])]
    require(len(set(keys)) == len(keys), 'Canonical Dialogue/Utterance keys are not unique')
    labels = np.asarray(values['masked_labels'])
    require(labels.ndim == 1 and labels.dtype.kind in 'iu' and np.all((labels >= -1) & (labels < 6)), 'Invalid Canonical labels')
    expected = (5163, 5112) if role == 'train' else (647, 646)
    require((len(labels), int((labels >= 0).sum())) == expected, 'Canonical mask/count changed')
    return {'keys': keys, 'labels': labels, 'known': labels >= 0,
            'receipt': {'path': str(path), 'sha256': signature, 'role': role,
                        'decoded_members': list(members), 'rows': len(labels),
                        'known_rows': expected[1], 'unknown_context_rows': expected[0]-expected[1]}}


def audit_prediction_arrays(logp, known, keys, canonical, selected):
    """Match exact keys/knownness and independently replay signed selected metrics."""
    logp, known = np.asarray(logp), np.asarray(known)
    keys = [(str(d), str(u)) for d, u in keys]
    wanted, labels = canonical['keys'], canonical['labels']
    require(len(keys) == len(set(keys)) == len(wanted) and set(keys) == set(wanted), 'Prediction key bijection changed')
    require(keys == wanted, 'Prediction traversal differs from the frozen published order')
    require(known.dtype == np.bool_ and known.shape == (len(labels),) and np.array_equal(known, canonical['known']), 'Prediction known-label mask changed')
    require(logp.shape == (len(labels), 6) and np.isfinite(logp).all() and np.all(logp <= 0), 'Invalid Validation log probabilities')
    logp = logp.astype(np.float64)
    probabilities = np.exp(logp)
    require(np.allclose(probabilities.sum(1), 1, atol=2e-6, rtol=0), 'Prediction probabilities are not normalized')
    out = evaluate(labels, probabilities, dataset='IEMOCAP', label_mask=known, log_probabilities=logp)
    cl, cal = out['classification'], out['calibration']
    metrics = {'weighted_f1': cl['weighted_f1']/100, 'macro_f1': cl['macro_f1']/100,
               'accuracy': cl['accuracy']/100, 'ece': cal['ece']/100,
               'brier_multiclass': cal['brier_multiclass'], 'nll': cal['nll']}
    exact = ('weighted_f1', 'macro_f1', 'accuracy')
    for name in exact:
        require(metrics[name] == selected[name], 'Cached prediction changed exact classification metric: '+name)
    require(cl['confusion_matrix'] == selected['confusion'] and cl['labeled_rows'] == selected['known'], 'Cached prediction changed confusion/counts')
    delta = {name: abs(metrics[name]-selected[name]) for name in ('ece', 'nll')}
    require(all(math.isfinite(v) and v <= 1e-6 for v in delta.values()), 'Cached prediction changed continuous metric beyond fixed tolerance')
    conf = probabilities[known].max(1)
    # This is the existing repository definition: sum over six classes, then
    # mean over known utterances; it is not divided by class count or binary.
    manual = float(np.square(probabilities[known]-np.eye(6)[labels[known]]).sum(1).mean())
    require(math.isclose(manual, metrics['brier_multiclass'], abs_tol=1e-14, rel_tol=0), 'Brier convention changed')
    return {**metrics, 'mean_confidence': float(conf.mean()),
            'confidence_minus_accuracy': float(conf.mean()-metrics['accuracy']),
            'known_rows': int(known.sum()), 'canonical_rows': len(labels),
            'cache_replay_max_metric_delta': max(delta.values()),
            'brier_definition': 'mean_i sum_k (p_ik-onehot_yik)^2; unscaled, no division by K'}


def audit_prediction_cache(path, canonical, selected):
    path = Path(path)
    require(path.name == 'validation_predictions.npz', 'Only saved Validation prediction caches are readable')
    with np.load(path, allow_pickle=False) as z:
        keys = list(zip(z['dialogue_id'].tolist(), z['utterance_id'].tolist()))
        result = audit_prediction_arrays(z['log_probabilities'], z['known'], keys, canonical, selected)
    return result, {'path': str(path), 'sha256': sha256(path),
                    'sample_keys_match_canonical': True, 'known_mask_matches_canonical': True,
                    'exact_classification_and_confusion_replay': True,
                    'continuous_metric_atol': 1e-6, 'continuous_metric_rtol': 0,
                    'historically_separately_signed': False,
                    'cache_lineage_scope': 'First-use SHA and exact aggregate/key replay; no claim that old selection separately signed this cache',
                    'new_forward_runs': 0}


def verify_reused_publication(seed, audit, phase2_reports, phase2_1_reports):
    """Bind old scoped receipts and metrics to the immutable aggregate delivery."""
    if seed == 20261203:
        root = Path(phase2_reports)
        checksum_path = root/'SOURCE_HASH_MANIFEST.json'
        checksum = read(checksum_path)
        source = checksum
        csv_path = root/'PILOT_RESULTS.csv'
    elif seed in (1475, 20261204):
        root = Path(phase2_1_reports)
        checksum_path = root/'SHA256_MANIFEST.json'
        checksum = read(checksum_path)
        manifest = read(root/'DATA_SOURCE_MANIFEST.json')
        group = 'official' if seed == 1475 else 'additional'
        source = manifest['sources'][group+'/IEMOCAP']
        csv_path = root/'PER_SEED_RESULTS.csv'
    else:
        raise ValueError('Only the three old Seeds can be reused')
    for name, expected in checksum['public_files_sha256'].items():
        require(Path(name).name == name and sha256(root/name) == expected, 'Published history changed: '+name)
    repo = Path(previous.__file__).resolve().parents[1]
    for name, expected in checksum['publication_code_sha256'].items():
        path = Path(previous.__file__).parent/name if seed == 20261203 else repo/name
        require(sha256(path) == expected, 'Historical publication code changed: '+name)
    require(source['source_lock_sha256'] == audit['source_lock_sha256'], 'Reused execution lock differs from published history')
    for name, expected in audit['private_receipts_sha256'].items():
        require(source['private_receipts_sha256'].get(name) == expected, 'Reused private receipt differs from published history: '+name)
    with csv_path.open() as stream:
        records = [r for r in csv.DictReader(stream) if r['dataset']=='IEMOCAP' and int(r['seed'])==seed]
    require(len(records)==2 and {r['model'] for r in records} == {'m3net','cmerc'}, 'Incomplete old published model pair')
    for row in audit['results']:
        old = next(r for r in records if r['model']==row['model'])
        for name in ('weighted_f1','macro_f1','accuracy','ece','nll'):
            require(float(old[name]) == row[name], 'Reused published metric changed: '+name)
        for name in ('selected_epoch','epochs_completed','optimizer_updates','canonical_rows','known_rows','unknown_context_rows'):
            require(int(old[name]) == row[name], 'Reused published count changed: '+name)
        for name in ('source_commit','source_lock_sha256','input_sha256','config_sha256','selection_sha256','checkpoint_sha256'):
            require(old[name] == row[name], 'Reused published provenance changed: '+name)
    return {'manifest_path': str(checksum_path), 'manifest_sha256': sha256(checksum_path),
            'published_results_path': str(csv_path), 'published_results_sha256': sha256(csv_path),
            'all_original_metrics_identical': True, 'private_receipt_hashes_identical': True}


def seed_specs(new_private, new_snapshot, phase2_private, phase2_snapshot, phase2_1_private, phase2_1_snapshot):
    from baseline_seed_visual_extension import protocol
    specs = []
    for seed in SEEDS:
        if seed == 20261203:
            private, snapshot, status = Path(phase2_private), Path(phase2_snapshot), phase2.STATUS
            config = phase2.configuration
        elif seed in (1475, 20261204):
            rep = 'official' if seed == 1475 else 'additional'
            private, snapshot, status = Path(phase2_1_private)/rep, Path(phase2_1_snapshot), phase2_1.STATUS
            config = lambda d, m, o, rep=rep: phase2_1.configuration(d, m, o, rep)
        else:
            private, snapshot, status = Path(new_private)/f'seed{seed}', Path(new_snapshot), protocol.STATUS
            config = lambda d, m, o, seed=seed: protocol.configuration(d, m, o, seed)
        specs.append({'seed': seed, 'private': private, 'snapshot': snapshot, 'status': status, 'config': config})
    return specs


def summarize(rows):
    require(len(rows) == 12 and {(r['seed'], r['model']) for r in rows} == {(s, m) for s in SEEDS for m in ('m3net', 'cmerc')}, 'Require all twelve six-Seed models')
    by = {(r['seed'], r['model']): r for r in rows}
    summaries, paired, sensitivity = [], [], []
    for model in ('m3net', 'cmerc'):
        group = [by[s, model] for s in SEEDS]
        record = {'dataset': 'IEMOCAP', 'model': model, 'seed_count': 6, 'status': STATUS}
        for name in METRICS:
            xs = [r[name] for r in group]
            require(all(math.isfinite(x) for x in xs), 'Nonfinite summary input')
            record.update({name+'_mean': statistics.fmean(xs), name+'_sd_ddof1': statistics.stdev(xs),
                           name+'_median': statistics.median(xs), name+'_min': min(xs), name+'_max': max(xs)})
        summaries.append(record)
    for seed in SEEDS:
        row = {'seed': seed, 'dataset': 'IEMOCAP', 'difference': 'CMERC minus M3Net', 'status': STATUS}
        for name in METRICS:
            delta = by[seed, 'cmerc'][name]-by[seed, 'm3net'][name]
            row[name+'_delta'] = delta
            row[name+'_CMERC_better'] = delta > 0 if name in HIGHER else delta < 0
        paired.append(row)
    for omitted in (None, *SEEDS):
        included = [s for s in SEEDS if s != omitted]
        for name in METRICS:
            a = statistics.fmean(by[s, 'm3net'][name] for s in included)
            b = statistics.fmean(by[s, 'cmerc'][name] for s in included)
            delta = b-a
            better = 'tie' if delta == 0 else ('cmerc' if (delta > 0 if name in HIGHER else delta < 0) else 'm3net')
            sensitivity.append({'omitted_seed': 'NONE_PRIMARY_SIX_SEEDS' if omitted is None else omitted,
                                'seed_count': len(included), 'metric': name, 'm3net_mean': a, 'cmerc_mean': b,
                                'CMERC_minus_M3Net_mean': delta, 'better_mean_model': better,
                                'analysis_role': 'PRIMARY' if omitted is None else 'SENSITIVITY_ONLY_NOT_EXCLUSION',
                                'statistical_significance_claim': False})
    return summaries, paired, sensitivity


def gradient_summary(audits):
    result = []
    for seed, audit in audits.items():
        for model in ('m3net', 'cmerc'):
            components = sorted({d['component'] for d in audit['diagnostics'] if d['model'] == model})
            selected = next(r['selected_epoch'] for r in audit['results'] if r['model'] == model)
            for component in components:
                ds = [d for d in audit['diagnostics'] if d['model'] == model and d['component'] == component]
                require(len(ds) == 80 and all(d['canonical_unknown_eligible'] == 0 for d in ds), 'Incomplete/unknown auxiliary diagnostics')
                n = sum(d['batches'] for d in ds)
                row = {'seed': seed, 'model': model, 'component': component, 'epochs': 80,
                       'batch_component_records': n, 'selected_epoch': selected,
                       'unknown_supervised_eligible': 0, 'all_values_finite': True,
                       'zero_raw_gradient_batch_components': sum(d['zero_raw_gradient_batches'] for d in ds)}
                for name in ('raw_loss', 'scaled_loss', 'raw_gradient_l2', 'scaled_gradient_l2'):
                    row[name+'_batch_weighted_mean'] = sum(d[name+'_mean']*d['batches'] for d in ds)/n
                    row[name+'_min'] = min(d[name+'_min'] for d in ds)
                    row[name+'_max'] = max(d[name+'_max'] for d in ds)
                    row[name+'_selected_epoch_batch_mean'] = next(d[name+'_mean'] for d in ds if d['epoch'] == selected)
                result.append(row)
    return result


def collect_all(*, new_private, new_snapshot, phase2_private, phase2_snapshot,
                phase2_1_private, phase2_1_snapshot, source_root,
                phase2_reports='experiments/baseline_retraining_20261211/phase2_protocol_repair',
                phase2_1_reports='experiments/baseline_retraining_20261211/phase2_1_seed_confirmation'):
    canonical = canonical_metadata(source_root, 'validation')
    train = canonical_metadata(source_root, 'train')
    audits, rows, caches, curves, reuse = {}, [], {}, [], {}
    reference_input = None
    for spec in seed_specs(new_private, new_snapshot, phase2_private, phase2_snapshot, phase2_1_private, phase2_1_snapshot):
        seed, private = spec['seed'], spec['private']
        for model in ('m3net', 'cmerc'):
            effective = spec['config']('IEMOCAP', model, 'weighted_nll')
            reference = phase2.configuration('IEMOCAP', model, 'weighted_nll')
            require({k:v for k,v in effective.items() if k not in ('seed','status')} ==
                    {k:v for k,v in reference.items() if k not in ('seed','status')},
                    'A non-Seed training setting differs from Phase 2')
        with scoped_validator(seed, spec['status'], spec['config']):
            audit = previous.collect(private, spec['snapshot'], verify_checkpoints=True)
        manifest = audit['input_manifests']['IEMOCAP/weighted_nll']
        require(reference_input is None or reference_input == manifest, 'Feature bytes or Canonical cohort changed between Seeds')
        reference_input = manifest
        require(manifest['validation']['metadata']['sha256'] == canonical['receipt']['sha256'] and manifest['train']['metadata']['sha256'] == train['receipt']['sha256'], 'Canonical metadata differs from each actual training input')
        audits[seed] = audit
        if seed in SEEDS[:3]:
            reuse[seed] = verify_reused_publication(seed, audit, phase2_reports, phase2_1_reports)
        for row in audit['results']:
            model = row['model']; run = private/'cases/IEMOCAP/weighted_nll/runs'/model
            selection = read(run/'selection.json')
            replay, proof = audit_prediction_cache(run/'validation_predictions.npz', canonical, selection['selected_validation'])
            # Retain originally signed five metric values; only Brier is new.
            rows.append({**row, 'brier_multiclass': replay['brier_multiclass'],
                         'mean_confidence': replay['mean_confidence'],
                         'confidence_minus_accuracy': replay['confidence_minus_accuracy'],
                         'prediction_cache_sha256': proof['sha256'],
                         'cache_replay_max_metric_delta': replay['cache_replay_max_metric_delta'],
                         'reused_from_previous_phase': seed in SEEDS[:3],
                         'valid_for_primary_analysis': True, 'technical_fault_proven': False})
            caches[f'{seed}/{model}'] = proof
            if seed == 20261203:
                for epoch in lines(run/'epochs.jsonl'):
                    curves.append({'seed': seed, 'model': model, 'epoch': epoch['epoch'],
                                   'selected_checkpoint': epoch['epoch'] == row['selected_epoch'],
                                   'train_dialogues': epoch['train_dialogues'],
                                   'train_context_rows': epoch['train_utterances'],
                                   'train_supervised_rows': epoch['train_supervised'],
                                   'optimizer_updates': epoch['optimizer_updates'],
                                   **{'train_'+k: epoch['train'].get(k, '') for k in ('classification', 'rank', 'modal_contrast', 'context_contrast', 'loss')},
                                   **{'validation_'+k: epoch['validation'][k] for k in ('weighted_f1', 'macro_f1', 'accuracy', 'ece', 'nll')}})
    summary, paired, loso = summarize(rows)
    return {'rows': rows, 'summary': summary, 'paired': paired, 'loso': loso,
            'audits': audits, 'cache_proofs': caches, 'curves_20261203': curves,
            'gradients': gradient_summary(audits), 'reuse_verification': reuse, 'canonical_metadata': {'train': train['receipt'], 'validation': canonical['receipt']}}


def write_csv(path, rows):
    require(rows and all(set(r) == set(rows[0]) for r in rows), 'Inconsistent public CSV fields')
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def diagnosis_text(result):
    rows = [r for r in result['rows'] if r['seed'] == 20261203]
    a, b = [next(r for r in rows if r['model'] == m) for m in ('m3net', 'cmerc')]
    text = ['# Seed 20261203：训练、数据与checkpoint诊断', '',
            '结论：本轮严格收据/源码/输入/梯度/预测重放检查未发现可证实的技术故障，保留该Seed进入六Seed主分析。ECE较差不构成无效依据。', '',
            '| 模型 | 选中epoch | W-F1 % | ECE % | Brier（多类sum） | NLL | 平均置信度 % | Accuracy % |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f"| {r['model']} | {r['selected_epoch']} | {r['weighted_f1']*100:.4f} | {r['ece']*100:.4f} | {r['brier_multiclass']:.6f} | {r['nll']:.6f} | {r['mean_confidence']*100:.4f} | {r['accuracy']*100:.4f} |")
    text += ['', '## 完整训练曲线与checkpoint选择', '']
    for model in ('m3net', 'cmerc'):
        curve = [r for r in result['curves_20261203'] if r['model'] == model]
        require([r['epoch'] for r in curve] == list(range(1,81)), 'Incomplete diagnosis curves')
        choice = next(r for r in curve if r['selected_checkpoint'])
        text.append(f"- {model}：分类loss首轮/所选轮/末轮={curve[0]['train_classification']:.6f}/{choice['train_classification']:.6f}/{curve[-1]['train_classification']:.6f}；所选轮/末轮Validation W-F1={choice['validation_weighted_f1']*100:.4f}%/{curve[-1]['validation_weighted_f1']*100:.4f}%，ECE={choice['validation_ece']*100:.4f}%/{curve[-1]['validation_ece']*100:.4f}%，NLL={choice['validation_nll']:.6f}/{curve[-1]['validation_nll']:.6f}。")
    text += ['', '分类目标首末明显下降，而末轮Validation分数低于已选最佳轮；选模器正确保留最佳checkpoint。后期回落是观察到的优化/泛化行为，不是停训、日志缺失或错误覆盖最佳权重的证据。', '',
             '## CMERC所选轮的损失与梯度', '',
             '| 分项 | raw loss batch均值 | scaled loss batch均值 | scaled全参数梯度L2 batch均值 |',
             '|---|---:|---:|---:|']
    for d in result['gradients']:
        if d['seed']==20261203 and d['model']=='cmerc':
            text.append(f"| {d['component']} | {d['raw_loss_selected_epoch_batch_mean']:.6f} | {d['scaled_loss_selected_epoch_batch_mean']:.6f} | {d['scaled_gradient_l2_selected_epoch_batch_mean']:.6f} |")
    text += ['', '这些数值证明辅助目标参与优化。CC范数较大不能证明其造成ECE恶化，分项范数不能相加为总范数；其他Seed的对照与受控模块消融才可识别影响。', '',
             f"CMERC平均置信度−正确率为{b['confidence_minus_accuracy']*100:+.4f}pp，M³Net为{a['confidence_minus_accuracy']*100:+.4f}pp；这是描述性的过/欠置信证据，不识别其因果来源。",
             '', '已逐项核验：80轮预算完整；最大Validation W-F1的最早epoch正确；best/last checkpoint、完整训练历史及梯度日志SHA匹配；来源和实际导入模块一致；两模型独立初始化；同Seed新M³Net的Train-only Difficulty来源正确；全部分项有限；未知标签eligibility为0；Canonical Train 5163/5112和Validation647/646的上下文/监督分母不变。',
             '', '完整80轮Train loss及Validation W-F1/Macro-F1/Accuracy/ECE/NLL见SEED_20261203_CURVES.csv；历史没有逐轮概率缓存，不能重建逐轮Brier，表中Brier仅为已冻结选中checkpoint。',
             '', '当前选择目标是Validation W-F1，不是最低ECE。两模型选中轮次不同不构成checkpoint错误。CC/MSCL/CSCL为已启用且可微的目标，CC约束移除前后真类支持度，不直接最小化ECE；较大梯度或较差ECE不是数据损坏证据。未做模块受控消融，不能认定某一损失导致此Seed的过置信。',
             '', '新旧模型都保留未知话语作为图/GRU上下文；监督资格与上下文参与必须区分。留一Seed分析只作为敏感性，不修改主分析的六个预设Seed。历史入口和结果不覆盖；20261203的本轮诊断仅复用缓存，不对该Seed执行新前向；新增后三个Seed的六项训练另有独立收据。整个任务不读取Test。', '']
    return '\n'.join(text)


def report_text(result):
    text = ['# IEMOCAP：六Seed修复协议确认', '', STATUS, '',
            '六Seed固定为1475、20261203、20261204、20261205、20261206、20261207；复用前三个Seed，新增后三个Seed，各运行M³Net及CMERC。全部使用D全重建特征、原Weighted NLL及Phase2.1训练配置和最早Validation W-F1最佳checkpoint。', '',
            '有效协议：Adam；LR=1e−4，无Scheduler；WD=3e−5；Batch16；FP32；80轮；Dropout=0.5；BN和未打包BiGRU保留；CC/MSCL/CSCL权重=0.005/0.05/0.05。逐Seed有效配置除seed/status外逐项与Phase2完全匹配；特征、Canonical顺序和Train-only配对Teacher来源均核验。', '',
            '下表前四项为百分数，Brier与NLL不缩放；SD为样本SD(ddof=1)，Brier为mean_i sum_k(p_ik−onehot_yik)^2，不除以6，不能与二元正确性Brier或除以类别数的版本混比。', '',
            '| 模型 | W-F1 均值±SD % | Macro-F1 均值±SD % | Accuracy 均值±SD % | ECE 均值±SD % | Brier 均值±SD | NLL 均值±SD |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in result['summary']:
        cells = [f"{r[n+'_mean']*100:.4f}±{r[n+'_sd_ddof1']*100:.4f}" if n in METRICS[:4] else f"{r[n+'_mean']:.6f}±{r[n+'_sd_ddof1']:.6f}" for n in METRICS]
        text.append(f"| {r['model']} | "+' | '.join(cells)+' |')
    text += ['', '各项中位数、范围见IEMOCAP_SEED_SUMMARY.csv；逐Seed配对差值见IEMOCAP_PAIRED_DIFFERENCES.csv。', '', '## 逐Seed稳定性', '']
    for name in METRICS:
        wins = sum(r[name+'_CMERC_better'] for r in result['paired'])
        ties = sum(r[name+'_delta'] == 0 for r in result['paired'])
        text.append(f'- {name}：CMERC优于M³Net {wins}/6，持平{ties}/6，M³Net优于CMERC {6-wins-ties}/6。')
    text += ['', '各Seed上的差异保留正负方向；均值排名与逐Seed一致性共同评估，不将单个最好Seed当作稳定优势。', '', '## 留一Seed敏感性（不删样本）', '']
    for metric in METRICS:
        full = next(r for r in result['loso'] if r['metric'] == metric and r['analysis_role'] == 'PRIMARY')
        subset = [r for r in result['loso'] if r['metric'] == metric and r['analysis_role'] != 'PRIMARY']
        stable = all(r['better_mean_model'] == full['better_mean_model'] for r in subset)
        deltas = [r['CMERC_minus_M3Net_mean'] for r in subset]
        scale = 100 if metric in METRICS[:4] else 1
        unit = 'pp' if scale == 100 else 'raw'
        text.append(f"- {metric}：主分析均值差={full['CMERC_minus_M3Net_mean']*scale:+.6f}{unit}；任意留一后的范围[{min(deltas)*scale:+.6f}, {max(deltas)*scale:+.6f}]{unit}；平均排名对任意留一{'保持一致' if stable else '存在反转'}。")
    text += ['', '20261203不能因较差ECE剔除：其80轮预算、选模、签名、梯度、数据known-mask和预测缓存重放全部通过；详细证据见SEED_20261203_DIAGNOSIS.md。', '',
             '六Seed共享同一Dialogue划分，均值/SD/中位数及配对差异仅描述训练随机性，不将其当作独立数据样本宣称显著。固定配置和小Seed数不支持普遍优越性结论；本轮没有未修复mask的六Seed匹配对照，不能识别mask修复本身的净收益。', '',
             '三个旧Seed的原五项指标保留，Brier及置信度来自已有Validation预测与签名Canonical标签的同键复算。历史selection没有单独签名预测缓存，本轮登记first-use SHA并要求原classification/confusion完全重放、连续ECE/NLL绝对差不超过1e−6，不冒称已有更强历史签名。', '',
             '不读取Test、不使用官方特征、不更改网络结构、不做学习率搜索，不因任一Seed表现不佳重跑或删样本。', '']
    return '\n'.join(text)


def publish(output, **kwargs):
    result = collect_all(**kwargs)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    require(not any((output/n).exists() for n in OUTPUTS), 'Preserve existing Phase2.2 IEMOCAP publication')
    for name, rows in [('IEMOCAP_PER_SEED_RESULTS.csv', result['rows']), ('IEMOCAP_SEED_SUMMARY.csv', result['summary']),
                       ('IEMOCAP_PAIRED_DIFFERENCES.csv', result['paired']), ('IEMOCAP_LEAVE_ONE_SEED_OUT.csv', result['loso']),
                       ('IEMOCAP_GRADIENT_SUMMARY.csv', result['gradients']), ('SEED_20261203_CURVES.csv', result['curves_20261203'])]:
        write_csv(output/name, rows)
    (output/'IEMOCAP_SEED_EXTENSION_REPORT.md').write_text(report_text(result))
    (output/'SEED_20261203_DIAGNOSIS.md').write_text(diagnosis_text(result))
    source = {'status': STATUS, 'dataset': 'IEMOCAP', 'seeds': list(SEEDS),
              'new_model_runs': 6, 'reused_model_runs': 6, 'new_train_epochs': 480, 'reused_train_epochs': 480,
              'canonical_metadata': result['canonical_metadata'], 'reuse_verification': result['reuse_verification'], 'prediction_cache_proofs': result['cache_proofs'],
              'source_audits': {str(seed): {'source_lock_sha256': a['source_lock_sha256'],
                       'source_commit': a['source_lock']['git_commit'], 'source_files_sha256': a['source_lock']['files_sha256'],
                       'private_receipts_sha256': a['private_receipts_sha256'], 'difficulty_aggregates': a['difficulty_aggregates'],
                       'runtime_verification': {k:v for k,v in a['runtime_verification'].items() if k != 'external_module_files_sha256'}} for seed, a in result['audits'].items()},
              'test_labels_read': False, 'model_forward_runs': 0,
              'forward_count_scope': 'report_generation_only; six new training runs separately recorded',
              'checkpoint_tensors_deserialized': 0,
              'brier_definition': 'mean over known utterances of sum over six classes; unscaled'}
    external = {}
    for audit in result['audits'].values():
        for name,h in audit['runtime_verification']['external_module_files_sha256'].items():
            require(name not in external or external[name] == h, 'External dependency changed across seeds')
            external[name] = h
    source['external_module_files_sha256'] = dict(sorted(external.items()))
    (output/'IEMOCAP_SOURCE_MANIFEST.json').write_text(json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--new-private', required=True); p.add_argument('--new-snapshot', required=True)
    p.add_argument('--source-root', default=str(HISTORICAL_ROOT))
    p.add_argument('--phase2-private', default='/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2')
    p.add_argument('--phase2-snapshot', default='/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source')
    p.add_argument('--phase2-1-private', default='/data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211')
    p.add_argument('--phase2-1-snapshot', default='/data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211/execution_source')
    p.add_argument('--phase2-reports', default='experiments/baseline_retraining_20261211/phase2_protocol_repair')
    p.add_argument('--phase2-1-reports', default='experiments/baseline_retraining_20261211/phase2_1_seed_confirmation')
    p.add_argument('--output', required=True)
    a = p.parse_args(); result = publish(**vars(a)); print(json.dumps({'model_runs': len(result['rows']), 'seed_count': 6, 'output': a.output}))


if __name__ == '__main__': main()
