"""Audit and aggregate the five fixed XP04 training seeds on Canonical Validation.

Only signed Train/Validation artifacts and historical public aggregate reports are
used. Per-sample labels and probabilities are used locally for selected-validation
metric replay and confidence aggregates; no such arrays or keys are exported.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from baseline_protocol_repair import protocol as phase2
from baseline_protocol_repair import report as old_report
from baseline_protocol_repair.provenance import verify_source
from baseline_seed_confirmation import protocol as phase21
from baseline_seed_visual_extension import report as phase22
from experiments.baseline_retraining_20261214.phase2_4_training_repair.report import (
    require, read, lines, sha, digest, hash_file, normalize_validation, check_replay,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = Path('/data2/yb/paper')
HISTORICAL = BASE/'.lyx-baseline-phase2_1-runs-20261211'
HISTORY_REPORTS = REPO/'experiments/baseline_retraining_20261211'
PHASE22_REPORT = HISTORY_REPORTS/'phase2_2_seed_and_meld_visual'
XP04_REPORT = REPO/'experiment_records/04_xp_mainline_validation/reports/XP_MAINLINE_REPRODUCTION.md'
SOURCE_ROOT = BASE/'lyx-msa/CMERC'
SEEDS = (42, 1475, 2024, 3407, 67137)
NEW_SEEDS = tuple(seed for seed in SEEDS if seed != 1475)
MODELS = ('m3net', 'cmerc')
METRICS = ('weighted_f1', 'macro_f1', 'accuracy', 'ece', 'nll', 'brier_multiclass')
HIGHER = frozenset(('weighted_f1', 'macro_f1', 'accuracy'))
OUTPUTS = ('PER_SEED_METRICS.csv', 'PER_EPOCH_METRICS.csv', 'SUMMARY.csv',
           'PAIRED_COMPARISON.csv', 'DATA_SOURCE_MANIFEST.json', 'FINAL_REPORT.md')


def table(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    require(rows and all(set(r) == set(rows[0]) for r in rows), 'Inconsistent CSV columns')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify_config(config, seed, model):
    expected = phase2.configuration('IEMOCAP', model, 'weighted_nll')
    require(config['seed'] == seed, 'Actual training Seed changed')
    require({k: v for k, v in config.items() if k not in ('seed', 'status')} ==
            {k: v for k, v in expected.items() if k not in ('seed', 'status')},
            'Non-Seed training configuration changed')


def confidence_metrics(path, canonical, selection):
    replay, proof = phase22.audit_prediction_cache(path, canonical, selection)
    with np.load(path, allow_pickle=False) as saved:
        prob = np.exp(saved['log_probabilities'][canonical['known']].astype(np.float64))
    labels = canonical['labels'][canonical['known']]
    confidence = prob.max(1)
    correct = prob.argmax(1) == labels
    require(correct.any() and (~correct).any(), 'Missing correct or incorrect subset for confidence')
    replay['correct_mean_confidence'] = float(confidence[correct].mean())
    replay['incorrect_mean_confidence'] = float(confidence[~correct].mean())
    replay['incorrect_confidence_ge_0_9'] = float((confidence[~correct] >= .9).mean())
    if 'brier' in selection:
        require(math.isclose(selection['brier'], replay['brier_multiclass'], abs_tol=1e-6, rel_tol=0),
                'Selected Brier differs from independent cache replay')
    return replay, proof


def phase22_reference():
    publication = read(PHASE22_REPORT/'SHA256_MANIFEST.json')
    for name, checksum in publication['public_files_sha256'].items():
        require(Path(name).name == name, 'Unexpected publication path')
        hash_file(PHASE22_REPORT/name, checksum)
    rows = table(PHASE22_REPORT/'IEMOCAP_PER_SEED_RESULTS.csv')
    require(len(rows) == 12, 'Incomplete published six-seed reference')
    require(all(row['split'] == 'validation' and row['test_labels_read'] == 'False'
                for row in rows), 'Historical aggregate scope changed')
    return rows, read(PHASE22_REPORT/'IEMOCAP_SOURCE_MANIFEST.json')


def xp04_public_aggregate():
    """Resolve only the already published five-seed aggregate rows."""
    found = {}
    for line in XP04_REPORT.read_text().splitlines():
        columns = [value.strip() for value in line.strip('|').split('|')]
        if (len(columns)==7 and columns[0]=='IEMOCAP' and
                columns[1] in ('baseline','cmerc') and all(' ± ' in v for v in columns[2:])):
            model = 'm3net' if columns[1]=='baseline' else 'cmerc'
            require(model not in found, 'Ambiguous XP04 published result')
            found[model] = {}
            for key, value in (('weighted_f1',columns[3]),('ece',columns[6])):
                mean,sd = map(float,value.split(' ± '))
                found[model][key+'_percent_mean'] = mean
                found[model][key+'_percent_sd_ddof1'] = sd
    require(set(found)==set(MODELS), 'Missing XP04 published aggregate')
    return {'role':'historical_public_test_aggregate_only','models':found,'sha256':sha(XP04_REPORT)}


def historical(case, canonical, references, published_manifest):
    with phase22.scoped_validator(1475, phase21.STATUS,
                                  lambda d, m, o: phase21.configuration(d, m, o, 'official')):
        audit = old_report.collect(HISTORICAL/'official', HISTORICAL/'execution_source',
                                   verify_checkpoints=True)
    proof = phase22.verify_reused_publication(
        1475, audit, HISTORY_REPORTS/'phase2_protocol_repair',
        HISTORY_REPORTS/'phase2_1_seed_confirmation')
    published = published_manifest['source_audits']['1475']
    require(published['source_lock_sha256'] == audit['source_lock_sha256'] and
            published['private_receipts_sha256'] == audit['private_receipts_sha256'],
            'Historical 1475 receipt hashes differ from Phase2.2 publication')
    selected = []
    curves = []
    for row in audit['results']:
        model = row['model']
        run = case/'runs'/model
        record = read(run/'selection.json')
        config = read(run/'effective.json')['config']
        verify_config(config, 1475, model)
        metrics, cache_proof = confidence_metrics(run/'validation_predictions.npz', canonical,
                                                  record['selected_validation'])
        reference = next(r for r in references if int(r['seed']) == 1475 and r['model'] == model)
        require(reference['selection_sha256'] == sha(run/'selection.json') and
                reference['prediction_cache_sha256'] == cache_proof['sha256'] ==
                published_manifest['prediction_cache_proofs'][f'1475/{model}']['sha256'],
                'Historical selection/cache signature changed')
        for key in (*METRICS, 'mean_confidence', 'confidence_minus_accuracy'):
            # Five old metrics come from the selection record; Brier and
            # confidence were computed on the signed Phase2.2 replay.
            expected = metrics[key] if key == 'brier_multiclass' or 'confidence' in key else row[key]
            require(math.isclose(float(reference[key]), expected, abs_tol=1e-12, rel_tol=0),
                    'Historical metric differs from published record: '+key)
        epochs = list(lines(run/'epochs.jsonl'))
        selected.append(selected_row(1475, model, record, metrics, epochs, run, reused=True))
        curves.extend(epoch_rows(1475, model, epochs, record, metrics, reused=True))
    return selected, curves, {'published_proof': proof, 'source_lock_sha256': audit['source_lock_sha256'],
                              'private_receipts_sha256': audit['private_receipts_sha256']}


def selected_row(seed, model, selection, metrics, epochs, run, reused=False):
    result = {'seed': seed, 'model': model, 'ranking': 'SUM' if model == 'cmerc' else '',
              'role': 'validation', 'reused': reused, 'selected_epoch': selection['selected_epoch'],
              'epochs_completed': selection['epochs_completed'], 'known_rows': 646,
              'canonical_rows': 647,
              **{k: selection['selected_validation'][k] for k in METRICS if k != 'brier_multiclass'},
              **{k: metrics[k] for k in ('brier_multiclass', 'mean_confidence',
                  'confidence_minus_accuracy', 'correct_mean_confidence',
                  'incorrect_mean_confidence', 'incorrect_confidence_ge_0_9')},
              'optimizer_updates': selection['optimizer_updates'],
              'elapsed_seconds': selection['elapsed_seconds'], 'checkpoint_sha256': selection['checkpoint_sha256'],
              'source_commit': selection['source_commit'], 'source_lock_sha256': selection['source_lock_sha256'],
              'input_sha256': selection['input_sha256'], 'config_sha256': selection['config_sha256'],
              'selection_sha256': sha(run/'selection.json'),
              'prediction_cache_sha256': sha(run/'validation_predictions.npz'),
              'test_labels_read': False}
    for key in ('weighted_f1','ece','nll','accuracy'):
        result['late10_'+key] = statistics.fmean(item['validation'][key] for item in epochs[-10:])
    return result


def epoch_rows(seed, model, epochs, selection, replay, reused=False):
    result = []
    require([r['epoch'] for r in epochs] == list(range(1,81)), 'Incomplete 80-epoch history')
    for item in epochs:
        val = item['validation']
        is_selected = item['epoch'] == selection['selected_epoch']
        brier = val.get('brier', replay['brier_multiclass'] if is_selected else '')
        if not reused:
            require('brier' in val, 'New validation Brier missing')
            normalize_validation(val)
        else:
            old_report._validation(val, 'IEMOCAP')
        result.append({'seed': seed, 'model': model, 'role': 'validation', 'epoch': item['epoch'],
                       'reused': reused, 'selected_epoch': is_selected,
                       **{k: val[k] for k in METRICS if k != 'brier_multiclass'},
                       'brier_multiclass': brier,
                       'brier_source': 'epoch_log' if 'brier' in val else ('signed_selected_cache' if is_selected else ''),
                       'classification_validation_loss': val['classification_batch_mean'],
                       **{'train_'+k: item['train'].get(k, '') for k in
                          ('classification','rank','modal_contrast','context_contrast','loss')},
                       **{k: item[k] for k in ('train_dialogues','train_utterances','train_supervised',
                                              'optimizer_updates','course_ratio','epoch_seconds','peak_gpu_bytes')}})
    return result


def summarize(rows):
    require(len(rows) == 10 and {(r['seed'],r['model']) for r in rows} ==
            {(seed,model) for seed in SEEDS for model in MODELS}, 'Incomplete five-Seed matrix')
    by = {(r['seed'],r['model']):r for r in rows}
    cumulative = []
    paired = []
    for model in MODELS:
        group = [by[seed,model] for seed in SEEDS]
        out = {'model':model, 'seed_count':len(group)}
        for metric in (*METRICS,'mean_confidence','confidence_minus_accuracy',
                       'correct_mean_confidence','incorrect_mean_confidence'):
            values = [r[metric] for r in group]
            require(all(math.isfinite(v) for v in values), 'Nonfinite summary metric')
            out[metric+'_mean'] = statistics.fmean(values)
            out[metric+'_sd_ddof1'] = statistics.stdev(values)
        cumulative.append(out)
    for seed in SEEDS:
        a,b = by[seed,'m3net'],by[seed,'cmerc']
        out = {'seed':seed,'comparison':'CMERC minus M3Net'}
        for key in METRICS:
            delta = b[key]-a[key]
            out[key+'_delta'] = delta
            out[key+'_cmerc_better'] = delta>0 if key in HIGHER else delta<0
        paired.append(out)
    return cumulative, paired


def verify_runtime(path, phase, result, binding, lock, source_lock):
    receipt = read(path)
    require(receipt['phase'] == phase and receipt['binding'] == binding and
            receipt['result_sha256'] == digest(result) and receipt['test_labels_read'] is False and
            receipt['new_execution_code_sha256'] == lock['files_sha256'],
            'Runtime receipt differs from the signed result or execution lock')
    require(receipt['gpu']['uuid'] == lock['gpu_by_seed'][str(binding['seed'])] and
            receipt['gpu']['name'] == 'NVIDIA TITAN Xp', 'GPU binding changed')
    imports = receipt['runtime_imports']
    project = imports['project_modules']
    require(imports['test_data_accessed'] is False and
            imports['project_module_count'] == len(project) > 0,
            'Runtime imports are incomplete')
    require(all(source_lock['files_sha256'].get(item['path']) == item['sha256']
                for item in project.values()), 'Runtime module outside historical source lock')
    return receipt['gpu']['host_index']


def verify_orders(path, seed, model, epochs, difficulty, expected_updates):
    orders = list(lines(path))
    require([r['epoch'] for r in orders] == list(range(1,81)), 'Incomplete training ordering log')
    rank = sorted(range(108), key=lambda i: difficulty['dialogues'][i]['difficulty'])
    for e, observed in zip(epochs, orders):
        ratio = min(1., round(.15 * e['epoch'], 2)) if model == 'cmerc' else 1.
        order = sorted(rank[:int(ratio*108)]) if model == 'cmerc' else list(range(108))
        require(observed['seed']==seed and observed['model']==model and
                observed['train_order_sha256']==digest(order) and
                observed['train_dialogues']==e['train_dialogues']==len(order) and
                observed['course_ratio']==e['course_ratio']==ratio,
                'Training order/curriculum differs from frozen protocol')
        selected_dialogues = [difficulty['dialogues'][i] for i in order]
        require(e['train_utterances']==sum(r['utterances'] for r in selected_dialogues) and
                e['train_supervised']==sum(r['known'] for r in selected_dialogues),
                'Actual optimizer cohort differs from expected curriculum')
    require(sum(e['optimizer_updates'] for e in epochs)==expected_updates,
            'Optimizer update count changed')


def verify_difficulty(case, seed, lock, source_lock, m3_record, m3_binding):
    path = case/'difficulty.json'
    difficulty = read(path)
    require(all(difficulty.get(k)==v for k,v in m3_binding.items()), 'Difficulty binding changed')
    require(difficulty['role']=='train' and difficulty['seed']==seed and difficulty['model']=='m3net'
            and difficulty['test_labels_read'] is False and difficulty['context_rows']==5163 and
            difficulty['known_supervised_rows']==5112 and difficulty['unknown_supervised_rows']==0 and
            difficulty['m3net_checkpoint_sha256']==m3_record['checkpoint_sha256'] and
            difficulty['m3net_selection_sha256']==sha(case/'runs/m3net/selection.json'),
            'Difficulty cohort or same-Seed M3Net provenance changed')
    rows = difficulty['dialogues']
    require(len(rows)==len({r['id'] for r in rows})==108 and
            all(math.isfinite(r['difficulty']) and 0<=r['known']<=r['utterances'] for r in rows) and
            sum(r['known'] for r in rows)==5112 and sum(r['utterances'] for r in rows)==5163,
            'Invalid Train-only Dialogue Difficulty scope')
    verify_runtime(case/'difficulty_execution_receipt.json', 'difficulty', difficulty, m3_binding,
                   lock, source_lock)
    return difficulty


def verify_binding(result, expected):
    require(all(result.get(k)==v for k,v in expected.items()), 'Selection/smoke binding differs')


def collect_new(private, canonical, reference_input):
    from experiments.baseline_retraining_20261220.phase2_7_xp_seed_confirmation import runner
    lock = runner.verify_lock(private)
    lock_path = private/'EXECUTION_LOCK.json'
    lock_sha = sha(lock_path)
    require(lock['test_prohibited'] is True and tuple(lock['seeds']) == NEW_SEEDS and
            tuple(lock['models']) == MODELS and lock['epochs']==80, 'Wrong execution roster')
    source_lock = verify_source(Path(lock['source']))
    require(source_lock['git_commit'] == lock['source_commit'] and
            sha(Path(lock['source'])/'SOURCE_LOCK.json') == lock['source_lock_sha256'],
            'Historical source signature changed')
    smoke_gate = read(private/'SMOKE_GATE.json')
    require(smoke_gate['execution_lock_sha256'] == lock_sha and
            len(smoke_gate['smoke_receipt_sha256'])==8, 'Incomplete smoke gate')
    for path, checksum in smoke_gate['smoke_receipt_sha256'].items():
        hash_file(path, checksum)
    selected = []
    curves = []
    sources = {}
    for seed in NEW_SEEDS:
        case = runner.case_path(private, seed)
        manifest = old_report.public_input_manifest(read(case/'INPUT_MANIFEST.json'))
        require(manifest == reference_input and digest(manifest)==lock['reference_input_sha256'],
                'Canonical input differs from Phase2.2 signed reference')
        records = {}
        bindings = {}
        for model in MODELS:
            run = case/'runs'/model
            record = records[model] = read(run/'selection.json')
            effective = read(run/'effective.json')
            config = effective['config']
            verify_config(config, seed, model)
            require(config==runner.configuration(seed,model),'Effective configuration differs from locked configuration')
            binding = bindings[model] = {
                'seed':seed, 'model':model, 'status':lock['status'],
                'source_lock_sha256':lock['source_lock_sha256'],
                'source_commit':lock['source_commit'],
                'input_sha256':digest(manifest), 'config_sha256':digest(config),
                'test_labels_read':False, 'execution_lock_sha256':lock_sha,
                'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json'),
                'initial_model_state_sha256':record['initial_model_state_sha256'],
            }
            verify_binding(record,binding)
            verify_binding(effective,binding)
            require(len(binding['initial_model_state_sha256'])==64,'Missing initialized model signature')
            require(record['dataset']=='IEMOCAP' and record['objective']=='weighted_nll' and
                    record['criterion']=='validation_weighted_f1' and record['epochs_completed']==80 and
                    effective['started_from_baseline_weights'] is False and
                    effective['difficulty']==record['difficulty'], 'Selection or initialization protocol changed')
            for name,key in (('checkpoint_best.pt','checkpoint_sha256'),
                             ('checkpoint_last.pt','last_checkpoint_sha256'),
                             ('effective.json','effective_config_sha256'),
                             ('epochs.jsonl','epochs_sha256'),
                             ('gradient_diagnostics.jsonl','diagnostics_sha256')):
                hash_file(run/name,record[key])
            smoke_path = case/'smoke'/model/'smoke_receipt.json'
            smoke = read(smoke_path)
            verify_binding(smoke,binding)
            require(smoke['config']==config and all(smoke[k] is True for k in
                    ('finite_backward','restored_adam','restored_rng','restored_model_exactly',
                     'validation_replay_verified')), 'Smoke/restore acceptance failed')
            hash_file(smoke_path,effective['smoke_receipt_sha256'])
            hash_file(smoke_path.parent/'checkpoint_last.pt',smoke['checkpoint_sha256'])
            require(smoke_gate['smoke_receipt_sha256'].get(str(smoke_path))==sha(smoke_path),
                    'Smoke not in locked gate')
            check_replay(smoke)
            verify_runtime(smoke_path.parent/'execution_receipt.json','smoke',smoke,binding,lock,source_lock)
            verify_runtime(run/'execution_receipt.json','train',record,binding,lock,source_lock)
            epochs = list(lines(run/'epochs.jsonl'))
            require([r['epoch'] for r in epochs]==list(range(1,81)), 'Incomplete 80-epoch run')
            best = max(range(80),key=lambda i: epochs[i]['validation']['weighted_f1'])
            require(record['selected_epoch']==best+1 and
                    record['selected_validation_weighted_f1']==epochs[best]['validation']['weighted_f1'],
                    'Earliest maximum W-F1 selection changed')
            normalize_validation(record['selected_validation'])
            check_replay(record,epochs[best]['validation'])
            with phase22.scoped_validator(seed, lock['status'], lambda d,m,o: runner.configuration(seed,m)):
                diagnostics = old_report.aggregate_diagnostics(
                    run/'gradient_diagnostics.jsonl','IEMOCAP','weighted_nll',model,epochs)
            counts = {d['epoch']:d['supervised_utterances_sum'] for d in diagnostics if d['component']=='classification'}
            require(all(counts[e['epoch']]==e['train_supervised'] for e in epochs),
                    'Supervision support differs from actual diagnostic logs')
            metrics, proof = confidence_metrics(run/'validation_predictions.npz', canonical,
                                               record['selected_validation'])
            selected.append(selected_row(seed,model,record,metrics,epochs,run))
            curves.extend(epoch_rows(seed,model,epochs,record,metrics))
            for path in (run/'selection.json',run/'effective.json',run/'epochs.jsonl',
                         run/'gradient_diagnostics.jsonl',run/'training_orders.jsonl',
                         run/'execution_receipt.json',run/'validation_predictions.npz',
                         smoke_path,smoke_path.parent/'execution_receipt.json'):
                sources[str(path)] = sha(path)
        require(bindings['m3net']['initial_model_state_sha256']==bindings['cmerc']['initial_model_state_sha256'],
                'Paired models do not have the same initial parameter state signature')
        difficulty = verify_difficulty(case,seed,lock,source_lock,records['m3net'],bindings['m3net'])
        require(records['m3net']['difficulty'] is None, 'M3Net unexpectedly consumes Difficulty')
        lineage = records['cmerc']['difficulty']
        require(lineage['sha256']==sha(case/'difficulty.json') and
                lineage['teacher_checkpoint_sha256']==records['m3net']['checkpoint_sha256'] and
                lineage['source_seed']==seed and lineage['path']==str(case/'difficulty.json') and
                lineage['paired_m3net_selection_path']==str(case/'runs/m3net/selection.json') and
                lineage['frozen_historical_teacher'] is False,
                'CMERC did not consume its exact new same-Seed M3Net Difficulty')
        for model in MODELS:
            folder = case/'runs'/model
            verify_orders(folder/'training_orders.jsonl',seed,model,list(lines(folder/'epochs.jsonl')),
                          difficulty,records[model]['optimizer_updates'])
        for path in (case/'INPUT_MANIFEST.json',case/'difficulty.json',case/'difficulty_execution_receipt.json'):
            sources[str(path)] = sha(path)
    return selected,curves,{'execution_lock':lock,'execution_lock_sha256':lock_sha,
                            'smoke_gate_sha256':sha(private/'SMOKE_GATE.json'),
                            'private_receipts_sha256':sources}


def collect(private):
    reference, published_source = phase22_reference()
    historical_case = HISTORICAL/'official/cases/IEMOCAP/weighted_nll'
    canonical = phase22.canonical_metadata(SOURCE_ROOT,'validation')
    train = phase22.canonical_metadata(SOURCE_ROOT,'train')
    manifest = old_report.public_input_manifest(read(historical_case/'INPUT_MANIFEST.json'))
    require(manifest['validation']['metadata']['sha256']==canonical['receipt']['sha256'] and
            manifest['train']['metadata']['sha256']==train['receipt']['sha256'],
            'Canonical metadata differs from historical actual input')
    old_rows, old_curves, old_proof = historical(historical_case, canonical, reference, published_source)
    new_rows, new_curves, new_proof = collect_new(Path(private),canonical,manifest)
    rows = sorted(old_rows+new_rows,key=lambda r:(r['seed'],r['model']))
    curves = sorted(old_curves+new_curves,key=lambda r:(r['seed'],r['model'],r['epoch']))
    summary,pairs = summarize(rows)
    require(len(curves)==800,'Incomplete epoch matrix')
    return {'rows':rows,'curves':curves,'summary':summary,'pairs':pairs,'reference':reference,
            'manifest':{'schema':'xp04_seed_confirmation_validation_v1','seeds':list(SEEDS),
                        'new_runs':8,'reused_runs':2,'new_train_epochs':640,'reused_train_epochs':160,
                        'historical_phase22_sha256':sha(PHASE22_REPORT/'SHA256_MANIFEST.json'),
                        'historical_xp04_public_aggregate':xp04_public_aggregate(),
                        'canonical_metadata':{'train':train['receipt'],'validation':canonical['receipt']},
                        'aggregate_input_manifest':manifest,
                        'historical_1475':old_proof,'new_runs_proof':new_proof,
                        'test_labels_read':False,'test_forward_runs':0}}


def render_report(result):
    rows = result['rows']; summary = result['summary']; pairs = result['pairs']
    out = ['# XP04 五个 Training Seed：IEMOCAP Canonical Validation','',
           '预先固定 42、1475、2024、3407、67137。新增四组 Seed 的 M³Net 与 CMERC 原始 Ranking SUM 各 80 轮，'
           '共 640 个新训练轮。1475 的两个完整训练复用 Phase 2.1/2.2 已签名结果。输入均为自建 D 特征，'
           '修复后的 Canonical known-label 监督、固定学习率 1e-4 与其他 Phase 2.2 超参数保持一致。'
           '同 Seed 的 CMERC 使用其配对 M³Net 的 Validation W-F1 选中权重生成 Train-only Difficulty。','',
           '本轮固定 Validation W-F1 最早最大值选模。全部五 Seed 报告，指标为共享 Validation 646 条已知话语上的描述性结果。','',
           '## 五 Seed 平均与样本标准差','',
           '| 模型 | W-F1 % | Macro-F1 % | Accuracy % | ECE15 % | NLL | 多类 Brier |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        r = next(r for r in summary if r['model']==model)
        fields=[]
        for key in METRICS:
            scale=100 if key in ('weighted_f1','macro_f1','accuracy','ece') else 1
            fields.append(f"{r[key+'_mean']*scale:.4f} ± {r[key+'_sd_ddof1']*scale:.4f}")
        out.append('| '+model+' | '+' | '.join(fields)+' |')
    out += ['','## 逐 Seed 成对比较','',
            '| Seed | 模型 | 最佳 Epoch | W-F1 % | ECE15 % | NLL | 多类 Brier | 平均置信度 % | 错误预测置信度 % |',
            '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        for model in MODELS:
            r=next(r for r in rows if r['seed']==seed and r['model']==model)
            out.append(f"| {seed} | {model} | {r['selected_epoch']} | {r['weighted_f1']*100:.4f} | {r['ece']*100:.4f} | {r['nll']:.4f} | {r['brier_multiclass']:.4f} | {r['mean_confidence']*100:.4f} | {r['incorrect_mean_confidence']*100:.4f} |")
    out += ['','差值为 CMERC 减 M³Net。W-F1 越高越好，ECE15、NLL 和 Brier 越低越好。','',
            '| Seed | ΔW-F1 (pp) | ΔECE15 (pp) | ΔNLL | ΔBrier |',
            '|---:|---:|---:|---:|---:|']
    for r in pairs:
        out.append(f"| {r['seed']} | {r['weighted_f1_delta']*100:+.4f} | {r['ece_delta']*100:+.4f} | {r['nll_delta']:+.4f} | {r['brier_multiclass_delta']:+.4f} |")
    out += ['','## 相对既有六 Seed 的变化','',
            '既有 Phase 2.2 六 Seed 使用相同 Canonical D 划分和原始 SUM 协议。1475 在两组共享。'
            '新 Seed 集合的分数仅用来描述训练随机性的变化，不能将两组视为独立统计样本。','',
            '| Seed 集合 | M³Net W-F1 % | CMERC W-F1 % | M³Net ECE15 % | CMERC ECE15 % | M³Net NLL | CMERC NLL | M³Net Brier | CMERC Brier | CMERC ECE 改善 Seed 数 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    groups = [('Phase 2.2 六 Seed', result['reference']), ('本轮 XP04 五 Seed', rows)]
    for label, group in groups:
        by={(int(r['seed']),r['model']):r for r in group}
        seeds=sorted({seed for seed,_ in by})
        values=[]
        for metric in ('weighted_f1','ece','nll','brier_multiclass'):
            scale=100 if metric in ('weighted_f1','ece') else 1
            values.extend(f"{scale*statistics.fmean(float(by[seed,model][metric]) for seed in seeds):.4f}" for model in MODELS)
        wins=sum(float(by[seed,'cmerc']['ece'])<float(by[seed,'m3net']['ece']) for seed in seeds)
        out.append('| '+label+' | '+' | '.join(values)+f' | {wins}/{len(seeds)} |')
    xp = result['manifest']['historical_xp04_public_aggregate']['models']
    out += ['',f"历史 XP04 官方特征实验在其固定 Test 集上的已发布聚合 ECE15 为 M³Net {xp['m3net']['ece_percent_mean']:.4f}%、"
            f"CMERC {xp['cmerc']['ece_percent_mean']:.4f}%，两者 W-F1 为 {xp['m3net']['weighted_f1_percent_mean']:.4f}% 与 {xp['cmerc']['weighted_f1_percent_mean']:.4f}%。该历史结果对应不同输入、"
            'Training/Validation 划分及训练协议，并且是 Test 评价；本轮仅比较当前 Canonical Validation。','',
            '## 判断','']
    for key in ('weighted_f1','ece','nll','brier_multiclass'):
        delta=statistics.fmean(p[key+'_delta'] for p in pairs)
        wins=sum(p[key+'_cmerc_better'] for p in pairs)
        scale=100 if key in ('weighted_f1','ece') else 1
        unit='pp' if scale==100 else ''
        out.append(f"- {key}：CMERC 相对 M³Net 平均变化 {delta*scale:+.4f}{unit}，{wins}/5 Seed 改善。")
    ece_delta=statistics.fmean(p['ece_delta'] for p in pairs)
    wins=sum(p['ece_cmerc_better'] for p in pairs)
    if ece_delta<0 and wins>=4:
        out.append('本轮五 Seed 在描述性均值及至少四个 Seed 的方向上支持 CMERC 的 ECE15 优势。')
    elif ece_delta<0:
        out.append('本轮五 Seed 的平均 ECE15 支持改善，但逐 Seed 方向仍有差异。')
    else:
        out.append('本轮五 Seed 的平均 ECE15 尚未恢复 CMERC 相对 M³Net 的优势。')
    out += ['', '## 置信度统计与来源核验', '',
            '| 模型 | 平均置信度 % | 置信度−准确率 pp | 错误预测平均置信度 % |',
            '|---|---:|---:|---:|']
    for model in MODELS:
        r=next(r for r in summary if r['model']==model)
        out.append(f"| {model} | {r['mean_confidence_mean']*100:.4f} | {r['confidence_minus_accuracy_mean']*100:+.4f} | {r['incorrect_mean_confidence_mean']*100:.4f} |")
    out += ['', '新增八项真实 Smoke、同 Seed 初始参数签名及全部 80 轮训练对话顺序、同 Seed Difficulty 教师、'
            '来源和 checkpoint SHA、有限损失梯度与已知标签监督、Validation 缓存重新计算指标均通过核验。'
            '历史 1475 与 Phase 2.1/2.2 公布的已签名来源、缓存和指标逐项一致。','',
            '所有新增运行完整保留 80 轮记录及选中指标。历史 1475 非选中 Epoch 的 Brier 缺测，选中值来自签名 Validation 缓存；'
            '本轮新增训练 Brier 逐轮记录。跨物理同型号 GPU 和原 cuDNN/图累加浮点差异仍属于比较限制。'
            '所有新增运行仅使用 Train/Validation。','',
            '逐 Seed、逐轮指标和配对结果见 [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)、'
            '[PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)、[PAIRED_COMPARISON.csv](PAIRED_COMPARISON.csv)。'
            '来源和实际运行收据哈希见 [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)。']
    return '\n'.join(out)+'\n'


def publish(private, output):
    output=Path(output)
    require(not any((output/name).exists() for name in OUTPUTS), 'Preserve existing published results')
    result=collect(private)
    output.mkdir(parents=True,exist_ok=True)
    for name,key in (('PER_SEED_METRICS.csv','rows'),('PER_EPOCH_METRICS.csv','curves'),
                     ('SUMMARY.csv','summary'),('PAIRED_COMPARISON.csv','pairs')):
        write_csv(output/name,result[key])
    (output/'DATA_SOURCE_MANIFEST.json').write_text(json.dumps(result['manifest'],indent=2,allow_nan=False)+'\n')
    (output/'FINAL_REPORT.md').write_text(render_report(result))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=publish(args.private,args.output)
    print(json.dumps({'per_seed':len(result['rows']),'epochs':len(result['curves']),
                      'pairs':len(result['pairs'])}))


if __name__=='__main__':
    main()
