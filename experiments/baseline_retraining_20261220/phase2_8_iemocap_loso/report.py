"""Audit and publish the frozen-feature, downstream IEMOCAP session holdout.

Only Canonical Train/Validation metadata and selected fold Validation caches
are decoded. Per-example data remain local. Checkpoints are streamed for SHA.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np

from baseline_protocol_repair import protocol as phase2
from baseline_protocol_repair import report as previous
from baseline_protocol_repair.provenance import verify_source
from baseline_seed_visual_extension import report as phase22
from downstream_v2.metrics import evaluate
from experiments.baseline_retraining_20261214.phase2_4_training_repair.report import (
    require, read, lines, sha, digest, hash_file, check_replay, number,
)
from experiments.baseline_retraining_20261220.phase2_7_xp_seed_confirmation.report import (
    METRICS, HIGHER, write_csv, phase22_reference, confidence_metrics,
)

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = Path('/data2/yb/paper/lyx-msa/CMERC')
FOLDS = (1, 2, 3, 4)
SEEDS = (20261203, 20261205, 20261207)
MODELS = ('m3net', 'cmerc')

OUTPUTS = (
    'FOLD_COVERAGE.csv', 'PER_SEED_METRICS.csv', 'PER_EPOCH_METRICS.csv',
    'PAIRED_COMPARISON.csv', 'FOLD_SUMMARY.csv', 'POOLED_PER_SEED_METRICS.csv',
    'POOLED_SUMMARY.csv', 'SUMMARY.csv', 'DATA_SOURCE_MANIFEST.json', 'FINAL_REPORT.md',
)
CONFIDENCE = ('mean_confidence', 'confidence_minus_accuracy',
              'correct_mean_confidence', 'incorrect_mean_confidence')


def session(dialogue):
    require(len(dialogue) >= 5 and dialogue.startswith('Ses') and dialogue[3:5].isdigit(),
            'Malformed IEMOCAP Dialogue identity')
    value = int(dialogue[3:5])
    require(value in FOLDS, 'Only Session 1–4 are allowed')
    return value


def reconstruct_fold(train, validation, fold):
    """Independent partition of signed metadata, retaining source traversal.

    Input roles are disjoint, preserve original published Train then Validation
    traversal, and include the unknown context rows.
    """
    require(fold in FOLDS, 'Invalid held-out session')
    pool = [(key, int(label), role)
            for role, metadata in (('train', train), ('validation', validation))
            for key, label in zip(metadata['keys'], metadata['labels'])]
    require(len(pool)==len({row[0] for row in pool}), 'Duplicate pool key')
    train_dialogues = {key[0] for key in train['keys']}
    valid_dialogues = {key[0] for key in validation['keys']}
    require(not train_dialogues & valid_dialogues, 'Original Canonical roles overlap')
    result = {}
    for role in ('train', 'validation'):
        chosen = [r for r in pool if (session(r[0][0]) == fold) == (role == 'validation')]
        require(chosen, 'Empty fold role')
        keys = [row[0] for row in chosen]
        labels = np.array([row[1] for row in chosen], dtype=np.int64)
        known = labels >= 0
        dialogue_ids = list(dict.fromkeys(key[0] for key in keys))
        original_counts = {f'original_canonical_{source}_{suffix}':
                           sum(r[2]==source and (r[1]>=0 or suffix=='rows') for r in chosen)
                           for source in ('train','validation') for suffix in ('rows','known_rows')}
        receipt = {
            'rows': len(labels), 'dialogues': len(dialogue_ids),
            'known_supervised_rows': int(known.sum()),
            'unknown_context_rows': int((~known).sum()), 'unknown_supervised_rows': 0,
            'supervised_label_counts': np.bincount(labels[known], minlength=6).tolist(),
            'ordered_dialogues_sha256': digest(dialogue_ids),
            'ordered_utterances_sha256': digest(keys), **original_counts,
        }
        dialogue_support = {}
        for key, label, _ in chosen:
            counts = dialogue_support.setdefault(key[0], [0,0])
            counts[0] += 1
            counts[1] += label >= 0
        result[role] = {'keys': keys, 'labels': labels, 'known': known,
                        'dialogue_ids': dialogue_ids, 'dialogue_support': dialogue_support,
                        'receipt': receipt}
    require(len(result['train']['keys'])+len(result['validation']['keys'])==len(pool),
            'Fold lost pool utterances')
    require(set(result['train']['dialogue_ids']).isdisjoint(result['validation']['dialogue_ids']),
            'Fold Dialogue overlap')
    return result


def batch_evidence(lengths, order, size=16, capacity=952):
    """Independent audit of the agreed consecutive-block capacity fallback."""
    groups=[]; oversized=0
    for offset in range(0,len(order),size):
        block=order[offset:offset+size]
        oversized+=sum(lengths[i] for i in block)>capacity
        group=[]; n=0
        for i in block:
            require(lengths[i]<=capacity,'A whole Dialogue exceeds graph capacity')
            if group and n+lengths[i]>capacity:
                groups.append(group); group=[]; n=0
            group.append(i); n+=lengths[i]
        if group:
            groups.append(group)
    require([i for g in groups for i in g]==order,'Batch partition changed order')
    return {'batch_count':len(groups),'max_batch_utterances':max(sum(lengths[i] for i in g) for g in groups),
            'oversized_blocks_split':oversized,'batch_groups_sha256':digest(groups)}


def check_fold_manifest(manifest, expected, fold, lock):
    require(manifest['fold']==fold and manifest['canonical_source_input_sha256']==
            lock['reference_input_sha256'], 'Fold input source differs')
    require(digest(manifest)==lock['fold_inputs'][str(fold)], 'Fold manifest SHA changed')
    for role in ('train','validation'):
        require(manifest[role]['role']==role and
                all(manifest[role].get(key)==value for key,value in expected[role]['receipt'].items()),
                'Actual fold key order, supports, or overlap count differs from independent metadata audit')
        lengths=[expected[role]['dialogue_support'][key][0] for key in expected[role]['dialogue_ids']]
        evidence=batch_evidence(lengths,list(range(len(lengths))))
        name='base_train_batch_evidence' if role=='train' else 'validation_batch_evidence'
        require(manifest[name]==evidence,'Full-fold batch partition differs')
    v=expected['validation']['receipt']
    require(manifest['feature_fit_overlap']=={
        'heldout_original_canonical_train_rows':v['original_canonical_train_rows'],
        'heldout_original_canonical_train_known_rows':v['original_canonical_train_known_rows'],
        'scope':'frozen_feature_downstream_only_not_full_session_independent'},
        'Feature fit overlap differs')
    require(manifest['order_policy']=='canonical_train_then_validation_preserving_dialogue_and_utterance_order' and
            manifest['batch_policy']=='original_contiguous_batches_max16_then_greedy_consecutive_split_only_if_over_capacity',
            'Order or batch policy differs from protocol')


def normalize_validation(value, expected):
    """Check actual per-fold counts; replay classification from confusion."""
    result = {k:value[k] for k in METRICS if k!='brier_multiclass'}
    result['brier_multiclass'] = value['brier']
    for key,x in result.items():
        number(x,key,0,2 if key=='brier_multiclass' else (None if key=='nll' else 1))
    receipt = expected['receipt']
    n = receipt['known_supervised_rows']
    require((value['known'],value['canonical_rows'],value['unknown_context_rows'])==
            (n,receipt['rows'],receipt['unknown_context_rows']), 'Fold validation count changed')
    matrix = value['confusion']
    require(len(matrix)==6 and all(len(row)==6 for row in matrix), 'Invalid confusion shape')
    require(all(isinstance(x,int) and x>=0 for row in matrix for x in row), 'Invalid confusion count')
    support = [sum(row) for row in matrix]
    pred = [sum(row[k] for row in matrix) for k in range(6)]
    require(support==receipt['supervised_label_counts'], 'Wrong class supports')
    fs = [2*matrix[k][k]/(support[k]+pred[k]) if support[k]+pred[k] else 0. for k in range(6)]
    derived = {'accuracy':sum(matrix[k][k] for k in range(6))/n,
               'weighted_f1':sum(a*b for a,b in zip(support,fs))/n,
               'macro_f1':sum(fs)/6}
    require(all(math.isclose(result[k],x,rel_tol=0,abs_tol=1e-12) for k,x in derived.items()),
            'Classification metrics disagree with confusion')
    return result


def verify_config(config, seed, model):
    expected = phase2.configuration('IEMOCAP',model,'weighted_nll')
    require(config['seed']==seed, 'Actual training Seed changed')
    require({k:v for k,v in config.items() if k not in ('seed','status','fold')}==
            {k:v for k,v in expected.items() if k not in ('seed','status','fold')},
            'Scientific training configuration changed')


def verify_runtime(path, phase, result, binding, lock, source_lock):
    receipt = read(path)
    require(receipt['phase']==phase and receipt['binding']==binding and
            receipt['result_sha256']==digest(result) and receipt['test_labels_read'] is False and
            receipt['new_execution_code_sha256']==lock['files_sha256'],
            'Runtime receipt differs from execution lock')
    require(receipt['gpu']['uuid']==lock['gpu_by_fold'][str(binding['fold'])] and
            receipt['gpu']['name']=='NVIDIA TITAN Xp','GPU binding changed')
    imports=receipt['runtime_imports']
    modules=imports['project_modules']
    require(imports['test_data_accessed'] is False and imports['project_module_count']==len(modules)>0,
            'Runtime imports incomplete')
    require(all(source_lock['files_sha256'].get(x['path'])==x['sha256'] for x in modules.values()),
            'Runtime module outside source lock')
    return receipt['gpu']['host_index']


def verify_orders(path, fold, seed, model, epochs, difficulty, expected_updates):
    orders = list(lines(path))
    require([r['epoch'] for r in orders]==list(range(1,81)), 'Incomplete training order logs')
    train=difficulty['dialogues']
    ranked=sorted(range(len(train)),key=lambda i:train[i]['difficulty'])
    for e,seen in zip(epochs,orders):
        ratio=min(1.,round(.15*e['epoch'],2)) if model=='cmerc' else 1.
        order=sorted(ranked[:int(ratio*len(train))]) if model=='cmerc' else list(range(len(train)))
        require(seen['fold']==fold and seen['seed']==seed and seen['model']==model and
                seen['train_order_sha256']==digest(order) and seen['course_ratio']==e['course_ratio']==ratio and
                seen['train_dialogues']==e['train_dialogues']==len(order), 'Training order/curriculum mismatch')
        require(e['train_utterances']==sum(train[i]['utterances'] for i in order) and
                e['train_supervised']==sum(train[i]['known'] for i in order),
                'Training membership differs from expected curriculum')
        evidence=batch_evidence([r['utterances'] for r in train],order)
        require(all(seen[k]==v for k,v in evidence.items()) and
                e['optimizer_updates']==evidence['batch_count'],
                'Actual batch capacity partition or optimizer count differs')
    require(sum(e['optimizer_updates'] for e in epochs)==expected_updates,
            'Optimizer update count changed')


def verify_difficulty(case, fold, seed, train, lock, source_lock, m3, binding):
    difficulty=read(case/'difficulty.json')
    require(all(difficulty.get(k)==v for k,v in binding.items()), 'Difficulty binding mismatch')
    receipt=train['receipt']
    require(difficulty['role']=='train' and difficulty['fold']==fold and difficulty['seed']==seed and
            difficulty['model']=='m3net' and difficulty['test_labels_read'] is False and
            difficulty['context_rows']==receipt['rows'] and
            difficulty['known_supervised_rows']==receipt['known_supervised_rows'] and
            difficulty['unknown_supervised_rows']==0 and
            difficulty['m3net_checkpoint_sha256']==m3['checkpoint_sha256'] and
            difficulty['m3net_selection_sha256']==sha(case/'runs/m3net/selection.json'),
            'Difficulty does not come from same-fold same-Seed M3Net')
    rows=difficulty['dialogues']
    require([r['id'] for r in rows]==train['dialogue_ids'] and
            all(math.isfinite(r['difficulty']) and
                [r['utterances'],r['known']]==train['dialogue_support'][r['id']] for r in rows),
            'Difficulty actual dialogue sequence/coverage differs')
    verify_runtime(case/'difficulty_execution_receipt.json','difficulty',difficulty,binding,lock,source_lock)
    return difficulty


def selected_row(fold, seed, model, selection, metrics, epochs, run, gpu):
    result={'fold':fold,'heldout_session':f'Ses{fold:02d}','seed':seed,'model':model,
            'role':'validation','ranking':'SUM' if model=='cmerc' else '',
            'selected_epoch':selection['selected_epoch'],'epochs_completed':80,
            **{key:metrics[key] for key in (*METRICS,*CONFIDENCE,'incorrect_confidence_ge_0_9')},
            'known_rows':metrics['known_rows'],'canonical_rows':metrics['canonical_rows'],
            'optimizer_updates':selection['optimizer_updates'],'elapsed_seconds':selection['elapsed_seconds'],
            'gpu_host_index':gpu,'checkpoint_sha256':selection['checkpoint_sha256'],
            'source_commit':selection['source_commit'],'source_lock_sha256':selection['source_lock_sha256'],
            'input_sha256':selection['input_sha256'],'config_sha256':selection['config_sha256'],
            'selection_sha256':sha(run/'selection.json'),
            'prediction_cache_sha256':sha(run/'validation_predictions.npz'),'test_labels_read':False}
    for key in METRICS:
        valkey='brier' if key=='brier_multiclass' else key
        result['late10_'+key]=statistics.fmean(e['validation'][valkey] for e in epochs[-10:])
    return result


def epoch_rows(fold,seed,model,epochs,selection,expected):
    require([e['epoch'] for e in epochs]==list(range(1,81)), 'Incomplete epoch history')
    return [{'fold':fold,'seed':seed,'model':model,'role':'validation','epoch':e['epoch'],
             'selected_epoch':e['epoch']==selection['selected_epoch'],
             **normalize_validation(e['validation'],expected),
             'classification_validation_loss':e['validation']['classification_batch_mean'],
             **{'train_'+k:e['train'].get(k,'') for k in
                ('classification','rank','modal_contrast','context_contrast','loss')},
             **{k:e[k] for k in ('train_dialogues','train_utterances','train_supervised','optimizer_updates',
                                 'course_ratio','epoch_seconds','peak_gpu_bytes')}} for e in epochs]


def pooled_metrics(fold_arrays, expected_keys):
    """Recompute nonlinear W-F1/ECE from the selected fold predictions."""
    keys=[key for r in fold_arrays for key in r['keys']]
    require(len(keys)==len(set(keys)) and set(keys)==expected_keys, 'Incomplete or duplicate pooled holdout')
    labels=np.concatenate([r['labels'] for r in fold_arrays])
    logp=np.concatenate([r['logp'] for r in fold_arrays]).astype(np.float64)
    known=labels>=0
    prob=np.exp(logp)
    result=evaluate(labels,prob,dataset='IEMOCAP',label_mask=known,log_probabilities=logp)
    c,cal=result['classification'],result['calibration']
    conf=prob[known].max(1)
    correct=prob[known].argmax(1)==labels[known]
    return {'weighted_f1':c['weighted_f1']/100,'macro_f1':c['macro_f1']/100,
            'accuracy':c['accuracy']/100,'ece':cal['ece']/100,'nll':cal['nll'],
            'brier_multiclass':cal['brier_multiclass'],'known_rows':int(known.sum()),
            'canonical_rows':len(labels),'mean_confidence':float(conf.mean()),
            'confidence_minus_accuracy':float(conf.mean()-correct.mean()),
            'correct_mean_confidence':float(conf[correct].mean()),
            'incorrect_mean_confidence':float(conf[~correct].mean())}


def summaries(rows):
    require(len(rows)==24 and {(r['fold'],r['seed'],r['model']) for r in rows}==
            {(f,s,m) for f in FOLDS for s in SEEDS for m in MODELS}, 'Incomplete 24-run grid')
    by={(r['fold'],r['seed'],r['model']):r for r in rows}
    pairs=[]
    for f in FOLDS:
        for s in SEEDS:
            a,b=by[f,s,'m3net'],by[f,s,'cmerc']
            p={'fold':f,'seed':s,'comparison':'CMERC minus M3Net'}
            for key in METRICS:
                delta=b[key]-a[key]
                p[key+'_delta']=delta
                p[key+'_cmerc_better']=delta>0 if key in HIGHER else delta<0
            pairs.append(p)
    def summary_group(group, label):
        out=[]
        for model in MODELS:
            values=[r for r in group if r['model']==model]
            rec={'group':label,'model':model,'runs':len(values)}
            for key in (*METRICS,*CONFIDENCE):
                numbers=[r[key] for r in values]
                require(all(math.isfinite(v) for v in numbers),'Nonfinite metrics')
                rec[key+'_mean']=statistics.fmean(numbers)
                rec[key+'_sd_ddof1']=statistics.stdev(numbers)
            out.append(rec)
        return out
    fold_summary=[]
    for f in FOLDS:
        fold_summary.extend(summary_group([r for r in rows if r['fold']==f],f'Ses{f:02d}'))
    return summary_group(rows,'equal_weight_fold_seed'), fold_summary, pairs


def pooled_summary(rows):
    result=[]
    for model in MODELS:
        group=[r for r in rows if r['model']==model]
        require({r['seed'] for r in group}==set(SEEDS) and len(group)==3, 'Incomplete pooled results')
        out={'model':model,'seeds':3}
        for key in (*METRICS,*CONFIDENCE):
            values=[r[key] for r in group]
            out[key+'_mean']=statistics.fmean(values)
            out[key+'_sd_ddof1']=statistics.stdev(values)
        result.append(out)
    return result


def collect(private):
    from experiments.baseline_retraining_20261220.phase2_8_iemocap_loso import runner
    private=Path(private)
    lock=runner.verify_lock(private)
    lock_sha=sha(private/'EXECUTION_LOCK.json')
    require(tuple(lock['folds'])==FOLDS and tuple(lock['seeds'])==SEEDS and
            tuple(lock['models'])==MODELS and lock['epochs']==80 and lock['test_prohibited'] is True,
            'Wrong training roster')
    source_lock=verify_source(Path(lock['source']))
    require(source_lock['git_commit']==lock['source_commit'] and
            sha(Path(lock['source'])/'SOURCE_LOCK.json')==lock['source_lock_sha256'],
            'Historical source changed')
    smoke_gate=read(private/'SMOKE_GATE.json')
    require(smoke_gate['execution_lock_sha256']==lock_sha and len(smoke_gate['smoke_receipt_sha256'])==24,
            'Incomplete real smoke gate')
    for path,value in smoke_gate['smoke_receipt_sha256'].items():
        hash_file(path,value)
    reference_all, published=phase22_reference()
    reference=[r for r in reference_all if int(r['seed']) in SEEDS]
    require(len(reference)==6,'Missing same-seed Canonical reference')
    original_train=phase22.canonical_metadata(SOURCE_ROOT,'train')
    original_valid=phase22.canonical_metadata(SOURCE_ROOT,'validation')
    reference_input=previous.public_input_manifest(read(Path(lock['reference_case'])/'INPUT_MANIFEST.json'))
    require(digest(reference_input)==lock['reference_input_sha256'] and
            reference_input['train']['metadata']['sha256']==original_train['receipt']['sha256'] and
            reference_input['validation']['metadata']['sha256']==original_valid['receipt']['sha256'],
            'Historical input signature mismatch')
    rows=[]; curves=[]; fold_table=[]; sources={}; fold_manifests={}; batch_totals=[]
    pooled={(s,m):[] for s in SEEDS for m in MODELS}
    init_by_seed={}
    for fold in FOLDS:
        expected=reconstruct_fold(original_train,original_valid,fold)
        for role in ('train','validation'):
            r=expected[role]['receipt']
            fold_table.append({'fold':fold,'role':role,
                **{k:v for k,v in r.items() if k!='supervised_label_counts'},
                **{f'class_{k}_known':value for k,value in enumerate(r['supervised_label_counts'])},
                'original_canonical_train_known_pct':100*r['original_canonical_train_known_rows']/r['known_supervised_rows']})
        for seed in SEEDS:
            case=runner.case_path(private,fold,seed)
            manifest=read(case/'INPUT_MANIFEST.json')
            check_fold_manifest(manifest,expected,fold,lock)
            fold_manifests[str(fold)]={'sha256':digest(manifest),'order_policy':manifest['order_policy'],
                                       'feature_fit_overlap':manifest['feature_fit_overlap'],
                'base_train_batch_evidence':manifest['base_train_batch_evidence'],
                'validation_batch_evidence':manifest['validation_batch_evidence']}
            inputs_sha=digest(manifest)
            records={}; bindings={}
            for model in MODELS:
                run=case/'runs'/model
                record=records[model]=read(run/'selection.json')
                effective=read(run/'effective.json')
                config=effective['config']
                verify_config(config,seed,model)
                require(config==runner.configuration(seed,model),'Configuration differs from lock')
                binding=bindings[model]={'fold':fold,'seed':seed,'model':model,'status':lock['status'],
                    'source_lock_sha256':lock['source_lock_sha256'],'source_commit':lock['source_commit'],
                    'input_sha256':inputs_sha,'config_sha256':digest(config),'test_labels_read':False,
                    'execution_lock_sha256':lock_sha,'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json'),
                    'initial_model_state_sha256':record['initial_model_state_sha256']}
                require(len(binding['initial_model_state_sha256'])==64 and
                        all(record.get(k)==v and effective.get(k)==v for k,v in binding.items()),
                        'Selection/effective binding differs')
                if seed in init_by_seed:
                    require(init_by_seed[seed]==binding['initial_model_state_sha256'],'Same-Seed initialization differs across folds/models')
                else:
                    init_by_seed[seed]=binding['initial_model_state_sha256']
                require(record['dataset']=='IEMOCAP' and record['objective']=='weighted_nll' and
                        record['criterion']=='validation_weighted_f1' and record['epochs_completed']==80 and
                        effective['started_from_baseline_weights'] is False and
                        effective['difficulty']==record['difficulty'],'Wrong selection/initialization protocol')
                for name,key in (('checkpoint_best.pt','checkpoint_sha256'),('checkpoint_last.pt','last_checkpoint_sha256'),
                                 ('effective.json','effective_config_sha256'),('epochs.jsonl','epochs_sha256'),
                                 ('gradient_diagnostics.jsonl','diagnostics_sha256')):
                    hash_file(run/name,record[key])
                smoke_path=case/'smoke'/model/'smoke_receipt.json'
                smoke=read(smoke_path)
                require(all(smoke.get(k)==v for k,v in binding.items()) and smoke['config']==config and
                        all(smoke[k] is True for k in ('finite_backward','restored_adam','restored_rng',
                            'restored_model_exactly','validation_replay_verified')),'Smoke/restore gate failed')
                hash_file(smoke_path,effective['smoke_receipt_sha256'])
                hash_file(smoke_path.parent/'checkpoint_last.pt',smoke['checkpoint_sha256'])
                require(smoke_gate['smoke_receipt_sha256'].get(str(smoke_path))==sha(smoke_path),'Smoke gate changed')
                check_replay(smoke)
                verify_runtime(smoke_path.parent/'execution_receipt.json','smoke',smoke,binding,lock,source_lock)
                gpu=verify_runtime(run/'execution_receipt.json','train',record,binding,lock,source_lock)
                epochs=list(lines(run/'epochs.jsonl'))
                require([r['epoch'] for r in epochs]==list(range(1,81)),'Incomplete epochs')
                best=max(range(80),key=lambda i:epochs[i]['validation']['weighted_f1'])
                require(record['selected_epoch']==best+1 and
                        record['selected_validation_weighted_f1']==epochs[best]['validation']['weighted_f1'],
                        'Earliest max W-F1 selection differs')
                normalize_validation(record['selected_validation'],expected['validation'])
                check_replay(record,epochs[best]['validation'])
                with phase22.scoped_validator(seed,lock['status'],lambda d,m,o:runner.configuration(seed,m)):
                    diag=previous.aggregate_diagnostics(run/'gradient_diagnostics.jsonl','IEMOCAP','weighted_nll',model,epochs)
                counts={d['epoch']:d['supervised_utterances_sum'] for d in diag if d['component']=='classification'}
                require(all(counts[e['epoch']]==e['train_supervised'] for e in epochs),'Actual supervised counts differ')
                metrics, _=confidence_metrics(run/'validation_predictions.npz',expected['validation'],
                                             record['selected_validation'])
                rows.append(selected_row(fold,seed,model,record,metrics,epochs,run,gpu))
                curves.extend(epoch_rows(fold,seed,model,epochs,record,expected['validation']))
                with np.load(run/'validation_predictions.npz',allow_pickle=False) as archive:
                    pooled[seed,model].append({'keys':expected['validation']['keys'],
                        'labels':expected['validation']['labels'],'logp':archive['log_probabilities']})
                for path in (run/'selection.json',run/'effective.json',run/'epochs.jsonl',
                             run/'gradient_diagnostics.jsonl',run/'training_orders.jsonl',
                             run/'execution_receipt.json',run/'validation_predictions.npz',smoke_path,
                             smoke_path.parent/'execution_receipt.json'):
                    sources[str(path)]=sha(path)
            difficulty=verify_difficulty(case,fold,seed,expected['train'],lock,source_lock,records['m3net'],bindings['m3net'])
            require(records['m3net']['difficulty'] is None,'M3Net unexpectedly consumes Difficulty')
            lineage=records['cmerc']['difficulty']
            require(lineage['sha256']==sha(case/'difficulty.json') and
                    lineage['teacher_checkpoint_sha256']==records['m3net']['checkpoint_sha256'] and
                    lineage['source_seed']==seed and lineage['source_fold']==fold and lineage['path']==str(case/'difficulty.json') and
                    lineage['paired_m3net_selection_path']==str(case/'runs/m3net/selection.json') and
                    lineage['frozen_historical_teacher'] is False,'CMERC did not use its paired Difficulty')
            for model in MODELS:
                folder=case/'runs'/model
                verify_orders(folder/'training_orders.jsonl',fold,seed,model,list(lines(folder/'epochs.jsonl')),
                              difficulty,records[model]['optimizer_updates'])
                order_rows=list(lines(folder/'training_orders.jsonl'))
                batch_totals.append({'fold':fold,'seed':seed,'model':model,
                    'oversized_blocks_split':sum(e['oversized_blocks_split'] for e in order_rows),
                    'batch_count':sum(e['batch_count'] for e in order_rows),
                    'max_batch_utterances':max(e['max_batch_utterances'] for e in order_rows)})
            for path in (case/'INPUT_MANIFEST.json',case/'difficulty.json',case/'difficulty_execution_receipt.json'):
                sources[str(path)]=sha(path)
    require(len(curves)==1920,'Incomplete epoch grid')
    all_keys=set(original_train['keys'])|set(original_valid['keys'])
    pooled_rows=[{'seed':s,'model':m,**pooled_metrics(pooled[s,m],all_keys)} for s in SEEDS for m in MODELS]
    summary,fold_summary,pairs=summaries(rows)
    return {'rows':rows,'curves':curves,'fold_table':fold_table,'summary':summary,
            'fold_summary':fold_summary,'pairs':pairs,'pooled':pooled_rows,
            'pooled_summary':pooled_summary(pooled_rows),'reference':reference,
            'manifest':{'schema':'IEMOCAP_frozen_feature_downstream_loso_v1',
                'execution_lock':lock,'execution_lock_sha256':lock_sha,
                'smoke_gate_sha256':sha(private/'SMOKE_GATE.json'),'private_receipts_sha256':sources,
                'original_canonical_metadata':{'train':original_train['receipt'],'validation':original_valid['receipt']},
                'original_input_manifest':reference_input,'fold_manifests':fold_manifests,
                'historical_canonical_publication_sha256':sha(HERE.parents[1]/'baseline_retraining_20261211/phase2_2_seed_and_meld_visual/SHA256_MANIFEST.json'),
                'feature_fit_overlap':'Existing COSMIC fine-tuned and audio scaler fit on original Canonical Train, downstream holdout only',
                'batch_totals':batch_totals,'new_runs':24,'new_train_epochs':1920,'test_labels_read':False,'test_forward_runs':0}}


def render_report(result):
    rows=result['rows']; pairs=result['pairs']
    out=['# IEMOCAP 冻结特征下游 Leave-One-Session-Out 诊断','',
         '四折分别留出 Session 1、2、3、4，其余三个 Session 为下游训练。'
         '每折固定 Seed 20261203、20261205、20261207，M³Net 与 CMERC 原始 Ranking SUM 各训练 80 轮。'
         '全部 24 个模型使用签名自建 D 特征、Phase 2.2 的分类监督和缺失模态规则、固定 Adam LR 1e-4。'
         'CMERC 的 Difficulty 由同折同 Seed 的 M³Net 选中 Checkpoint 在训练 Dialogue 上生成。'
         '选模为每个 heldout Session 的 Validation W-F1 最早最大值。Session 5 保持封存。','',
         '## 覆盖率与上游特征暴露','',
         '本实验采用既有 COSMIC 微调文本、IS10 音频标准化和冻结视觉特征。'
         'COSMIC 已使用原 Canonical Train 的已知标签进行监督训练，并采用原 Canonical Validation 选模。'
         '音频标准化参数也来自原 Canonical Train。以下留出 Session 中曾参与上游训练的比例很大，'
         '因此本结果只能解释冻结特征下游分类网络的跨 Session 泛化和校准变化。'
         '若需评价完全未见说话人的端到端特征与分类 pipeline，必须在每折训练 Session 上重新拟合特征阶段和内部选模。','',
         '| 留出 Session | Train Dialogue/已知话语 | Validation Dialogue/已知话语 | 验证未知上下文 | 原 COSMIC Train 已知话语 | 占本折已知话语 | 原 COSMIC Validation 已知话语 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for f in FOLDS:
        t=next(r for r in result['fold_table'] if r['fold']==f and r['role']=='train')
        v=next(r for r in result['fold_table'] if r['fold']==f and r['role']=='validation')
        out.append(f"| Ses{f:02d} | {t['dialogues']}/{t['known_supervised_rows']} | {v['dialogues']}/{v['known_supervised_rows']} | "
                   f"{v['unknown_context_rows']} | {v['original_canonical_train_known_rows']} | "
                   f"{v['original_canonical_train_known_pct']:.2f}% | {v['original_canonical_validation_known_rows']} |")
    out+=['','四个验证 Session 覆盖原 Canonical Train/Validation 的 120 个 Dialogue 和全部 5810 条上下文，'
             '其中 5758 条已知标签。各折验证成员互斥，所有训练成员为其在 Session 1–4 池中的补集。'
             '保留合并的原 Canonical Train 后 Validation 的发布顺序，再按 Session 成员过滤。','',
           '## 按折三 Seed 平均结果','',
           'W-F1、Macro-F1、Accuracy、ECE15 为百分数，NLL 和多类别 Brier 为原尺度。'
           '± 表示三个 Seed 的样本标准差。','',
           '| Fold | 模型 | W-F1 % | Macro-F1 % | Accuracy % | ECE15 % | NLL | Brier |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    def metric_cells(r):
        fields=[]
        for k in METRICS:
            scale=100 if k in HIGHER or k=='ece' else 1
            fields.append(f"{scale*r[k+'_mean']:.3f} ± {scale*r[k+'_sd_ddof1']:.3f}")
        return ' | '.join(fields)
    for r in result['fold_summary']:
        out.append(f"| {r['group']} | {r['model']} | {metric_cells(r)} |")
    out+=['','## 同折、同 Seed 配对差异','',
          '差值为 CMERC 减 M³Net。W-F1 正值和 ECE15、NLL、Brier 负值代表改善。','',
          '| Fold | Seed | M³Net W-F1 | CMERC W-F1 | ΔW-F1 (pp) | M³Net ECE15 | CMERC ECE15 | ΔECE15 (pp) | ΔNLL | ΔBrier |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    by={(r['fold'],r['seed'],r['model']):r for r in rows}
    for p in pairs:
        f,s=p['fold'],p['seed']; a,b=by[f,s,'m3net'],by[f,s,'cmerc']
        out.append(f"| Ses{f:02d} | {s} | {a['weighted_f1']*100:.3f} | {b['weighted_f1']*100:.3f} | "
                   f"{p['weighted_f1_delta']*100:+.3f} | {a['ece']*100:.3f} | {b['ece']*100:.3f} | "
                   f"{p['ece_delta']*100:+.3f} | {p['nll_delta']:+.4f} | {p['brier_multiclass_delta']:+.4f} |")
    out+=['','## 汇总及 Canonical 参照','',
          '等权摘要先汇总四个 Session 与三个 Seed 的 12 个运行结果。'
          'Pooled 摘要对每个 Seed 分别拼接四折已选 Checkpoint 的互斥 Validation 预测，'
          '在全部已知话语上重算 W-F1 和 ECE15 等非线性指标后，再汇总三个 Seed。'
          '四个模型分别在其验证 Session 上按 W-F1 选中，Pooled 也有相同的 Validation 选模影响。'
          '各 Seed 和 Session 共享或重叠训练池，均值与标准差只作描述。','',
          '| 评价范围 | 模型 | W-F1 % | Macro-F1 % | Accuracy % | ECE15 % | NLL | Brier |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in result['summary']:
        out.append(f"| 等权 12 runs | {r['model']} | {metric_cells(r)} |")
    for r in result['pooled_summary']:
        out.append(f"| Pooled 3 Seed | {r['model']} | {metric_cells(r)} |")
    for model in MODELS:
        group=[r for r in result['reference'] if r['model']==model]
        metrics={}
        for k in METRICS:
            values=[float(r[k]) for r in group]
            metrics[k+'_mean']=statistics.fmean(values)
            metrics[k+'_sd_ddof1']=statistics.stdev(values)
        out.append(f"| Canonical 历史 3 Seed | {model} | {metric_cells(metrics)} |")
    out+=['','Canonical 历史记录为同三个 Seed、Phase 2.2 自建 D 和原始 SUM，但训练成员、验证成员及批次构成均不同；'
          '与跨 Session 结果作背景比较。','',
          'Pooled 逐 Seed 配对（四折互斥 Validation 预测重算）','',
          '| Seed | ΔW-F1 (pp) | ΔECE15 (pp) | ΔNLL | ΔBrier |',
          '|---:|---:|---:|---:|---:|']
    pooled_by={(r['seed'],r['model']):r for r in result['pooled']}
    for seed in SEEDS:
        a,b=pooled_by[seed,'m3net'],pooled_by[seed,'cmerc']
        out.append(f"| {seed} | {(b['weighted_f1']-a['weighted_f1'])*100:+.3f} | "
                   f"{(b['ece']-a['ece'])*100:+.3f} | {b['nll']-a['nll']:+.4f} | "
                   f"{b['brier_multiclass']-a['brier_multiclass']:+.4f} |")
    out+=['','## 校准优势与稳定性判断','']
    delta=statistics.fmean(p['ece_delta'] for p in pairs)
    wins=sum(p['ece_cmerc_better'] for p in pairs)
    fold_delta={f:statistics.fmean(p['ece_delta'] for p in pairs if p['fold']==f) for f in FOLDS}
    fold_wins=sum(d<0 for d in fold_delta.values())
    out.append(f'- 等权平均 CMERC−M³Net ECE15 为 {delta*100:+.3f} 个百分点。逐折同 Seed 改善 {wins}/12，按每折三 Seed 均值改善 {fold_wins}/4 折。')
    out.append('- 各折平均 ECE15 差值依次为 '+ '、'.join(f'Ses{f:02d} {d*100:+.3f}' for f,d in fold_delta.items())+' 个百分点。')
    for key in ('weighted_f1','nll','brier_multiclass'):
        avg=statistics.fmean(p[key+'_delta'] for p in pairs)
        improved=sum(p[key+'_cmerc_better'] for p in pairs)
        scale=100 if key=='weighted_f1' else 1
        out.append(f'- {key} 平均差 {avg*scale:+.4f}'+(' pp' if scale==100 else '')+f'，改善 {improved}/12。')
    pooled_ece=[pooled_by[s,'cmerc']['ece']-pooled_by[s,'m3net']['ece'] for s in SEEDS]
    out.append(f"- Pooled 每 Seed 重算的 ECE15 平均差 {statistics.fmean(pooled_ece)*100:+.3f} 个百分点，"
               f"改善 {sum(d<0 for d in pooled_ece)}/3 Seed。")
    if delta<0 and fold_wins>len(FOLDS)/2 and wins>len(pairs)/2:
        out.append('在本轮冻结特征下游诊断中，CMERC 校准优势在多数 Session 与 Seed 方向一致。')
    elif delta<0:
        out.append('本轮平均 ECE15 改善，但仍有明显的 Session 或 Seed 依赖。')
    else:
        out.append('本轮冻结特征跨 Session 诊断的平均 ECE15 未恢复 CMERC 优势。')
    out+=['','## 置信度行为','',
          '| 模型 | 平均置信度 % | 置信度−准确率 pp | 错误预测置信度 % |',
          '|---|---:|---:|---:|']
    for r in result['summary']:
        out.append(f"| {r['model']} | {100*r['mean_confidence_mean']:.3f} | {100*r['confidence_minus_accuracy_mean']:+.3f} | "
                   f"{100*r['incorrect_mean_confidence_mean']:.3f} |")
    out+=['','## 选择轮与训练末段','',
          '以下分折均值是三个 Seed 的最早最佳验证 W-F1 Checkpoint 和第 71–80 轮各自均值。'
          '末段指标用于观察训练后期置信度表现，不能据此改写预先固定的选模规则。','',
          '| Fold | 模型 | 选中平均 Epoch | 选中 W-F1 % | 末十轮 W-F1 % | 选中 ECE15 % | 末十轮 ECE15 % | 末十轮 NLL |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for fold in FOLDS:
        for model in MODELS:
            group=[r for r in rows if r['fold']==fold and r['model']==model]
            mean=lambda key:statistics.fmean(r[key] for r in group)
            out.append(f"| Ses{fold:02d} | {model} | {mean('selected_epoch'):.1f} | "
                       f"{100*mean('weighted_f1'):.3f} | {100*mean('late10_weighted_f1'):.3f} | "
                       f"{100*mean('ece'):.3f} | {100*mean('late10_ece'):.3f} | {mean('late10_nll'):.4f} |")
    batches=result['manifest']['batch_totals']
    count=sum(r['oversized_blocks_split'] for r in batches)
    total=sum(r['batch_count'] for r in batches)
    out+=['','## 执行核验与限制','',
          f'全部 24 项真实 Smoke、初始化、同折同 Seed Difficulty、实际训练成员及顺序、完整 80 轮和选中 Checkpoint、'
          f'已知标签监督、指标独立重算均核验通过。训练日志记录共 {total} 个批次，'
          f'{count} 个原始 16 Dialogue 批次发生预算内连续拆分；每个模型、每轮训练均按独立重算的折内顺序验证。'
          f'最大实际批次话语数为 {max(r["max_batch_utterances"] for r in batches)}。'
          '训练/验证容量规则保持既有图操作约束，模型权重与数据私有存储。'
          '同机四张 TITAN Xp 分配到各折，保留原 cuDNN 与图累加路径。'
          '重建特征的上游暴露、验证集用于选模和不同 Fold 的分类支持是解释限制。','',
          '逐折覆盖、完整选中指标、逐 Epoch 轨迹和配对统计见以下文件。'
          '来源与实际运行收据哈希见 [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)。','',
          '- [FOLD_COVERAGE.csv](FOLD_COVERAGE.csv)', '- [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)',
          '- [PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)', '- [PAIRED_COMPARISON.csv](PAIRED_COMPARISON.csv)',
          '- [FOLD_SUMMARY.csv](FOLD_SUMMARY.csv)', '- [POOLED_PER_SEED_METRICS.csv](POOLED_PER_SEED_METRICS.csv)',
          '- [POOLED_SUMMARY.csv](POOLED_SUMMARY.csv)', '- [SUMMARY.csv](SUMMARY.csv)']
    return '\n'.join(out)+'\n'


def publish(private,output):
    output=Path(output)
    require(not any((output/name).exists() for name in OUTPUTS),'Preserve prior publication')
    result=collect(private)
    output.mkdir(parents=True,exist_ok=True)
    for name,key in (('FOLD_COVERAGE.csv','fold_table'),('PER_SEED_METRICS.csv','rows'),
                     ('PER_EPOCH_METRICS.csv','curves'),('PAIRED_COMPARISON.csv','pairs'),
                     ('FOLD_SUMMARY.csv','fold_summary'),('POOLED_PER_SEED_METRICS.csv','pooled'),
                     ('POOLED_SUMMARY.csv','pooled_summary'),('SUMMARY.csv','summary')):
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
    print(json.dumps({'runs':len(result['rows']),'epochs':len(result['curves']),
                      'pairs':len(result['pairs']),'pooled':len(result['pooled'])}))


if __name__=='__main__':
    main()
