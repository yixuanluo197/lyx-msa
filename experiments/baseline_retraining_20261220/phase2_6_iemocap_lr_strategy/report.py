"""Verify and summarize the signed IEMOCAP LR runs without held-out data access."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from baseline_protocol_repair import report as baseline_report
from baseline_protocol_repair.provenance import verify_source
from experiments.baseline_retraining_20261214.phase2_4_training_repair.report import (
    require, read, lines, sha, digest, number, hash_file, normalize_validation,
    check_replay, csv_write, METRICS, HIGHER,
)
from experiments.baseline_retraining_20261214.phase2_4_training_repair import pilot as phase24_pilot
from experiments.baseline_retraining_20261214.phase2_5_iemocap_ranking_confirmation import report as phase25

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PHASE24 = BASE/'experiments/baseline_retraining_20261214/phase2_4_training_repair'
PHASE25 = BASE/'experiments/baseline_retraining_20261214/phase2_5_iemocap_ranking_confirmation'
PRIVATE24 = BASE.parent/'.lyx-baseline-phase2_4-runs-20261214'
PRIVATE25 = BASE.parent/'.lyx-baseline-phase2_5-runs-20261219'
SEEDS = (20261203, 20261205, 20261207)
EPOCHS = 80
A_CANDIDATES = {'m3net_frozen': 'm3net_control', 'cmerc_rank_mean': 'cmerc_rank_mean',
                'cmerc_control': 'cmerc_sum_historical'}
FIXED = {
    'dataset':'IEMOCAP','objective':'weighted_nll','arm':'D','optimizer':'Adam','lr':1e-4,
    'weight_decay':3e-5,'batch_size':16,'precision':'float32','epochs':80,'dropout':.5,
    'base_model':'GRU','course_ratio':.15,'rank_weight':.005,'mscl_weight':.05,
    'cscl_weight':.05,'supervision':'canonical_known_labels_all_objectives',
    'ordering':'historical_published_source_order','epoch_reseed':True,
    'selection':'validation_weighted_f1','tie_break':'earliest_epoch',
    'baseline_initialization':'independent','test_labels_read':False,
}


def public_table(directory, filename):
    manifest = read(directory/'SHA256_MANIFEST.json')
    path = directory/filename
    hash_file(path, manifest['sha256'][filename])
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def initial_m3_reference(seed, old_config, historical, public24, lock24):
    """The 10-epoch same-source replay signed initial M3 state; 2.2 did not."""
    ref = public24[seed]
    path = phase24_pilot.case_path(PRIVATE24, seed, 'm3net_control')/'runs/m3net'
    e = read(path/'effective.json')
    s = read(path/'selection.json')
    hash_file(path/'selection.json', ref['selection_sha256'])
    hash_file(path/'effective.json', s['effective_config_sha256'])
    hash_file(path/'epochs.jsonl', s['epochs_sha256'])
    require(e['config']=={**old_config,'epochs':10,'status':phase24_pilot.STATUS},
            'M3 initialization reference has differing fixed configuration')
    require(e['config_sha256']==ref['config_sha256']==digest(e['config'])
            and e['source_commit']==historical['source_commit']
            and e['source_lock_sha256']==historical['source_lock_sha256']==s['source_lock_sha256']
            and e['input_sha256']==ref['input_sha256']==s['input_sha256']
            and e['execution_lock_sha256']==ref['execution_lock_sha256']==sha(PRIVATE24/'EXECUTION_LOCK.json')
            and e['initial_model_state_sha256']==s['initial_model_state_sha256']==ref['initial_model_state_sha256']
            and e['started_from_baseline_weights'] is False, 'M3 initialization reference signing mismatch')
    receipt = read(path/'execution_receipt.json')
    require(receipt['phase']=='train' and receipt['result_sha256']==digest(s)
            and receipt['new_execution_code_sha256']==lock24['new_files_sha256']
            and receipt['binding']['initial_model_state_sha256']==e['initial_model_state_sha256']
            and receipt['test_labels_read'] is False,'M3 initialization receipt mismatch')
    orders=list(lines(path/'training_orders.jsonl'))
    require([r['epoch'] for r in orders]==list(range(1,11))
            and all(r['train_order_sha256']==digest(list(range(108))) and r['train_dialogues']==108
                    and r['course_ratio']==1.0 for r in orders),'M3 replay order differs')
    return {'initial_model_state_sha256':e['initial_model_state_sha256'],
            'source':'phase2_4_signed_10_epoch_m3net_control_replay',
            'selection_sha256':sha(path/'selection.json'),
            'execution_receipt_sha256':sha(path/'execution_receipt.json'),
            'order_log_sha256':sha(path/'training_orders.jsonl')}


def audit_a():
    """Recompute previous aggregation and compare its published signed records."""
    previous = phase25.collect(PRIVATE25)
    published = public_table(PHASE25,'PER_SEED_METRICS.csv')
    reference = {(int(r['seed']),r['candidate']):r for r in published}
    require(len(reference)==len(published)==9,'Historical matrix incomplete')
    for row in previous['results']:
        key = row['seed'],row['candidate']
        require(set(row)==set(reference[key]) and all(str(v)==reference[key][k] for k,v in row.items()),
                f'Published Phase 2.5 aggregate differs for {key}')
    lock25 = phase25.read(PRIVATE25/'EXECUTION_LOCK.json')
    lock24 = phase24_pilot.verify_lock(PRIVATE24)
    require(lock25['history']==lock24['history'],'Historical source/teacher locks differ')
    hash_file(PRIVATE24/'EXECUTION_LOCK.json',read(PHASE24/'SHA256_MANIFEST.json')['execution_lock_sha256'])
    hash_file(PRIVATE25/'EXECUTION_LOCK.json',read(PHASE25/'SHA256_MANIFEST.json')['execution_lock_sha256'])
    public24 = {int(r['seed']):r for r in public_table(PHASE24,'PER_SEED_METRICS.csv')
                if r['candidate']=='m3net_control' and int(r['seed']) in SEEDS}
    require(set(public24)==set(SEEDS),'Historical M3 initialization replay incomplete')
    rows = {}
    for seed in SEEDS:
        history = lock25['history'][str(seed)]
        old = Path(history['case'])
        m3 = read(old/'runs/m3net/effective.json')
        mean_run = phase25.case_path(PRIVATE25,seed,'cmerc_rank_mean')/'runs/cmerc'
        mean = read(mean_run/'effective.json')
        for model,effective in [('m3net',m3),('cmerc',mean)]:
            cfg = effective['config']
            require(all(cfg.get(k)==v for k,v in FIXED.items()) and cfg['model']==model
                    and cfg['seed']==seed and effective['started_from_baseline_weights'] is False
                    and not any(k in cfg for k in ('lr_strategy','scheduler','T_max','eta_min')),
                    f'Historical A configuration differs for {seed}/{model}')
        require({k:v for k,v in m3['config'].items() if k not in ('model','status')}==
                {k:v for k,v in mean['config'].items() if k not in ('model','status')},
                'Historical non-Ranking training configurations differ')
        require(mean['profile']=='rank_mean' and m3['difficulty'] is None
                and mean['difficulty']['sha256']==sha(old/'difficulty.json')
                and mean['difficulty']['teacher_checkpoint_sha256']==sha(old/'runs/m3net/checkpoint_best.pt'),
                'Historical Difficulty or Ranking policy differs')
        m3_init = initial_m3_reference(seed,m3['config'],history,public24,lock24)
        rows[str(seed)] = {
            'source_lock_sha256':history['source_lock_sha256'],
            'input_sha256':m3['input_sha256'],
            'difficulty_sha256':sha(old/'difficulty.json'),
            'm3net_selected_checkpoint_sha256':sha(old/'runs/m3net/checkpoint_best.pt'),
            'm3net_initialization':m3_init,
            'cmerc_initialization':{'initial_model_state_sha256':mean['initial_model_state_sha256'],
                                    'source':'phase2_5_80_epoch_rank_mean'},
            'cmerc_training_order_sha256_by_epoch':[r['train_order_sha256'] for r in lines(mean_run/'training_orders.jsonl')],
            'm3net_expected_order_sha256_by_epoch':[digest(list(range(108)))]*EPOCHS,
            'effective_configs':{'m3net':m3['config'],'cmerc':mean['config']},
        }
    audit = {
        'schema':'phase2_6_A_reference_audit_v1','status':'PASSED',
        'base_commit':'0003c6c2a7262598c8d346a02b75511373b268f8',
        'historical_results_recomputed':9,'reused_A_runs':6,'historical_SUM_runs':3,
        'phase2_5_execution_lock_sha256':sha(PRIVATE25/'EXECUTION_LOCK.json'),
        'phase2_4_execution_lock_sha256':sha(PRIVATE24/'EXECUTION_LOCK.json'),
        'phase2_5_public_manifest_sha256':sha(PHASE25/'SHA256_MANIFEST.json'),
        'phase2_4_public_manifest_sha256':sha(PHASE24/'SHA256_MANIFEST.json'),
        'phase2_2_public_manifest_sha256':previous['source_manifest']['phase2_2_manifest_sha256'],
        'per_seed':rows,
        'historical_m3net_initial_state_limitation':'Phase 2.2 lacks a direct initial state digest; Phase 2.4 replay same seed/source/config except budget/status is signed.',
        'historical_m3net_brier_limitation':'Historical per-epoch Brier absent; selected Brier verified from Phase 2.2 signed record.',
        'fixed_lr_evidence':'Historical signed runner initializes Adam from lr=1e-4 and has no scheduler update.',
        'test_labels_read':False,'test_forward_runs':0,
    }
    return audit, previous


def publish_audit(output):
    target=Path(output)/'A_REFERENCE_AUDIT.json'
    require(not target.exists(),'Preserve historical A launch audit')
    audit,_=audit_a()
    target.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    return audit


NEW_CANDIDATES = {
    'm3net_fixed_2e4':('m3net','fixed_2e4'), 'm3net_cosine':('m3net','cosine'),
    'cmerc_fixed_2e4':('cmerc','fixed_2e4'), 'cmerc_cosine':('cmerc','cosine'),
}
PROFILES = {
    'm3net_control':('m3net','fixed_1e4'),
    'cmerc_rank_mean':('cmerc','fixed_1e4'),
    **NEW_CANDIDATES,
    'cmerc_sum_historical':('cmerc','historical_sum_fixed_1e4'),
}
DISPLAY = {
    'm3net_control':'M³Net A 1e-4',
    'm3net_fixed_2e4':'M³Net B 2e-4',
    'm3net_cosine':'M³Net C Cosine',
    'cmerc_rank_mean':'CMERC MEAN A 1e-4',
    'cmerc_fixed_2e4':'CMERC MEAN B 2e-4',
    'cmerc_cosine':'CMERC MEAN C Cosine',
    'cmerc_sum_historical':'CMERC SUM 历史 1e-4',
}
OUTPUTS = (
    'PER_SEED_METRICS.csv','PER_EPOCH_METRICS.csv','PAIRED_COMPARISON.csv',
    'COMPARISON_SUMMARY.csv','DATA_SOURCE_MANIFEST.json','FINAL_REPORT.md',
)


def lr_at(strategy, completed_epochs):
    """The Adam step in epoch e uses t=e-1; next_lr is at t=e."""
    require(isinstance(completed_epochs,int) and 0<=completed_epochs<=EPOCHS,
            'Invalid schedule position')
    if strategy in ('fixed_1e4','historical_sum_fixed_1e4'):
        return 1e-4
    if strategy=='fixed_2e4':
        return 2e-4
    require(strategy=='cosine','Unsupported LR strategy')
    return 1e-6 + (2e-4-1e-6)*(1+math.cos(math.pi*completed_epochs/EPOCHS))/2


def verify_lr(epochs,strategy):
    require([e['epoch'] for e in epochs]==list(range(1,EPOCHS+1)),'Incomplete 80-epoch LR curve')
    for e in epochs:
        for key,t in [('lr',e['epoch']-1),('next_lr',e['epoch'])]:
            value=number(e[key],key,0)
            require(math.isclose(value,lr_at(strategy,t),rel_tol=1e-10,abs_tol=1e-14),
                    f'Actual LR differs from frozen {strategy} at epoch {e["epoch"]}/{key}')
    require(math.isclose(epochs[-1]['next_lr'],lr_at(strategy,EPOCHS),rel_tol=1e-10,abs_tol=1e-14),
            'Final schedule endpoint differs')


def epoch_row(seed,candidate,epoch,metrics,selected,historical=False):
    model,strategy=PROFILES[candidate]
    train=epoch['train']
    expected_terms={'classification','loss'} if model=='m3net' else {'classification','rank','modal_contrast','context_contrast','loss'}
    require(set(train)==expected_terms,'Per-epoch objective record incomplete')
    for name,value in train.items():number(value,name)
    total=(train['classification']+.005*train.get('rank',0)+.05*train.get('modal_contrast',0)
           +.05*train.get('context_contrast',0))
    require(math.isclose(train['loss'],total,rel_tol=3e-6,abs_tol=1e-6),'Per-epoch total training loss mismatch')
    return {
        'dataset':'IEMOCAP','seed':seed,'candidate':candidate,'model':model,
        'lr_strategy':strategy,'ranking':'none' if model=='m3net' else
            ('sum' if candidate=='cmerc_sum_historical' else 'mean'),
        'epoch':epoch['epoch'],'selected':selected,
        'lr':lr_at(strategy,epoch['epoch']-1) if historical else epoch['lr'],
        'next_lr':lr_at(strategy,epoch['epoch']) if historical else epoch['next_lr'],
        'lr_evidence':'verified_fixed_historical_configuration' if historical else 'runtime_epoch_log',
        **metrics,
        'brier_evidence':'unavailable_historical_epoch' if metrics['brier_multiclass']=='' else
            ('historical_checkpoint_only' if historical and model=='m3net' else 'validation_epoch_log'),
        'validation_classification_batch_mean':number(epoch['validation']['classification_batch_mean'],
                                                       'Validation classification loss',0),
        **{'train_'+k:train.get(k,'') for k in ('classification','rank','modal_contrast','context_contrast','loss')},
        **{k:epoch[k] for k in ('train_dialogues','train_utterances','train_supervised','course_ratio',
                              'optimizer_updates','epoch_seconds','peak_gpu_bytes','peak_gpu_reserved_bytes')},
        'status':'REUSED_HISTORICAL_VALIDATION' if historical else 'NEW_VALIDATION_ONLY_RUN',
    }


def selected_row(seed,candidate,selection,curves,metrics,hashes,historical=False):
    model,strategy=PROFILES[candidate]
    best=selection['selected_epoch']
    row = {
        'dataset':'IEMOCAP','seed':seed,'candidate':candidate,'model':model,
        'lr_strategy':strategy,'ranking':curves[0]['ranking'],
        'epochs_completed':EPOCHS,'selected_epoch':best,
        'selected_epoch_lr':curves[best-1]['lr'],
        'optimizer_updates':selection['optimizer_updates'],'canonical_rows':647,
        'known_rows':646,'unknown_context_rows':1, **metrics, **hashes,
        'validation_classification_batch_mean':curves[best-1]['validation_classification_batch_mean'],
        'selected_epoch_train_loss':curves[best-1]['train_loss'],
        'selected_epoch_train_classification':curves[best-1]['train_classification'],
        'elapsed_seconds':selection['elapsed_seconds'],
        'max_peak_gpu_bytes':max(r['peak_gpu_bytes'] for r in curves),
        'test_labels_read':False,
        'status':'REUSED_HISTORICAL_VALIDATION' if historical else 'NEW_VALIDATION_ONLY_RUN',
    }
    for name in (*METRICS,'validation_classification_batch_mean','train_loss','train_classification'):
        row['last_epoch_'+name]=curves[-1][name]
        tail=[r[name] for r in curves[-10:]]
        row['late_epochs_71_80_'+name+'_mean']=statistics.fmean(tail) if all(isinstance(v,(int,float)) for v in tail) else ''
    row['late_wf1_minus_best']=row['late_epochs_71_80_weighted_f1_mean']-row['weighted_f1']
    return row


def collect_historical(audit,previous):
    rows=[];curves=[]
    lookup={(r['seed'],r['candidate']):r for r in previous['results']}
    for seed in SEEDS:
        observed=audit['per_seed'][str(seed)]
        old=phase25.read(PRIVATE25/'EXECUTION_LOCK.json')['history'][str(seed)]
        for old_name,candidate in A_CANDIDATES.items():
            model,_=PROFILES[candidate]
            historical=lookup[seed,old_name]
            if model=='m3net':
                path=Path(old['case'])/'runs/m3net'
            else:
                path=phase25.case_path(PRIVATE25,seed,old_name)/'runs/cmerc'
            selection=read(path/'selection.json')
            epochs=list(lines(path/'epochs.jsonl'))
            values=phase25.epoch_values(epochs,brier_required=model=='cmerc')
            selected=selection['selected_epoch']
            require(selected==historical['selected_epoch'],'Historical selection changed after audit')
            metrics={k:historical[k] for k in METRICS}
            # Signed selected checkpoint Brier is available, even where historical
            # per-epoch Brier is absent. Do not impute the other 79 missing entries.
            values[selected-1]=metrics
            series=[epoch_row(seed,candidate,e,v,i==selected-1,True)
                    for i,(e,v) in enumerate(zip(epochs,values))]
            evidence=observed[f'{model}_initialization']
            hashes={k:historical[k] for k in ('input_sha256','source_lock_sha256','config_sha256',
                                             'selection_sha256','checkpoint_sha256','execution_lock_sha256')}
            hashes.update(initial_model_state_sha256=evidence['initial_model_state_sha256'],
                          initial_model_state_evidence=evidence['source'],gpu_host_index=0)
            rows.append(selected_row(seed,candidate,selection,series,metrics,hashes,True))
            curves.extend(series)
    return rows,curves


def compare_new_config(config, historical, model, strategy):
    expected = {**historical, 'model':model,'epochs':80,'status':'VALIDATION_ONLY_LR_STRATEGY',
                'lr':2e-4,'lr_strategy':strategy,
                'eta_min':1e-6 if strategy=='cosine' else None,
                'T_max':80 if strategy=='cosine' else None}
    require(config==expected,'New run configuration differs outside LR strategy')
    return expected


def verify_orders(path, seed, candidate, epochs, reference):
    rows=list(lines(path))
    expected=reference['m3net_expected_order_sha256_by_epoch'] if candidate.startswith('m3net') else reference['cmerc_training_order_sha256_by_epoch']
    require([r['epoch'] for r in rows]==list(range(1,EPOCHS+1)),'Incomplete new training order log')
    require(len(expected)==len(rows) and [r['train_order_sha256'] for r in rows]==expected,
            'New training order differs from historical same-Seed protocol')
    for row,epoch in zip(rows,epochs):
        require(row['seed']==seed and row['candidate']==candidate and row['shared_curriculum'] is False
                and row['train_dialogues']==epoch['train_dialogues'] and row['course_ratio']==epoch['course_ratio'],
                'New ordering metadata mismatch')


def audit_batch_diagnostics(path, seed,model,epochs):
    """Verify recorded finite diagnostics and Ranking denominator without exporting raw logs."""
    counts={}
    rank_count=0
    known_by_epoch={e['epoch']:0 for e in epochs}
    wanted=('classification','loss') if model=='m3net' else ('classification','rank','modal_contrast','context_contrast','loss')
    for row in lines(path):
        require(row['dataset']=='IEMOCAP' and row['seed']==seed and row['model']==model
                and row['phase']=='train' and row['component'] in wanted
                and row['status']=='VALIDATION_ONLY_LR_STRATEGY'
                and row['loss_finite'] is True and row['gradient_finite'] is True,
                'New diagnostic scope or finite evidence mismatch')
        key=row['epoch'],row['batch'],row['component']
        require(key not in counts,'Duplicate training diagnostic')
        counts[key]=1
        scale={'rank':.005,'modal_contrast':.05,'context_contrast':.05}.get(row['component'],1.)
        require(row['scale']==scale,'Auxiliary weight changed')
        for name in ('raw_loss','scaled_loss','raw_gradient_l2','scaled_gradient_l2'):
            number(row[name],name,0 if 'gradient' in name else None)
        require(math.isclose(row['raw_loss']*scale,row['scaled_loss'],rel_tol=1e-9,abs_tol=1e-12)
                and math.isclose(row['raw_gradient_l2']*abs(scale),row['scaled_gradient_l2'],rel_tol=1e-9,abs_tol=1e-12),
                'Inconsistent scaled objective evidence')
        require(row['supervised_utterances']+row['canonical_unknown_real_utterances']==row['real_utterances']
                and row['positive_support']+row['negative_support']==row['eligible_samples'],
                'Inconsistent Canonical per-batch support')
        if row['component']=='classification':
            require(row['eligible_samples']==row['supervised_utterances'],'Unknown context entered classification')
            known_by_epoch[row['epoch']]+=row['supervised_utterances']
        require(all(v['canonical_unknown_eligible']==0 for v in row['view_support'].values()),
                'Unknown utterances entered auxiliary supervision')
        if row['component']=='rank':
            pairs=row['rank_eligible_pairs']
            require(pairs==row['eligible_samples'] and pairs==sum(v['eligible'] for v in row['view_support'].values())
                    and row['rank_multiplier']==(1/pairs if pairs else 0.)
                    and math.isclose(row['original_raw_rank_loss']*row['rank_multiplier'],row['raw_loss'],
                                     rel_tol=3e-6,abs_tol=1e-6),'Ranking mean denominator changed')
            rank_count+=1
    require(set(counts)=={(e['epoch'],b,k) for e in epochs
                          for b in range(1,e['optimizer_updates']+1) for k in wanted},
            'Incomplete per-batch diagnostic records')
    require(all(known_by_epoch[e['epoch']]==e['train_supervised'] for e in epochs),
            'Classification diagnostic support differs from per-epoch count')
    return {'diagnostic_rows':len(counts),'rank_mean_batches':rank_count}


def verify_runtime_receipt(path, phase, result, expected, lock, seed, source_lock):
    receipt=read(path)
    require(receipt['phase']==phase and receipt['binding']==expected
            and receipt['test_labels_read'] is False and receipt['result_sha256']==digest(result)
            and receipt['new_execution_code_sha256']==lock['new_files_sha256'],
            'Runtime result receipt mismatch')
    gpu=receipt['gpu']
    require(gpu['uuid']==lock['gpu_by_seed'][str(seed)] and gpu['name']=='NVIDIA TITAN Xp'
            and gpu['host_index']==SEEDS.index(seed),
            'GPU device differs from signed Seed assignment')
    imports=receipt['runtime_imports']
    require(imports['test_data_accessed'] is False and
            imports['project_module_count']==len(imports['project_modules'])>0,
            'Runtime provenance missing')
    require(all(source_lock['files_sha256'].get(v['path'])==v['sha256']
                for v in imports['project_modules'].values()),'Runtime project source outside historical lock')
    return gpu


def collect(private):
    from experiments.baseline_retraining_20261220.phase2_6_iemocap_lr_strategy import pilot
    private=Path(private)
    lock=pilot.verify_lock(private)
    lock_sha=sha(private/'EXECUTION_LOCK.json')
    require(lock['test_prohibited'] is True and lock['status']==pilot.STATUS
            and lock['candidates']=={k:list(v) for k,v in NEW_CANDIDATES.items()},
            'New run matrix or scope changed')
    audit,previous=audit_a()
    require(audit==read(HERE/'A_REFERENCE_AUDIT.json'),'A reference changed after launch')
    require(lock['phase25_execution_lock_sha256']==audit['phase2_5_execution_lock_sha256']
            and lock['new_files_sha256'][str(HERE/'A_REFERENCE_AUDIT.json')]==sha(HERE/'A_REFERENCE_AUDIT.json'),
            'Training lock differs from A audit')
    gate=read(private/'SMOKE_GATE.json')
    require(gate['execution_lock_sha256']==lock_sha and len(gate['smoke_receipt_sha256'])==12,
            'Incomplete 12-condition smoke gate')
    for name,value in gate['smoke_receipt_sha256'].items():hash_file(name,value)
    rows,curves=collect_historical(audit,previous)
    sources={};run_receipts={}
    historical_curve={(r['seed'],r['candidate'],r['epoch']):r for r in curves}
    for seed in SEEDS:
        reference=audit['per_seed'][str(seed)]
        history=lock['history'][str(seed)]
        source_lock=verify_source(Path(history['source']))
        require(source_lock['git_commit']==history['source_commit']
                and history['source_lock_sha256']==reference['source_lock_sha256'],
                'Historical source commit or lock differs')
        old_case=Path(history['case'])
        old_inputs=baseline_report.public_input_manifest(read(old_case/'INPUT_MANIFEST.json'))
        require(digest(old_inputs)==reference['input_sha256'],'Historical input signature differs')
        for candidate,(model,strategy) in NEW_CANDIDATES.items():
            case=pilot.case_path(private,seed,candidate)
            run=case/'runs'/model
            inputs=baseline_report.public_input_manifest(read(case/'INPUT_MANIFEST.json'))
            require(inputs==old_inputs,'New input manifest differs from historical D features')
            selection=read(run/'selection.json')
            effective=read(run/'effective.json')
            config=compare_new_config(effective['config'],reference['effective_configs'][model],model,strategy)
            initial=reference[f'{model}_initialization']['initial_model_state_sha256']
            ranking_profile='rank_mean' if model=='cmerc' else 'control'
            expected={
                'source_lock_sha256':history['source_lock_sha256'],'source_commit':history['source_commit'],
                'input_sha256':reference['input_sha256'],'config_sha256':digest(config),'test_labels_read':False,
                'execution_lock_sha256':lock_sha,'candidate':candidate,'profile':strategy,
                'ranking_profile':ranking_profile,'seed':seed,'pilot_epochs':EPOCHS,
                'control_candidate':'m3net_control' if model=='m3net' else 'cmerc_rank_mean',
                'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json'),
                'historical_difficulty_path':str(old_case/'difficulty.json'),
                'historical_difficulty_sha256':reference['difficulty_sha256'],
                'initial_model_state_sha256':initial,
            }
            require(all(effective.get(k)==v and selection.get(k)==v for k,v in expected.items())
                    and initial==history['initial_states'][model],'New initialization, input or selection binding changed')
            require(effective['started_from_baseline_weights'] is False
                    and selection['dataset']=='IEMOCAP' and selection['objective']=='weighted_nll'
                    and selection['model']==model and selection['status']==pilot.STATUS
                    and selection['criterion']=='validation_weighted_f1','New training/selection protocol changed')
            for name,key in (('effective.json','effective_config_sha256'),('epochs.jsonl','epochs_sha256'),
                             ('gradient_diagnostics.jsonl','diagnostics_sha256'),
                             ('checkpoint_best.pt','checkpoint_sha256'),('checkpoint_last.pt','last_checkpoint_sha256')):
                hash_file(run/name,selection[key])
            epochs=list(lines(run/'epochs.jsonl'))
            verify_lr(epochs,strategy)
            for epoch in epochs:
                previous_epoch=historical_curve[seed,expected['control_candidate'],epoch['epoch']]
                require(all(epoch[k]==previous_epoch[k] for k in ('train_dialogues','train_utterances',
                             'train_supervised','optimizer_updates','course_ratio')),
                        'New training support or optimizer update count differs from historical A')
            values=phase25.epoch_values(epochs)
            best=max(range(EPOCHS),key=lambda i:values[i]['weighted_f1'])
            require(selection['epochs_completed']==EPOCHS and selection['selected_epoch']==best+1
                    and selection['selected_validation_weighted_f1']==values[best]['weighted_f1'],
                    'Earliest maximum Validation W-F1 not selected')
            require(selection['optimizer_updates']==sum(e['optimizer_updates'] for e in epochs)
                    and selection['final_next_lr']==epochs[-1]['next_lr']
                    and selection['scheduler_last_epoch']==(80 if strategy=='cosine' else None),
                    'New optimizer or scheduler summary differs from epoch log')
            metrics=normalize_validation(selection['selected_validation'])
            check_replay(selection,epochs[best]['validation'])
            smoke_path=case/'smoke'/model/'smoke_receipt.json'
            smoke=read(smoke_path)
            hash_file(smoke_path,effective['smoke_receipt_sha256'])
            require(gate['smoke_receipt_sha256'].get(str(smoke_path))==sha(smoke_path)
                    and all(smoke.get(k)==v for k,v in expected.items()) and smoke['config']==config
                    and all(smoke.get(k) is True for k in ('finite_backward','restored_adam','restored_rng',
                           'restored_model_exactly','restored_scheduler','validation_replay_verified')),
                    'New smoke/recovery condition changed')
            require(math.isclose(smoke['smoke_lr'],lr_at(strategy,0),rel_tol=1e-10,abs_tol=1e-14)
                    and math.isclose(smoke['smoke_next_lr'],lr_at(strategy,1),rel_tol=1e-10,abs_tol=1e-14),
                    'Smoke scheduler values differ from prescribed LR')
            hash_file(smoke_path.parent/'checkpoint_last.pt',smoke['checkpoint_sha256'])
            normalize_validation(smoke['validation']);check_replay(smoke)
            lineage=effective['difficulty']
            require(lineage==selection['difficulty'],'Difficulty differs between effective and selection')
            if model=='cmerc':
                require(lineage['sha256']==reference['difficulty_sha256']
                        and lineage['teacher_checkpoint_sha256']==reference['m3net_selected_checkpoint_sha256']
                        and lineage['source_seed']==seed and lineage['path']==str(old_case/'difficulty.json')
                        and lineage['frozen_historical_teacher'] is True and 'shared_order_sha256' not in lineage,
                        'Same-Seed historical Difficulty changed')
            else:
                require(lineage is None,'M3Net unexpectedly uses curriculum Difficulty')
            devices=[]
            for phase,folder,result in (('smoke',smoke_path.parent,smoke),('train',run,selection)):
                receipt_path=folder/'execution_receipt.json'
                devices.append(verify_runtime_receipt(receipt_path,phase,result,expected,lock,seed,source_lock))
                sources[str(receipt_path)]=sha(receipt_path)
            require(devices[0]==devices[1],'Smoke/training GPU record differs')
            verify_orders(run/'training_orders.jsonl',seed,candidate,epochs,reference)
            batch_receipt=audit_batch_diagnostics(run/'gradient_diagnostics.jsonl',seed,model,epochs)
            hashes={k:expected[k] for k in ('input_sha256','source_lock_sha256','config_sha256',
                                            'initial_model_state_sha256','execution_lock_sha256')}
            hashes.update(selection_sha256=sha(run/'selection.json'),checkpoint_sha256=selection['checkpoint_sha256'],
                          initial_model_state_evidence='runtime_matches_signed_A_replay',
                          gpu_host_index=devices[1]['host_index'])
            values[best]=metrics
            series=[epoch_row(seed,candidate,e,v,i==best) for i,(e,v) in enumerate(zip(epochs,values))]
            curves.extend(series)
            rows.append(selected_row(seed,candidate,selection,series,metrics,hashes))
            for path in (case/'INPUT_MANIFEST.json',run/'selection.json',run/'effective.json',run/'epochs.jsonl',
                         run/'gradient_diagnostics.jsonl',run/'training_orders.jsonl',smoke_path):
                sources[str(path)]=sha(path)
            run_receipts[f'{seed}/{candidate}']={**batch_receipt,'gpu':devices[1],'selected_epoch':best+1,
                                                'optimizer_updates':selection['optimizer_updates']}
    require(len(rows)==21 and len(curves)==1680 and len(run_receipts)==12,
            'Incomplete current and historical comparison grid')
    scheduler_hashes={}
    for phase in ('smoke','train'):
        path=private/f'SCHEDULER_{phase}.json'
        receipt=read(path)
        require(receipt['phase']==phase and receipt['completed'] is True
                and receipt['execution_lock_sha256']==lock_sha,
                'Scheduler incomplete or unbound')
        scheduler_hashes[path.name]=sha(path)
    launch_log=private/'logs/launches.jsonl'
    launch_records=list(lines(launch_log))
    scheduled={(r['phase'],r['seed'],r['candidate']) for r in launch_records}
    require(scheduled=={(phase,s,c) for phase in ('smoke','train') for s in SEEDS for c in NEW_CANDIDATES},
            'Scheduler launched outside the prescribed matrix')
    require(all(r['gpu_uuid']==lock['gpu_by_seed'][str(r['seed'])] for r in launch_records),
            'Launch log GPU mapping changed')
    prefix_replay={}
    for seed in SEEDS:
        path=phase24_pilot.case_path(PRIVATE24,seed,'m3net_control')/'runs/m3net'
        replay=list(lines(path/'epochs.jsonl'))
        baseline=[historical_curve[seed,'m3net_control',e] for e in range(1,11)]
        prefix_replay[str(seed)]={
            'epochs_sha256':sha(path/'epochs.jsonl'),
            'weighted_f1_max_abs_delta':max(abs(a['weighted_f1']-b['validation']['weighted_f1'])
                                           for a,b in zip(baseline,replay)),
            'train_classification_max_abs_delta':max(abs(a['train_classification']-b['train']['classification'])
                                                      for a,b in zip(baseline,replay)),
        }
    return {
        'results':rows,'curves':curves,
        'source_manifest':{
            'schema':'phase2_6_validation_only_v1','status':pilot.STATUS,
            'execution_lock':lock,'execution_lock_sha256':lock_sha,
            'smoke_gate_sha256':sha(private/'SMOKE_GATE.json'),
            'a_reference_audit_sha256':sha(HERE/'A_REFERENCE_AUDIT.json'),
             'private_receipts_sha256':sources,'run_receipts':run_receipts,
            'scheduler_receipts_sha256':scheduler_hashes,'launch_log_sha256':sha(launch_log),
            'launch_attempts':len(launch_records),'m3net_initialization_reference_prefix_replay':prefix_replay,
            'aggregate_input_manifest':previous['source_manifest']['aggregate_input_manifest'],
            'phase2_5_historical_source_manifest_sha256':sha(PHASE25/'DATA_SOURCE_MANIFEST.json'),
            'train_runs':12,'training_epochs':960,'reused_A_runs':6,'historical_SUM_runs':3,
            'test_labels_read':False,'test_forward_runs':0,
        }
    }


PAIR_SPECS=(
    ('m3net_fixed_2e4','m3net_control','fixed_B_vs_A'),
    ('m3net_cosine','m3net_control','cosine_C_vs_A'),
    ('m3net_cosine','m3net_fixed_2e4','cosine_C_vs_B'),
    ('cmerc_fixed_2e4','cmerc_rank_mean','fixed_B_vs_A'),
    ('cmerc_cosine','cmerc_rank_mean','cosine_C_vs_A'),
    ('cmerc_cosine','cmerc_fixed_2e4','cosine_C_vs_B'),
    ('cmerc_rank_mean','m3net_control','same_LR_A'),
    ('cmerc_fixed_2e4','m3net_fixed_2e4','same_LR_B'),
    ('cmerc_cosine','m3net_cosine','same_LR_C'),
    ('cmerc_rank_mean','cmerc_sum_historical','historical_ranking_reference'),
)
LATE_METRICS=tuple('late_epochs_71_80_'+k+'_mean' for k in METRICS)


def delta(a,b):
    return a-b if isinstance(a,(int,float)) and isinstance(b,(int,float)) else ''


def comparisons(rows):
    look={(r['seed'],r['candidate']):r for r in rows}
    require(len(look)==len(rows)==21 and set(look)=={(s,c) for s in SEEDS for c in PROFILES},
            'Comparison grid incomplete')
    pairs=[];summaries=[]
    for candidate,reference,kind in PAIR_SPECS:
        group=[look[s,candidate] for s in SEEDS]
        base=[look[s,reference] for s in SEEDS]
        require(all(a['epochs_completed']==b['epochs_completed']==80 and a['input_sha256']==b['input_sha256']
                    for a,b in zip(group,base)),'Matched cohort/budget differs')
        summary={'dataset':'IEMOCAP','comparison':kind,'candidate':candidate,'reference':reference,'seeds':3}
        for a,b in zip(group,base):
            row={'dataset':'IEMOCAP','comparison':kind,'seed':a['seed'],'candidate':candidate,'reference':reference,
                 'candidate_selected_epoch':a['selected_epoch'],'reference_selected_epoch':b['selected_epoch']}
            for name in (*METRICS,*LATE_METRICS,'late_wf1_minus_best'):
                row[name+'_candidate']=a[name]
                row[name+'_reference']=b[name]
                row[name+'_delta']=delta(a[name],b[name])
            pairs.append(row)
        for name in (*METRICS,*LATE_METRICS,'late_wf1_minus_best'):
            measured=[(a[name],b[name]) for a,b in zip(group,base)
                      if isinstance(a[name],(int,float)) and isinstance(b[name],(int,float))]
            n=len(measured)
            differences=[a-b for a,b in measured]
            metric=name.removeprefix('late_epochs_71_80_').removesuffix('_mean')
            sign=1 if metric in HIGHER or name=='late_wf1_minus_best' else -1
            summary.update({
                name+'_candidate_mean':statistics.fmean(a for a,b in measured) if n else '',
                name+'_reference_mean':statistics.fmean(b for a,b in measured) if n else '',
                name+'_delta_mean':statistics.fmean(differences) if n else '',
                name+'_delta_sd_ddof1':statistics.stdev(differences) if n>1 else '',
                name+'_measured_seeds':n,
                name+'_improved_seeds':sum(sign*d>0 for d in differences),
                name+'_tied_seeds':sum(d==0 for d in differences),
                name+'_worse_seeds':sum(sign*d<0 for d in differences),
            })
        summary['weighted_f1_min_delta_pp']=100*min(a['weighted_f1']-b['weighted_f1'] for a,b in zip(group,base))
        summaries.append(summary)
    return pairs,summaries


def mean_sd(values,scale=1):
    if not all(isinstance(v,(int,float)) for v in values):
        return '缺测'
    return f'{statistics.fmean(values)*scale:.3f} ± {statistics.stdev(values)*scale:.3f}'


def report_table(rows):
    order=('m3net_control','m3net_fixed_2e4','m3net_cosine','cmerc_rank_mean',
           'cmerc_fixed_2e4','cmerc_cosine','cmerc_sum_historical')
    return {c:[r for r in rows if r['candidate']==c] for c in order}


def render_report(result,pairs,summaries):
    group=report_table(result['results'])
    lookup={(r['candidate'],r['reference']):r for r in summaries}
    prefix=result['source_manifest']['m3net_initialization_reference_prefix_replay']
    replay_f1='、'.join(f'{prefix[str(s)]["weighted_f1_max_abs_delta"]:.7g}' for s in SEEDS)
    replay_loss='、'.join(f'{prefix[str(s)]["train_classification_max_abs_delta"]:.3g}' for s in SEEDS)
    out=[
        '# Phase 2.6 IEMOCAP 自建特征学习率策略验证','',
        '三个 Seed 的 B（固定 2e-4）与 C（Cosine）共十二次训练均完成 80 轮，'
        '独立真实 Smoke 和恢复检查均通过。A 固定 1e-4 复用 Phase 2.2 M³Net 与 Phase 2.5 CMERC Ranking MEAN。'
        'CMERC SUM 单列为历史参照。使用冻结的 D 自建特征、Canonical Train 5163 条上下文及 5112 条已知标签监督，'
        'Validation 647 条上下文及 646 条计分。所有选模遵循 Validation W-F1 最早最大值。','',
        'A 组预先核验了历史源码、实际运行配置、已发布指标、Checkpoint、Difficulty、输入签名及训练顺序。'
        '新条件初始状态哈希与同 Seed 参考一致，训练对话顺序签名逐轮一致。历史 M³Net Phase 2.2 未直接记录初始状态摘要，'
        '对应 Phase 2.4 同源同 Seed 10 轮控制重放提供了已签名的初始状态证据。'
        f'两阶段前十轮 W-F1 最大绝对差在三个 Seed 分别为 {replay_f1}，训练分类损失差分别为 {replay_loss}，'
        '体现已有数值路径的微小重放残差。'
        '新条件每个 Seed 的 B/C 与两模型使用同一块 TITAN Xp，20261203、05、07 分别为 GPU 0、1、2。'
        '历史 A 均为 GPU0，跨设备的浮点差异和原 cuDNN/图累加不确定性仍是对照解释限制。','',
        'Cosine 的第 e 轮实际训练 LR 取 t=e−1 的值，第 80 轮结束后 t=80 达到 1e-6。'
        '每轮日志的实际 LR 与理论公式逐项核验，A 的 LR 由历史固定配置及无 Scheduler 的签名入口确定。'
        'Train loss 记录真实用于优化的目标，Validation 分类损失采用已有 class-weighted objective 的 batch 均值，'
        'NLL 是已知标签的未加权预测对数损失。三个 Seed 共享 Validation 话语，结果按描述性配对统计。','',
        '## Validation 选中 Checkpoint','',
        '三个 Seed 均值 ± 样本标准差。W-F1、Macro-F1、Accuracy、ECE15 用百分数，NLL 和多类 Brier 保持原尺度。','',
        '| 条件 | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for candidate,items in group.items():
        cells=[mean_sd([r[k] for r in items],1 if k in ('nll','brier_multiclass') else 100) for k in METRICS]
        out.append('| '+' | '.join([DISPLAY[candidate],*cells])+' |')
    out.extend(['','### 逐 Seed','',
                '| Seed | 条件 | 最佳轮 | 该轮 LR | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | Brier |',
                '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for seed in SEEDS:
        for candidate,items in group.items():
            row=next(r for r in items if r['seed']==seed)
            cells=[f'{row[k]*(1 if k in ("nll","brier_multiclass") else 100):.3f}' for k in METRICS]
            out.append('| '+' | '.join([str(seed),DISPLAY[candidate],str(row['selected_epoch']),
                                       f'{row["selected_epoch_lr"]:.3e}',*cells])+' |')
    out.extend(['','## 配对学习率比较','',
                '差值为候选减参考，W-F1 和 ECE15 单位为百分点。括号内为三个 Seed 中对应指标改善的次数。'
                'W-F1 越高越好，ECE15、NLL、Brier 越低越好。','',
                '| 候选 | 参考 | Δ W-F1 | Δ ECE15 | Δ NLL | Δ Brier |',
                '|---|---|---:|---:|---:|---:|'])
    for r in summaries:
        cells=[f'{r[k+"_delta_mean"]*(100 if k in ("weighted_f1","ece") else 1):+.4f} ({r[k+"_improved_seeds"]}/3)'
               for k in ('weighted_f1','ece','nll','brier_multiclass')]
        out.append('| '+' | '.join([DISPLAY[r['candidate']],DISPLAY[r['reference']],*cells])+' |')
    out.extend(['','## 末十轮表现','',
                '每 Seed 独立计算第 71–80 轮平均再汇总三个 Seed。末段 W-F1 减已选 W-F1 描述从峰值到末段的分类下降程度。','',
                '| 条件 | 末段 W-F1 (%) | 末段 ECE15 (%) | 末段 NLL | 末段 Brier | 末段 W-F1−最佳 (pp) |',
                '|---|---:|---:|---:|---:|---:|'])
    for candidate,items in group.items():
        cells=[mean_sd([r[k] for r in items],100 if 'weighted_f1' in k or 'ece' in k or k=='late_wf1_minus_best' else 1)
               for k in ('late_epochs_71_80_weighted_f1_mean','late_epochs_71_80_ece_mean',
                         'late_epochs_71_80_nll_mean','late_epochs_71_80_brier_multiclass_mean',
                         'late_wf1_minus_best')]
        out.append('| '+' | '.join([DISPLAY[candidate],*cells])+' |')
    out.extend(['','## 科研判断',''])
    for model,control in [('m3net','m3net_control'),('cmerc','cmerc_rank_mean')]:
        fixed=lookup[model+'_fixed_2e4',control]
        cosine=lookup[model+'_cosine',control]
        tail=lookup[model+'_cosine',model+'_fixed_2e4']
        model_name='M³Net' if model=='m3net' else 'CMERC'
        out.append(f"- {model_name} 固定 2e-4 对 A 的 W-F1 平均变化为 {fixed['weighted_f1_delta_mean']*100:+.3f} 个百分点"
                   f"（{fixed['weighted_f1_improved_seeds']}/3 Seed 改善），"
                   f"Cosine 对 A 的对应变化为 {cosine['weighted_f1_delta_mean']*100:+.3f}"
                   f"（{cosine['weighted_f1_improved_seeds']}/3）。"
                   f"Cosine 相对固定 2e-4 的末段 W-F1 差为 {tail['late_epochs_71_80_weighted_f1_mean_delta_mean']*100:+.3f} 个百分点，"
                   f"峰值到末段差值变化为 {tail['late_wf1_minus_best_delta_mean']*100:+.3f} 个百分点，"
                   f"末段 ECE15 差为 {tail['late_epochs_71_80_ece_mean_delta_mean']*100:+.3f} 个百分点，"
                   f"末段 NLL 差为 {tail['late_epochs_71_80_nll_mean_delta_mean']:+.4f}。")
    for candidate,reference in [('cmerc_rank_mean','m3net_control'),('cmerc_fixed_2e4','m3net_fixed_2e4'),
                                ('cmerc_cosine','m3net_cosine')]:
        row=lookup[candidate,reference]
        out.append(f"- {DISPLAY[candidate]} 相对同 LR M³Net 的 W-F1 差为 "
                   f"{row['weighted_f1_delta_mean']*100:+.3f} 个百分点，ECE15 差为 {row['ece_delta_mean']*100:+.3f} "
                   f"（{row['ece_improved_seeds']}/3 Seed 改善），NLL 差为 {row['nll_delta_mean']:+.4f} "
                   f"（{row['nll_improved_seeds']}/3），Brier 差为 {row['brier_multiclass_delta_mean']:+.4f}"
                   f"（{row['brier_multiclass_improved_seeds']}/3）。")
    for candidate in ('cmerc_fixed_2e4','cmerc_cosine'):
        own=lookup[candidate,'cmerc_rank_mean']
        other=lookup[candidate,'m3net_fixed_2e4' if candidate=='cmerc_fixed_2e4' else 'm3net_cosine']
        good=(own['weighted_f1_delta_mean']>=0 and own['ece_delta_mean']<0 and own['nll_delta_mean']<=0
              and own['brier_multiclass_delta_mean']<=0)
        cross=(other['ece_delta_mean']<0 and other['ece_improved_seeds']>=2
               and other['nll_delta_mean']<=0 and other['brier_multiclass_delta_mean']<=0)
        out.append(f"- {DISPLAY[candidate]} {'在均值上同时实现 W-F1 保持及三个校准指标改善' if good else '未在均值上同时实现 W-F1 保持及三个校准指标改善'}。"
                   f"{'相对同学习率 M³Net 呈现 ECE15、NLL、Brier 的一致方向优势' if cross else '相对同学习率 M³Net 的三个校准指标未形成一致方向优势'}。"
                   f"相对 A 的最小 Seed W-F1 差为 {own['weighted_f1_min_delta_pp']:+.3f} 个百分点。")
    for model,candidates in (
        ('M³Net',('m3net_control','m3net_fixed_2e4','m3net_cosine')),
        ('CMERC',('cmerc_rank_mean','cmerc_fixed_2e4','cmerc_cosine')),
    ):
        means={c:{k:statistics.fmean(r[k] for r in group[c]) for k in METRICS} for c in candidates}
        best_f=max(candidates,key=lambda c:means[c]['weighted_f1'])
        best_e=min(candidates,key=lambda c:means[c]['ece'])
        best_n=min(candidates,key=lambda c:means[c]['nll'])
        best_b=min(candidates,key=lambda c:means[c]['brier_multiclass'])
        out.append(f"- {model} 的平均 W-F1 最优条件为 {DISPLAY[best_f]}（{means[best_f]['weighted_f1']*100:.3f}%），"
                   f"ECE15 最低条件为 {DISPLAY[best_e]}（{means[best_e]['ece']*100:.3f}%），"
                   f"NLL 最低条件为 {DISPLAY[best_n]}（{means[best_n]['nll']:.4f}），"
                   f"Brier 最低条件为 {DISPLAY[best_b]}（{means[best_b]['brier_multiclass']:.4f}）。"
                   "这些均值排序结合上表中的逐 Seed 配对改善次数和最大分类下降共同解释。")
    out.extend(['','## 交付与证据','',
                '历史 M³Net 每轮记录缺少 Brier，已选 Checkpoint 的 Brier 来自签名历史聚合并标记来源。'
                '其余历史 M³Net 轮次 Brier 保持空值，因此历史 M³Net 末十轮 Brier 统计缺测。'
                '新 12 次训练的逐轮指标完整，包括实际训练和轮末更新后 LR、Train 及 Validation 损失。'
                'SOURCE manifest 保存数据、源码及运行收据哈希，原始私有产物保留在本地。','',
                '- [A_REFERENCE_AUDIT.json](A_REFERENCE_AUDIT.json)',
                '- [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)',
                '- [PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)',
                '- [PAIRED_COMPARISON.csv](PAIRED_COMPARISON.csv)',
                '- [COMPARISON_SUMMARY.csv](COMPARISON_SUMMARY.csv)',
                '- [LR_CURVES.csv](LR_CURVES.csv)',
                '- [LR_CURVES.svg](LR_CURVES.svg)',
                '- [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)',
                '', '本轮实验均在 Train 和 Validation 范围内执行。','',
                '### 复现入口','',
                '运行入口根据 Seed 自动绑定 GPU。源锁依赖本地签名历史路径，private 与 output 使用新的工作目录。','',
                '```bash',
                'export CUDA_DEVICE_ORDER=PCI_BUS_ID',
                'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1',
                'env_root=/data2/yb/conda_envs/cmerc-xp-repro',
                'export LD_LIBRARY_PATH="$env_root/lib/python3.10/site-packages/nvidia/cusparse/lib:$env_root/lib"',
                'py="$env_root/bin/python"',
                'task=experiments/baseline_retraining_20261220/phase2_6_iemocap_lr_strategy',
                '"$py" -B "$task/pilot.py" --phase freeze --private "$private"',
                '"$py" -B "$task/pilot.py" --phase smoke --schedule --workers 4 --private "$private"',
                '"$py" -B "$task/pilot.py" --phase train --schedule --workers 6 --private "$private"',
                'PYTHONPATH="$PWD" "$py" -B "$task/report.py" --private "$private" --output "$output"',
                'PYTHONPATH="$PWD" python -B "$task/report.py" --plot-only --output "$output"',
                '```'])
    return '\n'.join(out)+'\n'


def publish(private,output):
    output=Path(output)
    require(not any((output/name).exists() for name in (*OUTPUTS,'LR_CURVES.csv','LR_CURVES.svg')),
            'Preserve existing Phase 2.6 aggregates')
    result=collect(private)
    pairs,summaries=comparisons(result['results'])
    output.mkdir(parents=True,exist_ok=True)
    csv_write(output/'PER_SEED_METRICS.csv',result['results'])
    csv_write(output/'PER_EPOCH_METRICS.csv',result['curves'])
    csv_write(output/'PAIRED_COMPARISON.csv',pairs)
    csv_write(output/'COMPARISON_SUMMARY.csv',summaries)
    csv_write(output/'LR_CURVES.csv',[{k:r[k] for k in ('dataset','seed','candidate','model','lr_strategy',
                                                       'epoch','lr','next_lr','lr_evidence','selected')}
                                      for r in result['curves']])
    (output/'DATA_SOURCE_MANIFEST.json').write_text(json.dumps(result['source_manifest'],indent=2,allow_nan=False)+'\n')
    (output/'FINAL_REPORT.md').write_text(render_report(result,pairs,summaries))
    return result


def plot_curves(output):
    """Plot actual epoch LR and descriptive mean Validation trajectories."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output=Path(output)
    path=output/'LR_CURVES.svg'
    require(not path.exists(),'Preserve existing LR figure')
    with (output/'PER_EPOCH_METRICS.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    figure=plt.figure(figsize=(13,9),layout='constrained')
    grid=figure.add_gridspec(3,4,height_ratios=[.8,1,1])
    colors={'fixed_1e4':'#405875','fixed_2e4':'#CA5E37','cosine':'#187F75'}
    labels={'fixed_1e4':'A fixed 1e-4','fixed_2e4':'B fixed 2e-4','cosine':'C cosine'}
    plt.rcParams['svg.fonttype']='none'
    top=figure.add_subplot(grid[0,:])
    for strategy in colors:
        series=[r for r in rows if int(r['seed'])==SEEDS[0] and r['model']=='m3net' and r['lr_strategy']==strategy]
        series.sort(key=lambda r:int(r['epoch']))
        top.plot([int(r['epoch']) for r in series],[float(r['lr']) for r in series],
                 color=colors[strategy],linewidth=1.8)
        if strategy=='cosine':
            top.scatter(80,float(series[-1]['next_lr']),color=colors[strategy],marker='x',s=32)
    top.set_title('Actual learning rate during each epoch; x marks cosine post-epoch 80 endpoint',fontsize=10)
    top.set_ylabel('LR');top.set_xlim(1,80)
    top.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
    top.grid(axis='y',alpha=.25)
    metrics=[('weighted_f1','Weighted F1 (%)',100),('ece','ECE15 (%)',100),
             ('nll','NLL',1),('brier_multiclass','Multiclass Brier',1)]
    for i,model in enumerate(('m3net','cmerc')):
        for j,(metric,label,scale) in enumerate(metrics):
            axis=figure.add_subplot(grid[i+1,j])
            for strategy,color in colors.items():
                points=[]
                for epoch in range(1,81):
                    vals=[float(r[metric])*scale for r in rows if r['model']==model
                          and r['lr_strategy']==strategy and int(r['epoch'])==epoch and r[metric]!='']
                    if len(vals)==3:
                        points.append((epoch,statistics.fmean(vals),statistics.stdev(vals)))
                if points:
                    ep,avg,sd=zip(*points)
                    axis.plot(ep,avg,color=color,linewidth=1.35)
                    axis.fill_between(ep,[a-s for a,s in zip(avg,sd)],[a+s for a,s in zip(avg,sd)],
                                      color=color,alpha=.10,linewidth=0)
            axis.set_title(label,fontsize=10)
            axis.set_xlim(1,80);axis.grid(axis='y',alpha=.2)
            axis.spines[['top','right']].set_visible(False)
            axis.tick_params(labelsize=8)
            if j==0:axis.set_ylabel('M3Net' if model=='m3net' else 'CMERC MEAN',fontsize=10)
            if i==1:axis.set_xlabel('Epoch',fontsize=8)
    figure.legend(handles=[Line2D([0],[0],color=color,label=labels[strategy])
                           for strategy,color in colors.items()],loc='outside upper center',ncols=3,frameon=False)
    figure.suptitle('IEMOCAP Validation learning-rate comparison | mean ± sample SD, 3 seeds',fontsize=13)
    figure.supxlabel('Historical M3Net A per-epoch Brier unavailable; history SUM shown only in tables.',fontsize=8)
    figure.savefig(path,bbox_inches='tight',metadata={'Date':None})
    plt.close(figure)
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private')
    parser.add_argument('--output',required=True)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if args.audit_only:
        print(json.dumps({'A_reference_status':publish_audit(args.output)['status']}))
    elif args.plot_only:
        plot_curves(args.output)
    else:
        if not args.private:parser.error('--private required for aggregation')
        result=publish(args.private,args.output)
        print(json.dumps({'new_runs':12,'new_epochs':960,'historical_runs':9,
                          'per_seed_rows':len(result['results']),'per_epoch_rows':len(result['curves']),
                          'execution_lock_sha256':result['source_manifest']['execution_lock_sha256']}))


if __name__=='__main__':main()
