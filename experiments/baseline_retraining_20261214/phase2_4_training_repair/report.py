"""Aggregate the complete same-budget Phase 2.4 Validation experiment.

This module reads aggregate receipts/JSONL and hashes checkpoint bytes. It never
loads model tensors, predictions, raw labels, media or any Test artifact.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from baseline_protocol_repair import report as previous
from baseline_protocol_repair.provenance import verify_source

SEEDS=(20261203,20261205,20261207)
PROFILES={'m3net':('control','gru_native'),
          'cmerc':('control','gru_native','rank_mean','rank_matched','curriculum_shared')}
CANDIDATES={f'{m}_{p}':(m,p) for m,profiles in PROFILES.items() for p in profiles}
EPOCHS=10
REFERENCE_PAIRS=3733
STATUS='VALIDATION_ONLY_TEN_EPOCH_SINGLE_FACTOR_PILOT_NOT_FINAL_CLAIM'
METRICS=('weighted_f1','macro_f1','accuracy','ece','nll','brier_multiclass')
HIGHER=frozenset(('weighted_f1','macro_f1','accuracy'))
OUTPUTS=('PER_SEED_METRICS.csv','RNG_GRU_COMPARISON.csv','RANKING_ABLATION.csv',
         'CURRICULUM_ABLATION.csv','MODEL_PAIRED_COMPARISON.csv','GRADIENT_DIAGNOSTICS.csv')


def require(condition,message):
    if not condition:raise ValueError(message)


def read(path):return json.loads(Path(path).read_bytes())


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()),'Empty JSONL diagnostic row')
            yield json.loads(line)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def number(value,name,minimum=None,maximum=None):
    require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value),f'Invalid {name}')
    require(minimum is None or value>=minimum,f'Negative {name}')
    require(maximum is None or value<=maximum,f'Out-of-range {name}')
    return value


def hash_file(path,expected):
    require(isinstance(expected,str) and len(expected)==64 and sha(path)==expected,f'Changed artifact: {path}')


def normalize_validation(value):
    require('brier' in value or 'brier_multiclass' in value,'Validation multiclass Brier missing')
    if 'brier' in value and 'brier_multiclass' in value:
        require(value['brier']==value['brier_multiclass'],'Conflicting Brier aliases')
    result={k:value[k] for k in METRICS if k!='brier_multiclass'}
    result['brier_multiclass']=value.get('brier_multiclass',value.get('brier'))
    for name,x in result.items():number(x,name,0,2 if name=='brier_multiclass' else (None if name=='nll' else 1))
    require((value['known'],value['canonical_rows'],value['unknown_context_rows'])==(646,647,1),'Canonical Validation denominator changed')
    matrix=value['confusion']
    require(len(matrix)==6 and all(len(r)==6 for r in matrix),'Wrong confusion shape')
    require(all(isinstance(x,int) and not isinstance(x,bool) and x>=0 for r in matrix for x in r),'Invalid confusion counts')
    support=[sum(r) for r in matrix];pred=[sum(r[k] for r in matrix) for k in range(6)]
    require(sum(support)==646,'Confusion denominator changed')
    f1=[2*matrix[k][k]/(support[k]+pred[k]) if support[k]+pred[k] else 0. for k in range(6)]
    derived={'accuracy':sum(matrix[k][k] for k in range(6))/646,
             'weighted_f1':sum(a*b for a,b in zip(support,f1))/646,'macro_f1':sum(f1)/6}
    require(all(math.isclose(result[k],x,rel_tol=0,abs_tol=1e-12) for k,x in derived.items()),'Classification metrics disagree with confusion')
    return result


def check_replay(receipt,expected=None,actual=None):
    actual=receipt.get('selected_validation',receipt.get('validation')) if actual is None else actual
    require(actual is not None,'Missing Validation replay metrics')
    base_actual={k:v for k,v in actual.items() if k not in ('brier','brier_multiclass')}
    base_expected=None if expected is None else {k:v for k,v in expected.items() if k not in ('brier','brier_multiclass')}
    previous._replay_certificate(receipt,base_expected,base_actual)
    check=receipt['validation_replay']
    delta=check['brier_absolute_delta'];number(delta,'Brier replay difference',0,1e-6)
    if expected is not None:
        a=expected.get('brier_multiclass',expected.get('brier'));b=actual.get('brier_multiclass',actual.get('brier'))
        require(abs(a-b)==delta,'Brier replay certificate differs from actual selected metrics')


def case_path(private,seed,candidate):
    require(seed in SEEDS and candidate in CANDIDATES,'Only the 21 declared same-budget cases are allowed')
    return Path(private)/f'seed{seed}'/candidate/'cases/IEMOCAP/weighted_nll'


def verify_execution_lock(private):
    path=Path(private)/'EXECUTION_LOCK.json';lock=read(path)
    require(lock['epochs']==10 and tuple(lock['seeds'])==SEEDS,'Pilot budget or Seed list changed')
    require(lock['candidates']=={k:list(v) for k,v in CANDIDATES.items()},'Candidate grid changed')
    require(lock['test_prohibited'] is True,'Test sealing missing')
    for name,expected in lock['new_files_sha256'].items():hash_file(name,expected)
    histories={}
    for seed in SEEDS:
        h=lock['history'][str(seed)]
        source=Path(h['source']);source_lock=verify_source(source)
        hash_file(source/'SOURCE_LOCK.json',h['source_lock_sha256'])
        require(source_lock['git_commit']==h['source_commit'],'Historical source commit changed')
        for name,expected in h['files_sha256'].items():hash_file(name,expected)
        histories[seed]=h
    return lock,histories,sha(path)


def audit_diagnostics(path,seed,candidate,epochs,config):
    model,profile=CANDIDATES[candidate]
    wanted={'classification','loss'} if model=='m3net' else {'classification','loss','rank','modal_contrast','context_contrast'}
    grouped=defaultdict(list);seen=set()
    for record in lines(path):
        require(all(record.get(k)==v for k,v in {'dataset':'IEMOCAP','model':model,'objective':'weighted_nll','seed':seed,'phase':'train','status':STATUS}.items()),'Diagnostic job binding changed')
        key=(record['epoch'],record['batch'],record['component'])
        require(key not in seen and key[0] in range(1,11) and isinstance(key[1],int) and key[1]>0 and key[2] in wanted,'Duplicate or unsupported diagnostic row')
        seen.add(key)
        require(record['loss_finite'] is True and record['gradient_finite'] is True and record['gradient_domain']=='all_trainable_model_parameters','Nonfinite/partial parameter diagnostic')
        for name in ('raw_loss','scale','scaled_loss','raw_gradient_l2','scaled_gradient_l2'):
            number(record[name],name,0 if 'gradient' in name else None)
        require(math.isclose(record['raw_loss']*record['scale'],record['scaled_loss'],rel_tol=1e-9,abs_tol=1e-12),'Scaled loss mismatch')
        require(math.isclose(abs(record['scale'])*record['raw_gradient_l2'],record['scaled_gradient_l2'],rel_tol=1e-9,abs_tol=1e-12),'Scaled gradient mismatch')
        expected_scale={'rank':.005,'modal_contrast':.05,'context_contrast':.05}.get(record['component'],1.)
        require(record['scale']==expected_scale,'Original auxiliary coefficient changed')
        for name in ('eligible_samples','positive_support','negative_support','real_utterances','supervised_utterances','canonical_unknown_real_utterances','trainable_parameter_tensors','gradient_parameter_tensors','unused_parameter_tensors','gradient_parameter_values'):
            require(isinstance(record[name],int) and not isinstance(record[name],bool) and record[name]>=0,'Invalid diagnostic support/inventory')
        require(record['positive_support']+record['negative_support']==record['eligible_samples'],'Positive/negative support mismatch')
        require(record['supervised_utterances']+record['canonical_unknown_real_utterances']==record['real_utterances'],'Unknown context count changed')
        require(record['gradient_parameter_tensors']+record['unused_parameter_tensors']==record['trainable_parameter_tensors'],'Parameter inventory mismatch')
        for v in record['view_support'].values():
            require(v['canonical_unknown_eligible']==0 and v['positive']+v['negative']==v['eligible'],'Unknown labels or wrong auxiliary support')
        require(record.get('rng_unchanged_by_gradient_queries') is True,'Gradient queries changed RNG')
        component=record['component']
        if component in ('classification','loss'):
            require(not record['view_support'] and record['eligible_samples']==record['supervised_utterances'],'Invalid classification eligibility')
        else:
            names={'text','audio','visual','intra','inter'} if component=='rank' else ({'text','audio','visual'} if component=='modal_contrast' else {'intra','inter'})
            require(set(record['view_support'])==names and sum(v['eligible'] for v in record['view_support'].values())==record['eligible_samples'],'Auxiliary view eligibility changed')
        if component=='rank':
            pairs=record['rank_eligible_pairs'];require(pairs==record['eligible_samples'],'Ranking denominator differs from all eligible views')
            multiplier=((1 if profile=='rank_mean' else REFERENCE_PAIRS)/pairs if pairs else 0.) if profile in ('rank_mean','rank_matched') else 1.
            require(record['rank_multiplier']==multiplier,'Ranking multiplier changed')
            number(record['original_raw_rank_loss'],'Original ranking sum',0)
            require(math.isclose(record['original_raw_rank_loss']*multiplier,record['raw_loss'],rel_tol=3e-6,abs_tol=1e-6),'Original/effective ranking loss mismatch')
            original=record.get('original_raw_rank_gradient_l2')
            require(original is None if multiplier==0 else isinstance(original,(int,float)) and math.isfinite(original) and original>=0,'Missing original ranking gradient')
            if multiplier:require(math.isclose(original*multiplier,record['raw_gradient_l2'],rel_tol=1e-9,abs_tol=1e-10),'Original/effective ranking gradient mismatch')
        grouped[record['epoch'],component].append(record)
    result=[]
    for epoch in range(1,11):
        sets=[]
        for component in sorted(wanted):
            records=grouped[epoch,component];require(len(records)==epochs[epoch-1]['optimizer_updates'],'Missing batch/component diagnostic')
            sets.append({r['batch'] for r in records})
            row={'dataset':'IEMOCAP','seed':seed,'candidate':candidate,'model':model,'profile':profile,'epoch':epoch,'component':component,'batch_components':len(records),'status':STATUS,'gradient_domain':'all_trainable_model_parameters','canonical_unknown_eligible':0}
            for name in ('scale','raw_loss','scaled_loss','raw_gradient_l2','scaled_gradient_l2'):
                v=[r[name] for r in records];row.update({name+'_mean':statistics.fmean(v),name+'_min':min(v),name+'_max':max(v)})
            for name in ('eligible_samples','positive_support','negative_support','real_utterances','supervised_utterances','canonical_unknown_real_utterances'):
                row[name+'_sum']=sum(r[name] for r in records)
            row['zero_raw_gradient_batch_components']=sum(r['raw_gradient_l2']==0 for r in records)
            row['eligibility_unit']=records[0]['eligibility_unit'];row['support_definition']=records[0]['support_definition']
            for name in ('original_raw_rank_loss','rank_multiplier','rank_eligible_pairs','original_raw_rank_gradient_l2'):
                values=[r[name] for r in records if r.get(name) is not None] if component=='rank' else []
                row[name+'_mean']=statistics.fmean(values) if values else ''
                row[name+'_min']=min(values) if values else '';row[name+'_max']=max(values) if values else ''
            per_pair=[r['original_raw_rank_gradient_l2']/r['rank_eligible_pairs'] for r in records
                      if component=='rank' and r.get('original_raw_rank_gradient_l2') is not None and r['rank_eligible_pairs']>0]
            row['derived_original_sum_rank_gradient_per_eligible_pair_mean']=statistics.fmean(per_pair) if per_pair else ''
            row['derived_original_sum_rank_gradient_per_eligible_pair_min']=min(per_pair) if per_pair else ''
            row['derived_original_sum_rank_gradient_per_eligible_pair_max']=max(per_pair) if per_pair else ''
            geometry_fields=('total_gradient_l2_float64','total_vector_decomposition_residual_l2',
                'total_vector_decomposition_relative_residual','classification_scaled_gradient_l2_float64',
                'rank_scaled_gradient_l2_float64','modal_contrast_scaled_gradient_l2_float64',
                'context_contrast_scaled_gradient_l2_float64',
                'cosine_classification__rank','cosine_classification__modal_contrast',
                'cosine_classification__context_contrast','cosine_rank__modal_contrast',
                'cosine_rank__context_contrast','cosine_modal_contrast__context_contrast',
                'classification_signed_total_projection_share','rank_signed_total_projection_share',
                'modal_contrast_signed_total_projection_share','context_contrast_signed_total_projection_share',
                'rank_scaled_to_total_norm_ratio')
            for name in geometry_fields:
                valid=[r[name] for r in records if component=='loss' and r.get(name) is not None]
                for value in valid:number(value,name)
                if name.startswith('cosine_'):require(all(-1.0000001<=v<=1.0000001 for v in valid),'Gradient cosine out of range')
                row[name+'_mean']=statistics.fmean(valid) if valid else ''
                row[name+'_min']=min(valid) if valid else '';row[name+'_max']=max(valid) if valid else ''
                row[name+'_defined_batch_components']=len(valid)
                row[name+'_negative_batch_components']=sum(v<0 for v in valid)
            row['rng_unchanged_by_gradient_queries']=True
            result.append(row)
        require(all(v==sets[0] for v in sets),'Component batch sets differ')
    return result


def average_ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);ranks=[None]*len(values);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        rank=(i+1+j)/2
        for k in order[i:j]:ranks[k]=rank
        i=j
    return ranks


def curriculum_orders(histories):
    tables={seed:read(Path(histories[seed]['case'])/'difficulty.json') for seed in SEEDS}
    names=None;ranks=[];per_seed={}
    for seed,t in tables.items():
        require(t['role']=='train' and t['seed']==seed and t['test_labels_read'] is False and t['unknown_supervised_rows']==0,'Difficulty source scope changed')
        require(t['context_rows']==5163 and t['known_supervised_rows']==5112,'Difficulty Canonical mask changed')
        table=t['dialogues'];ids=[r['id'] for r in table]
        require(len(ids)==len(set(ids))==108 and (names is None or ids==names),'Difficulty dialogue alignment changed')
        names=ids;values=[number(r['difficulty'],'Train difficulty') for r in table]
        per_seed[seed]=sorted(range(108),key=lambda i:values[i]);ranks.append(average_ranks(values))
    common=sorted(range(108),key=lambda i:sum(r[i] for r in ranks)/3)
    return per_seed,common


def verify_training_orders(path,seed,candidate,epochs,own_rank,common_rank):
    model,profile=CANDIDATES[candidate];rows=list(lines(path))
    require([r['epoch'] for r in rows]==list(range(1,11)),'Incomplete training order log')
    for item,epoch in zip(rows,epochs):
        ratio=min(1.,round(.15*epoch['epoch'],2)) if model=='cmerc' else 1.
        ranked=common_rank if profile=='curriculum_shared' else own_rank
        order=sorted(ranked[:int(ratio*108)]) if model=='cmerc' else list(range(108))
        require(item['seed']==seed and item['candidate']==candidate and item['train_order_sha256']==digest(order),'Training dialogue prefix/order changed')
        require(item['train_dialogues']==epoch['train_dialogues']==len(order) and item['course_ratio']==epoch['course_ratio']==ratio,'Curriculum exposure differs from frozen rule')
        require(item['shared_curriculum']==(profile=='curriculum_shared'),'Shared-curriculum routing changed')
    return sha(path)


def collect(private):
    private=Path(private);lock,histories,lock_sha=verify_execution_lock(private)
    gate=read(private/'SMOKE_GATE.json')
    require(gate['execution_lock_sha256']==lock_sha and len(gate['smoke_receipt_sha256'])==21,'All-case real smoke gate missing')
    for name,value in gate['smoke_receipt_sha256'].items():hash_file(name,value)
    rows=[];diagnostics=[];sources={};input_reference=None;shared=[];initial_states={}
    own_orders,common_order=curriculum_orders(histories)
    for seed in SEEDS:
        historical=histories[seed];old_case=Path(historical['case']);old_inputs=previous.public_input_manifest(read(old_case/'INPUT_MANIFEST.json'))
        require(input_reference is None or old_inputs==input_reference,'Seed cohorts or feature bytes differ')
        input_reference=old_inputs
        historical_config=read(old_case/'runs/cmerc/effective.json')['config']
        source_lock=read(Path(historical['source'])/'SOURCE_LOCK.json')
        for candidate,(model,profile) in CANDIDATES.items():
            case=case_path(private,seed,candidate);run=case/'runs'/model
            inputs=previous.public_input_manifest(read(case/'INPUT_MANIFEST.json'))
            require(inputs==old_inputs,'Candidate input cohort changed')
            config={**historical_config,'model':model,'epochs':10,'status':STATUS}
            expected={'source_lock_sha256':historical['source_lock_sha256'],'source_commit':historical['source_commit'],'input_sha256':digest(inputs),'config_sha256':digest(config),'test_labels_read':False,'execution_lock_sha256':lock_sha,'candidate':candidate,'profile':profile,'seed':seed,'pilot_epochs':10,'control_candidate':f'{model}_control'}
            selection=read(run/'selection.json');effective=read(run/'effective.json')
            initial=effective['initial_model_state_sha256']
            require(isinstance(initial,str) and len(initial)==64,'Initial model state signature missing')
            initial_key=(seed,model)
            require(initial_key not in initial_states or initial_states[initial_key]==initial,'Same-model/Seed initialization differs across factors')
            initial_states[initial_key]=initial
            expected.update(initial_model_state_sha256=initial,train_input_manifest_sha256=sha(case/'INPUT_MANIFEST.json'),historical_difficulty_path=str(old_case/'difficulty.json'),historical_difficulty_sha256=sha(old_case/'difficulty.json'))
            require(all(selection.get(k)==v and effective.get(k)==v for k,v in expected.items()),'Selection/effective execution binding changed')
            require(selection['dataset']=='IEMOCAP' and selection['objective']=='weighted_nll' and selection['model']==model and selection['status']==STATUS and selection['criterion']=='validation_weighted_f1','Selection condition changed')
            require(effective['config']==config and effective['started_from_baseline_weights'] is False,'Actual configuration or initialization policy changed')
            for name,key in (('effective.json','effective_config_sha256'),('epochs.jsonl','epochs_sha256'),('gradient_diagnostics.jsonl','diagnostics_sha256'),('checkpoint_best.pt','checkpoint_sha256'),('checkpoint_last.pt','last_checkpoint_sha256')):hash_file(run/name,selection[key])
            epochs=list(lines(run/'epochs.jsonl'))
            require(selection['epochs_completed']==10 and [e['epoch'] for e in epochs]==list(range(1,11)),'Same 10-epoch budget violated')
            values=[normalize_validation(e['validation']) for e in epochs]
            best=max(range(10),key=lambda i:values[i]['weighted_f1'])
            require(selection['selected_epoch']==best+1 and selection['selected_validation_weighted_f1']==values[best]['weighted_f1'],'Earliest maximum Validation W-F1 not selected')
            metrics=normalize_validation(selection['selected_validation']);check_replay(selection,epochs[best]['validation'])
            require(selection['optimizer_updates']==sum(e['optimizer_updates'] for e in epochs),'Optimizer update total changed')
            smoke_path=case/'smoke'/model/'smoke_receipt.json';smoke=read(smoke_path)
            hash_file(smoke_path,effective['smoke_receipt_sha256']);require(gate['smoke_receipt_sha256'].get(str(smoke_path))==sha(smoke_path),'Smoke gate does not contain this candidate')
            require(all(smoke.get(k)==v for k,v in expected.items()),'Smoke condition binding changed')
            require(smoke['config']==config and all(smoke.get(k) is True for k in ('finite_backward','restored_adam','restored_rng','restored_model_exactly','validation_replay_verified')),'Smoke restoration failed')
            hash_file(smoke_path.parent/'checkpoint_last.pt',smoke['checkpoint_sha256']);normalize_validation(smoke['validation']);check_replay(smoke)
            lineage=effective['difficulty'];require(lineage==selection['difficulty'],'Difficulty metadata differs')
            if model=='m3net':require(lineage is None,'M3Net must not use CMERC Difficulty')
            else:
                teacher=read(old_case/'runs/m3net/selection.json')
                require(lineage['sha256']==sha(old_case/'difficulty.json') and lineage['teacher_checkpoint_sha256']==teacher['checkpoint_sha256'] and lineage['source_seed']==seed and lineage['path']==str(old_case/'difficulty.json') and lineage['frozen_historical_teacher'] is True,'Historical same-Seed teacher changed')
                require(lineage['paired_m3net_selection_path']==str(old_case/'runs/m3net/selection.json'),'Paired Teacher selection changed')
                if profile=='curriculum_shared':
                    require(lineage['shared_difficulty_sha256']=={str(s):sha(Path(histories[s]['case'])/'difficulty.json') for s in SEEDS},'Shared curriculum sources changed')
                    require(lineage['shared_order_sha256']==digest(common_order),'Shared Difficulty average-rank order changed')
                    shared.append(lineage['shared_order_sha256'])
                else:require('shared_order_sha256' not in lineage,'Control curriculum contaminated with shared order')
            for phase,folder,result in (('smoke',smoke_path.parent,smoke),('train',run,selection)):
                receipt_path=folder/'execution_receipt.json';receipt=read(receipt_path)
                require(receipt['phase']==phase and receipt['binding']==expected and receipt['test_labels_read'] is False and receipt['result_sha256']==digest(result) and receipt['new_execution_code_sha256']==lock['new_files_sha256'],'Execution receipt changed')
                imports=receipt['runtime_imports'];require(imports['test_data_accessed'] is False and imports['project_module_count']==len(imports['project_modules'])>0,'Runtime provenance missing')
                require(all(source_lock['files_sha256'].get(v['path'])==v['sha256'] for v in imports['project_modules'].values()),'Runtime imported source outside historical lock')
                sources[str(receipt_path)]=sha(receipt_path)
            sources[str(run/'training_orders.jsonl')]=verify_training_orders(run/'training_orders.jsonl',seed,candidate,epochs,own_orders[seed],common_order)
            diag=audit_diagnostics(run/'gradient_diagnostics.jsonl',seed,candidate,epochs,config);diagnostics.extend(diag)
            for e in epochs:
                a=next(x for x in diag if x['epoch']==e['epoch'] and x['component']=='classification')
                require(a['supervised_utterances_sum']==e['train_supervised'] and a['real_utterances_sum']<=e['train_utterances'],'Train context/supervision counts mismatch')
                require(e['optimizer_updates']>0 and e['train_supervised']<=e['train_utterances'],'Invalid optimizer/support epoch')
            row={'dataset':'IEMOCAP','seed':seed,'candidate':candidate,'model':model,'profile':profile,'control_candidate':f'{model}_control','epochs_completed':10,'selected_epoch':best+1,'optimizer_updates':selection['optimizer_updates'],'canonical_rows':647,'known_rows':646,'unknown_context_rows':1,**metrics,'status':STATUS,'execution_lock_sha256':lock_sha,'source_lock_sha256':historical['source_lock_sha256'],'input_sha256':expected['input_sha256'],'config_sha256':expected['config_sha256'],'initial_model_state_sha256':initial,'selection_sha256':sha(run/'selection.json'),'checkpoint_sha256':selection['checkpoint_sha256'],'elapsed_seconds':selection['elapsed_seconds'],'max_peak_gpu_bytes':max(e['peak_gpu_bytes'] for e in epochs),'test_labels_read':False}
            for metric in METRICS:
                row['last_epoch_'+metric]=values[-1][metric]
                row['late_epochs_8_10_'+metric+'_mean']=statistics.fmean(v[metric] for v in values[7:10])
            rows.append(row)
            for path in (case/'INPUT_MANIFEST.json',run/'selection.json',run/'effective.json',run/'epochs.jsonl',run/'gradient_diagnostics.jsonl',smoke_path):sources[str(path)]=sha(path)
    require(len(set(shared))==1 and len(shared)==3,'Shared order differs across Seeds')
    require(len(rows)==21 and len(diagnostics)==870,'Incomplete declared training matrix')
    return {'results':rows,'diagnostics':diagnostics,'execution_lock':lock,'execution_lock_sha256':lock_sha,'private_receipts_sha256':sources,'input_manifest':input_reference,'shared_order_sha256':shared[0]}


def paired_summary(rows,candidate,reference,comparison_type):
    look={(r['seed'],r['candidate']):r for r in rows}
    require(set(look)=={(s,c) for s in SEEDS for c in CANDIDATES} and len(rows)==21,'All 21 cases required for paired comparisons')
    group=[look[s,candidate] for s in SEEDS];base=[look[s,reference] for s in SEEDS]
    require(all(r['epochs_completed']==b['epochs_completed']==10 and r['input_sha256']==b['input_sha256'] for r,b in zip(group,base)),'Paired budget or cohort differs')
    model,profile=CANDIDATES[candidate]
    out={'dataset':'IEMOCAP','comparison_type':comparison_type,'candidate':candidate,'reference_candidate':reference,'model':model,'profile':profile,'seed_count':3,'seeds':';'.join(map(str,SEEDS)),'epochs_per_seed':10,'status':STATUS}
    for metric in METRICS:
        value=[r[metric] for r in group];control=[r[metric] for r in base];delta=[a-b for a,b in zip(value,control)]
        out.update({metric+'_mean':statistics.fmean(value),metric+'_sd_ddof1':statistics.stdev(value),metric+'_reference_mean':statistics.fmean(control),metric+'_paired_delta_mean':statistics.fmean(delta),metric+'_paired_delta_sd_ddof1':statistics.stdev(delta),metric+'_paired_delta_by_seed_json':json.dumps(dict(zip(SEEDS,delta)),sort_keys=True),metric+'_improved_seeds':sum(x>0 if metric in HIGHER else x<0 for x in delta),metric+'_tied_seeds':sum(x==0 for x in delta),metric+'_worse_seeds':sum(x<0 if metric in HIGHER else x>0 for x in delta)})
    f=[a['weighted_f1']-b['weighted_f1'] for a,b in zip(group,base)]
    out['weighted_f1_dropped_seeds_json']=json.dumps([s for s,x in zip(SEEDS,f) if x<0])
    out['weighted_f1_delta_min_pp']=min(f)*100;out['weighted_f1_delta_max_pp']=max(f)*100
    out['mean_gate_pass']=out['weighted_f1_paired_delta_mean']>=0 and out['ece_paired_delta_mean']<0 and out['nll_paired_delta_mean']<0
    out['all_three_seed_joint_gate_pass']=all(a['weighted_f1']>=b['weighted_f1'] and a['ece']<b['ece'] and a['nll']<b['nll'] for a,b in zip(group,base))
    out['statistical_significance_claim']=False
    return out


def read_rng_evidence(path):
    if path is None:return None
    value=read(path);rows=value['rows']
    require(value['test_labels_read'] is False and value['test_forward_runs']==0 and value['per_sample_values_exported'] is False and value['optimizer_steps']==0 and value['all_flags_restored'] is True,'RNG probe changed forbidden scope or backend state')
    required={(p,c) for p in ('control','gru_native') for c in ('eval_no_grad','eval_with_grad','train_reset_rng','train_continuous_rng')}
    require(len(rows)==8 and {(r['profile'],r['condition']) for r in rows}==required,'Fixed-checkpoint probe condition grid changed')
    for row in rows:
        require(row['dataset']=='IEMOCAP' and row['model']=='cmerc' and row['seed']==20261203,'RNG probe scope is one CMERC checkpoint')
        require(row['status'] in ('measured','unsupported_backend_path'),'Unrecognized RNG probe status')
        for name in ('max_logit_difference','max_loss_difference','max_gradient_difference','max_gru_output_difference'):
            v=row.get(name)
            if v is not None:number(v,name,0)
        if row['status']=='unsupported_backend_path':require(row.get('max_gradient_difference') is None,'Unsupported gradient cannot be reported as measured zero')
        if row['status']=='measured':require(row['parameters_unchanged'] is True and row['teacher_unchanged'] is True,'Fixed-checkpoint state changed')
    return {'path':str(path),'sha256':sha(path),'rows':rows}


def tables(result,rng=None):
    rows=result['results']
    rng_rows=[]
    for model in ('m3net','cmerc'):
        for profile in ('control','gru_native'):
            row=paired_summary(rows,f'{model}_{profile}',f'{model}_control','within_model_gru_backend')
            observed=[r for r in rng['rows'] if r['profile']==profile] if rng is not None and model=='cmerc' else []
            row.update(fixed_checkpoint_probe_seed=20261203 if observed else '',fixed_checkpoint_probe_model='cmerc' if observed else '',fixed_checkpoint_probe_scope='one_frozen_checkpoint_not_three_seed_training' if observed else 'NOT_PROBED',fixed_checkpoint_probe_source_sha256=rng['sha256'] if observed else '',fixed_checkpoint_replay_rows_json=json.dumps(observed,sort_keys=True,allow_nan=False) if observed else '')
            rng_rows.append(row)
    rank=[]
    for profile in ('control','rank_mean','rank_matched'):
        row=paired_summary(rows,'cmerc_'+profile,'cmerc_control','within_model_ranking_normalization')
        row.update(ranking_definition={'control':'original_sum','rank_mean':'eligible_pair_mean','rank_matched':'eligible_pair_mean_times_reference'}[profile],reference_pairs=REFERENCE_PAIRS if profile=='rank_matched' else '',original_rank_coefficient=.005)
        rank.append(row)
    curriculum=[paired_summary(rows,'cmerc_'+p,'cmerc_control','within_model_curriculum') for p in ('control','curriculum_shared')]
    model=[paired_summary(rows,c,'m3net_control','cross_model_descriptive') for c,(m,p) in CANDIDATES.items() if m=='cmerc']
    model.append(paired_summary(rows,'cmerc_gru_native','m3net_gru_native','matched_backend_cross_model_descriptive'))
    return {'RNG_GRU_COMPARISON.csv':rng_rows,'RANKING_ABLATION.csv':rank,'CURRICULUM_ABLATION.csv':curriculum,'MODEL_PAIRED_COMPARISON.csv':model}


def csv_write(path,rows):
    require(rows and all(set(r)==set(rows[0]) for r in rows),'Inconsistent public CSV schema')
    with Path(path).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def publish(private,output,rng_evidence=None):
    result=collect(private);rng=read_rng_evidence(rng_evidence)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    require(not any((output/n).exists() for n in OUTPUTS),'Preserve existing Phase 2.4 aggregates')
    result['tables']=tables(result,rng)
    csv_write(output/'PER_SEED_METRICS.csv',result['results']);csv_write(output/'GRADIENT_DIAGNOSTICS.csv',result['diagnostics'])
    for name,rows in result['tables'].items():csv_write(output/name,rows)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private',required=True);p.add_argument('--output',required=True);p.add_argument('--rng-evidence')
    a=p.parse_args();r=publish(a.private,a.output,a.rng_evidence)
    print(json.dumps({'pilot_runs':len(r['results']),'epochs':210,'gradient_epoch_component_rows':len(r['diagnostics']),'execution_lock_sha256':r['execution_lock_sha256']}))

if __name__=='__main__':main()
