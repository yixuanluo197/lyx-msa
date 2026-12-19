"""Aggregate the six completed Phase 2.5 runs with signed historical M3Net references.

Only aggregate JSONL/CSV receipts are decoded. Checkpoint and historical Validation
prediction archives are verified by byte hashes without loading their contents.
All outputs contain aggregate metrics, support counts and provenance.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from baseline_protocol_repair import report as previous
from baseline_protocol_repair.provenance import verify_source
from experiments.baseline_retraining_20261214.phase2_4_training_repair.report import (
    require, read, lines, sha, digest, number, hash_file, normalize_validation,
    check_replay, csv_write, METRICS, HIGHER,
)
from experiments.baseline_retraining_20261214.phase2_5_iemocap_ranking_confirmation.pilot import (
    SEEDS, CANDIDATES, EPOCHS, STATUS, case_path, verify_lock, UUID,
)

HERE = Path(__file__).resolve().parent
PHASE22 = HERE.parent.parent/'baseline_retraining_20261211/phase2_2_seed_and_meld_visual'
PROFILES = {**CANDIDATES, 'm3net_frozen': ('m3net', 'frozen_phase2_2')}
LATE_START = 71
OUTPUTS = (
    'PER_SEED_METRICS.csv', 'PER_EPOCH_METRICS.csv', 'GRADIENT_DIAGNOSTICS.csv',
    'PAIRED_DIFFERENCES.csv', 'RANKING_CONFIRMATION.csv', 'DATA_SOURCE_MANIFEST.json',
    'FINAL_REPORT.md',
)

def audit_diagnostics(path,seed,candidate,epochs,config):
    model,profile=CANDIDATES[candidate]
    wanted={'classification','loss','rank','modal_contrast','context_contrast'}
    grouped=defaultdict(list);seen=set()
    for record in lines(path):
        require(all(record.get(k)==v for k,v in {'dataset':'IEMOCAP','model':model,'objective':'weighted_nll','seed':seed,'phase':'train','status':STATUS}.items()),'Diagnostic job binding changed')
        key=(record['epoch'],record['batch'],record['component'])
        require(key not in seen and key[0] in range(1,EPOCHS+1) and isinstance(key[1],int) and key[1]>0 and key[2] in wanted,'Duplicate or unsupported diagnostic row')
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
            multiplier=(1/pairs if pairs else 0.) if profile=='rank_mean' else 1.
            require(record['rank_multiplier']==multiplier,'Ranking multiplier changed')
            number(record['original_raw_rank_loss'],'Original ranking sum',0)
            require(math.isclose(record['original_raw_rank_loss']*multiplier,record['raw_loss'],rel_tol=3e-6,abs_tol=1e-6),'Original/effective ranking loss mismatch')
            original=record.get('original_raw_rank_gradient_l2')
            require(original is None if multiplier==0 else isinstance(original,(int,float)) and math.isfinite(original) and original>=0,'Missing original ranking gradient')
            if multiplier:require(math.isclose(original*multiplier,record['raw_gradient_l2'],rel_tol=1e-9,abs_tol=1e-10),'Original/effective ranking gradient mismatch')
        grouped[record['epoch'],component].append(record)
    result=[]
    for epoch in range(1,EPOCHS+1):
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


def verification_order(path, seed, candidate, epochs, rank):
    rows = list(lines(path))
    require([r['epoch'] for r in rows] == list(range(1,EPOCHS+1)), 'Incomplete training order log')
    for row, epoch in zip(rows,epochs):
        ratio = min(1., round(.15*epoch['epoch'],2))
        order = sorted(rank[:int(ratio*108)])
        require(row['seed'] == seed and row['candidate'] == candidate and
                row['train_order_sha256'] == digest(order), 'Training dialogue order changed')
        require(row['train_dialogues']==epoch['train_dialogues']==len(order) and
                row['course_ratio']==epoch['course_ratio']==ratio and
                row['shared_curriculum'] is False, 'Curriculum changed')
    return [r['train_order_sha256'] for r in rows]


def epoch_values(epochs, brier_required=True):
    require([e['epoch'] for e in epochs] == list(range(1,EPOCHS+1)), 'Incomplete 80-epoch curve')
    return [normalize_validation(e['validation']) if brier_required
            else normalize_historical(e['validation']) for e in epochs]


def normalize_historical(value):
    # Historical epoch records lack Brier. Use the existing exact confusion checks
    # while preserving the missing metric as an empty value in exported curves.
    checked = normalize_validation({**value, 'brier': 0.})
    checked['brier_multiclass'] = ''
    return checked


def curve_row(seed, candidate, epoch, metrics, selected):
    model, profile = PROFILES[candidate]
    train = epoch['train']
    return {
        'dataset': 'IEMOCAP', 'seed': seed, 'candidate': candidate, 'model': model,
        'profile': profile, 'epoch': epoch['epoch'], 'selected': selected,
        **metrics,
        **{'train_'+name: train.get(name,'') for name in
           ('classification','rank','modal_contrast','context_contrast','loss')},
        **{name: epoch[name] for name in
           ('train_dialogues','train_utterances','train_supervised','course_ratio',
            'optimizer_updates','epoch_seconds','peak_gpu_bytes','peak_gpu_reserved_bytes')},
        'status': STATUS if model == 'cmerc' else 'REUSED_FROZEN_PHASE2_2',
    }


def selected_row(seed, candidate, selection, epochs, values, metrics, hashes):
    model, profile = PROFILES[candidate]
    row = {
        'dataset': 'IEMOCAP', 'seed': seed, 'candidate': candidate, 'model': model,
        'profile': profile, 'epochs_completed': EPOCHS,
        'selected_epoch': selection['selected_epoch'], 'optimizer_updates': selection['optimizer_updates'],
        'canonical_rows': 647, 'known_rows': 646, 'unknown_context_rows': 1,
        **metrics, **hashes, 'elapsed_seconds': selection['elapsed_seconds'],
        'max_peak_gpu_bytes': max(e['peak_gpu_bytes'] for e in epochs),
        'test_labels_read': False,
        'status': STATUS if model == 'cmerc' else 'REUSED_FROZEN_PHASE2_2',
    }
    for metric in METRICS:
        row['last_epoch_'+metric] = values[-1][metric]
        tail = [v[metric] for v in values[LATE_START-1:]]
        row[f'late_epochs_{LATE_START}_{EPOCHS}_{metric}_mean'] = (
            statistics.fmean(tail) if all(isinstance(v,(int,float)) for v in tail) else '')
    return row


def historical_rows():
    path = PHASE22/'IEMOCAP_PER_SEED_RESULTS.csv'
    manifest = read(PHASE22/'SHA256_MANIFEST.json')
    hash_file(path, manifest['public_files_sha256'][path.name])
    with path.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['dataset']=='IEMOCAP'
                and r['model']=='m3net' and int(r['seed']) in SEEDS]
    require(len(rows)==3 and {int(r['seed']) for r in rows}==set(SEEDS),
            'Signed historical M3Net Seed grid incomplete')
    return {int(r['seed']): r for r in rows}


def historical_m3net(seed, case, source_lock_hash, reference, input_hash):
    run = case/'runs/m3net'
    selection = read(run/'selection.json')
    config = read(run/'effective.json')['config']
    require(selection['dataset']=='IEMOCAP' and selection['objective']=='weighted_nll'
            and selection['model']=='m3net' and selection['seed']==seed and
            selection['test_labels_read'] is False and selection['criterion']=='validation_weighted_f1'
            and selection['input_sha256']==input_hash and
            selection['source_lock_sha256']==source_lock_hash
            and selection['epochs_completed']==EPOCHS, 'Historical M3Net lineage/scope mismatch')
    require(reference['split']=='validation' and reference['test_labels_read']=='False'
            and reference['technical_fault_proven']=='False'
            and reference['valid_for_primary_analysis']=='True', 'Historical M3Net invalid')
    for field in ('checkpoint_sha256','source_lock_sha256','config_sha256','input_sha256'):
        require(reference[field]==selection[field], f'Historical M3Net {field} differs from public record')
    for file,expected in (
        ('selection.json',reference['selection_sha256']),
        ('effective.json',selection['effective_config_sha256']),
        ('epochs.jsonl',selection['epochs_sha256']),
        ('checkpoint_best.pt',selection['checkpoint_sha256']),
        ('validation_predictions.npz',reference['prediction_cache_sha256']),
    ):
        hash_file(run/file,expected)
    require(config['model']=='m3net' and config['epochs']==EPOCHS and config['seed']==seed
            and config['test_labels_read'] is False and digest(config)==selection['config_sha256'],
            'Historical M3Net configuration changed')
    epochs=list(lines(run/'epochs.jsonl'))
    values=epoch_values(epochs,brier_required=False)
    best=max(range(EPOCHS),key=lambda i:values[i]['weighted_f1'])
    require(selection['selected_epoch']==best+1==int(reference['selected_epoch'])
            and selection['selected_validation_weighted_f1']==values[best]['weighted_f1'],
            'Historical M3Net selection differs from earliest maximum')
    previous._replay_certificate(selection,epochs[best]['validation'])
    metrics=normalize_validation({**selection['selected_validation'],
                                  'brier_multiclass':float(reference['brier_multiclass'])})
    require(all(math.isclose(metrics[k],float(reference[k]),rel_tol=0,abs_tol=1e-12)
                for k in METRICS), 'Historical M3Net metrics differ from public record')
    hashes={
        'input_sha256':input_hash,
        'source_lock_sha256':source_lock_hash,
        'config_sha256':selection['config_sha256'],
        'selection_sha256':reference['selection_sha256'],
        'checkpoint_sha256':selection['checkpoint_sha256'],
        'initial_model_state_sha256':'',
        'execution_lock_sha256':'',
    }
    return selected_row(seed,'m3net_frozen',selection,epochs,values,metrics,hashes), [
        curve_row(seed,'m3net_frozen',e,v,i==best) for i,(e,v) in enumerate(zip(epochs,values))]


def collect(private):
    private=Path(private)
    lock=verify_lock(private)
    lock_sha=sha(private/'EXECUTION_LOCK.json')
    require(lock['test_prohibited'] is True and lock['status']==STATUS, 'Execution scope changed')
    gate=read(private/'SMOKE_GATE.json')
    require(gate['execution_lock_sha256']==lock_sha and len(gate['smoke_receipt_sha256'])==6,
            'Six-case smoke gate missing')
    for name,expected in gate['smoke_receipt_sha256'].items():
        hash_file(name,expected)
    historical_public=historical_rows()
    results=[];curves=[];diagnostics=[];sources={};input_reference=None
    for seed in SEEDS:
        historical=lock['history'][str(seed)]
        old_case=Path(historical['case'])
        source_lock=verify_source(Path(historical['source']))
        require(source_lock['git_commit']==historical['source_commit'],'Historical commit changed')
        old_inputs=previous.public_input_manifest(read(old_case/'INPUT_MANIFEST.json'))
        require(input_reference is None or input_reference==old_inputs,'Seed cohorts or features differ')
        input_reference=old_inputs
        input_hash=digest(old_inputs)
        old_config=read(old_case/'runs/cmerc/effective.json')['config']
        teacher=read(old_case/'runs/m3net/selection.json')
        hist_row,hist_curves=historical_m3net(seed,old_case,historical['source_lock_sha256'],
                                            historical_public[seed],input_hash)
        results.append(hist_row);curves.extend(hist_curves)
        for p in (old_case/'runs/m3net/epochs.jsonl',old_case/'runs/m3net/effective.json',
                  old_case/'runs/m3net/validation_predictions.npz'):
            sources[str(p)]=sha(p)
        table=read(old_case/'difficulty.json')
        require(table['role']=='train' and table['seed']==seed and table['test_labels_read'] is False
                and table['unknown_supervised_rows']==0 and table['context_rows']==5163
                and table['known_supervised_rows']==5112, 'Frozen Train Difficulty scope changed')
        dialogues=table['dialogues']
        require(len(dialogues)==len({r['id'] for r in dialogues})==108, 'Dialogue list changed')
        rank=sorted(range(108),key=lambda i:number(dialogues[i]['difficulty'],'Train difficulty'))
        initial_states=[];order_digests=[]
        for candidate,(model,profile) in CANDIDATES.items():
            case=case_path(private,seed,candidate)
            run=case/'runs'/model
            inputs=previous.public_input_manifest(read(case/'INPUT_MANIFEST.json'))
            require(inputs==old_inputs,'Input cohort changed')
            config={**old_config,'model':model,'epochs':EPOCHS,'status':STATUS}
            selection=read(run/'selection.json');effective=read(run/'effective.json')
            initial=effective['initial_model_state_sha256']
            require(isinstance(initial,str) and len(initial)==64,'Initial model signature missing')
            initial_states.append(initial)
            expected={
                'source_lock_sha256':historical['source_lock_sha256'],
                'source_commit':historical['source_commit'],
                'input_sha256':input_hash,'config_sha256':digest(config),
                'test_labels_read':False,'execution_lock_sha256':lock_sha,
                'candidate':candidate,'profile':profile,'seed':seed,'pilot_epochs':EPOCHS,
                'control_candidate':'cmerc_control','initial_model_state_sha256':initial,
                'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json'),
                'historical_difficulty_path':str(old_case/'difficulty.json'),
                'historical_difficulty_sha256':sha(old_case/'difficulty.json'),
            }
            require(all(selection.get(k)==v and effective.get(k)==v for k,v in expected.items()),
                    'Selection/effective execution binding changed')
            require(selection['dataset']=='IEMOCAP' and selection['objective']=='weighted_nll'
                    and selection['model']==model and selection['status']==STATUS
                    and selection['criterion']=='validation_weighted_f1', 'Selection condition changed')
            require(effective['config']==config and effective['started_from_baseline_weights'] is False,
                    'Actual configuration or initialization changed')
            for name,key in (('effective.json','effective_config_sha256'),('epochs.jsonl','epochs_sha256'),
                             ('gradient_diagnostics.jsonl','diagnostics_sha256'),
                             ('checkpoint_best.pt','checkpoint_sha256'),('checkpoint_last.pt','last_checkpoint_sha256')):
                hash_file(run/name,selection[key])
            epochs=list(lines(run/'epochs.jsonl'))
            values=epoch_values(epochs)
            best=max(range(EPOCHS),key=lambda i:values[i]['weighted_f1'])
            require(selection['epochs_completed']==EPOCHS and selection['selected_epoch']==best+1
                    and selection['selected_validation_weighted_f1']==values[best]['weighted_f1'],
                    'Earliest maximum W-F1 not selected')
            metrics=normalize_validation(selection['selected_validation'])
            check_replay(selection,epochs[best]['validation'])
            require(selection['optimizer_updates']==sum(e['optimizer_updates'] for e in epochs),
                    'Optimizer update count changed')
            smoke_path=case/'smoke'/model/'smoke_receipt.json'
            smoke=read(smoke_path)
            hash_file(smoke_path,effective['smoke_receipt_sha256'])
            require(gate['smoke_receipt_sha256'].get(str(smoke_path))==sha(smoke_path),
                    'Candidate smoke missing from gate')
            require(all(smoke.get(k)==v for k,v in expected.items()) and smoke['config']==config,
                    'Smoke condition binding changed')
            require(all(smoke.get(k) is True for k in ('finite_backward','restored_adam',
                    'restored_rng','restored_model_exactly','validation_replay_verified')),
                    'Smoke restoration failed')
            hash_file(smoke_path.parent/'checkpoint_last.pt',smoke['checkpoint_sha256'])
            normalize_validation(smoke['validation']);check_replay(smoke)
            lineage=effective['difficulty']
            require(lineage==selection['difficulty'] and lineage['sha256']==sha(old_case/'difficulty.json')
                    and lineage['teacher_checkpoint_sha256']==teacher['checkpoint_sha256']
                    and lineage['source_seed']==seed and lineage['path']==str(old_case/'difficulty.json')
                    and lineage['frozen_historical_teacher'] is True
                    and lineage['paired_m3net_selection_path']==str(old_case/'runs/m3net/selection.json')
                    and 'shared_order_sha256' not in lineage, 'Historical same-Seed Difficulty changed')
            for phase,folder,result in (('smoke',smoke_path.parent,smoke),('train',run,selection)):
                receipt_path=folder/'execution_receipt.json'
                receipt=read(receipt_path)
                require(receipt['phase']==phase and receipt['binding']==expected
                        and receipt['test_labels_read'] is False and receipt['result_sha256']==digest(result)
                        and receipt['new_execution_code_sha256']==lock['new_files_sha256'],
                        'Execution receipt changed')
                require(receipt['gpu']['uuid']==UUID and receipt['gpu']['host_index']==0
                        and receipt['gpu']['name']=='NVIDIA TITAN Xp', 'GPU binding changed')
                imports=receipt['runtime_imports']
                require(imports['test_data_accessed'] is False
                        and imports['project_module_count']==len(imports['project_modules'])>0,
                        'Runtime provenance missing')
                require(all(source_lock['files_sha256'].get(v['path'])==v['sha256']
                            for v in imports['project_modules'].values()),
                        'Runtime imported source outside historical lock')
                sources[str(receipt_path)]=sha(receipt_path)
            order_path=run/'training_orders.jsonl'
            order_digests.append(verification_order(order_path,seed,candidate,epochs,rank))
            sources[str(order_path)]=sha(order_path)
            diag=audit_diagnostics(run/'gradient_diagnostics.jsonl',seed,candidate,epochs,config)
            diagnostics.extend(diag)
            for epoch in epochs:
                classification=next(r for r in diag if r['epoch']==epoch['epoch']
                                    and r['component']=='classification')
                require(classification['supervised_utterances_sum']==epoch['train_supervised']
                        and classification['real_utterances_sum']<=epoch['train_utterances']
                        and epoch['optimizer_updates']>0 and epoch['train_supervised']<=epoch['train_utterances'],
                        'Canonical Train support disagrees')
            hashes={
                'input_sha256':input_hash,'source_lock_sha256':historical['source_lock_sha256'],
                'config_sha256':expected['config_sha256'],'selection_sha256':sha(run/'selection.json'),
                'checkpoint_sha256':selection['checkpoint_sha256'],'initial_model_state_sha256':initial,
                'execution_lock_sha256':lock_sha,
            }
            results.append(selected_row(seed,candidate,selection,epochs,values,metrics,hashes))
            curves.extend(curve_row(seed,candidate,e,v,i==best)
                          for i,(e,v) in enumerate(zip(epochs,values)))
            for p in (case/'INPUT_MANIFEST.json',run/'selection.json',run/'effective.json',
                      run/'epochs.jsonl',run/'gradient_diagnostics.jsonl',smoke_path):
                sources[str(p)]=sha(p)
        require(len(set(initial_states))==1 and order_digests[0]==order_digests[1],
                'Same-Seed initialization or Training order differs')
    require(len(results)==9 and len(curves)==720 and len(diagnostics)==2400,
            'Incomplete confirmation matrix')
    historical_source=PHASE22/'IEMOCAP_PER_SEED_RESULTS.csv'
    return {
        'results':results,'curves':curves,'diagnostics':diagnostics,
        'source_manifest':{
            'schema':'phase2_5_validation_only_v1','status':STATUS,
            'execution_lock':lock,'execution_lock_sha256':lock_sha,
            'smoke_gate_sha256':sha(private/'SMOKE_GATE.json'),
            'private_receipts_sha256':sources,'aggregate_input_manifest':input_reference,
            'phase2_2_results_sha256':sha(historical_source),
            'phase2_2_manifest_sha256':sha(PHASE22/'SHA256_MANIFEST.json'),
            'train_runs':6,'train_epochs':480,'historical_m3net_runs':3,
            'test_labels_read':False,'test_forward_runs':0,'m3net_retrained':False,
        },
    }


def comparisons(rows):
    look={(r['seed'],r['candidate']):r for r in rows}
    require(len(rows)==9 and set(look)=={(s,c) for s in SEEDS for c in PROFILES},
            'Complete nine-case comparison required')
    pairs=[];summaries=[]
    for candidate,reference in (('cmerc_rank_mean','cmerc_control'),
                                ('cmerc_rank_mean','m3net_frozen'),('cmerc_control','m3net_frozen')):
        group=[look[s,candidate] for s in SEEDS]
        base=[look[s,reference] for s in SEEDS]
        require(all(a['epochs_completed']==b['epochs_completed']==EPOCHS
                    and a['input_sha256']==b['input_sha256'] for a,b in zip(group,base)),
                    'Matched budget or input cohort differs')
        summary={'dataset':'IEMOCAP','candidate':candidate,'reference':reference,'seeds':3}
        for name in METRICS:
            a=[r[name] for r in group];b=[r[name] for r in base]
            d=[x-y for x,y in zip(a,b)]
            sign=1 if name in HIGHER else -1
            summary.update({
                name+'_mean':statistics.fmean(a),name+'_sd_ddof1':statistics.stdev(a),
                name+'_reference_mean':statistics.fmean(b),name+'_reference_sd_ddof1':statistics.stdev(b),
                name+'_paired_delta_mean':statistics.fmean(d),name+'_paired_delta_sd_ddof1':statistics.stdev(d),
                name+'_improved_seeds':sum(sign*x>0 for x in d),
                name+'_tied_seeds':sum(x==0 for x in d),name+'_worse_seeds':sum(sign*x<0 for x in d),
            })
        for a,b in zip(group,base):
            row={'dataset':'IEMOCAP','seed':a['seed'],'candidate':candidate,'reference':reference,
                 'candidate_selected_epoch':a['selected_epoch'],'reference_selected_epoch':b['selected_epoch']}
            for name in METRICS:
                row[f'{name}_candidate']=a[name];row[f'{name}_reference']=b[name]
                row[f'{name}_delta']=a[name]-b[name]
            pairs.append(row)
        summary['weighted_f1_min_paired_delta_pp']=100*min(a['weighted_f1']-b['weighted_f1']
                                                         for a,b in zip(group,base))
        summaries.append(summary)
    return pairs,summaries


def gates(summaries):
    by_ref={r['reference']:r for r in summaries if r['candidate']=='cmerc_rank_mean'}
    control=by_ref['cmerc_control'];m3=by_ref['m3net_frozen']
    return {
        'W-F1 均值不低于原始 CMERC':control['weighted_f1_paired_delta_mean']>=0,
        'ECE15 均值低于原始 CMERC':control['ece_paired_delta_mean']<0,
        'ECE15 均值低于同 Seed M³Net':m3['ece_paired_delta_mean']<0,
        '至少 2/3 Seed 的 ECE15 低于原始 CMERC':control['ece_improved_seeds']>=2,
        '至少 2/3 Seed 的 ECE15 低于同 Seed M³Net':m3['ece_improved_seeds']>=2,
        'NLL 均值不高于原始 CMERC':control['nll_paired_delta_mean']<=0,
        'NLL 均值不高于同 Seed M³Net':m3['nll_paired_delta_mean']<=0,
    }


def mean_sd(value, scale=1):
    return f'{statistics.fmean(value)*scale:.3f} ± {statistics.stdev(value)*scale:.3f}'


def weighted_batch_mean(rows,key):
    valid=[r for r in rows if isinstance(r[key+'_mean'],(int,float))]
    count_key=key+'_defined_batch_components'
    weights=[r.get(count_key,r['batch_components']) for r in valid]
    require(sum(weights)>0,'Missing observed gradient geometry')
    return sum(r[key+'_mean']*w for r,w in zip(valid,weights))/sum(weights)


def render_report(result,pairs,summaries):
    group={candidate:[r for r in result['results'] if r['candidate']==candidate] for candidate in PROFILES}
    control,m3=[r for r in summaries if r['candidate']=='cmerc_rank_mean']
    criteria=gates(summaries)
    condition_name={'cmerc_control':'CMERC Ranking 求和','cmerc_rank_mean':'CMERC Ranking 平均',
                    'm3net_frozen':'M³Net Phase 2.2'}
    out=[
        '# Phase 2.5 IEMOCAP Ranking 完整训练确认',
        '',
        '固定自建 D 特征、三个 Seed（20261203、20261205、20261207）。本轮六个 CMERC 条件'
        '完成 80 轮训练，共 480 轮。两个 Ranking 条件均从同 Seed 初始化开始，使用同 Seed '
        '历史 M³Net 的 Train-only Difficulty、原始 cuDNN GRU、原 Curriculum 及其他损失配置。'
        '六个训练条件的真实 Smoke 和 Checkpoint 恢复检查均通过。同 Seed 的初始权重签名'
        '和每轮训练对话顺序签名一致。第 7 轮起 Curriculum 覆盖全部 108 个 Train 对话。'
        '保留原有 Validation W-F1 最早最大值选模。',
        '',
        'Canonical Train 保留 5163 条上下文、5112 条已知标签监督。Validation 647 条上下文、'
        '646 条已知标签计分。本轮 M³Net 直接复用 Phase 2.2 对应 Seed 的选中 Checkpoint '
        '及历史 Validation 聚合指标，含已签名的多类 Brier。原始 CMERC 对照为本轮新训练的同预算求和条件。三份历史选模记录、'
        '配置、Checkpoint、Validation prediction cache 字节哈希均与已发布证据相符。',
        '',
        '## Validation 主结果',
        '',
        '三个 Seed 的均值 ± 样本标准差。Accuracy、W-F1、Macro-F1、ECE15 用百分数表示，'
        'NLL 和多类 Brier 按原尺度。三个 Seed 共享同一组话语，以下为描述性配对结果。',
        '',
        '| 条件 | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ('m3net_frozen','cmerc_control','cmerc_rank_mean'):
        cells=[mean_sd([r[k] for r in group[name]],1 if k in ('nll','brier_multiclass') else 100)
               for k in METRICS]
        out.append('| '+' | '.join([condition_name[name],*cells])+' |')
    out.extend(['','### 逐 Seed 结果','','| Seed | 条件 | 最佳 Epoch | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |',
                '|---:|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in result['results']:
        cells=[f'{row[k]*(1 if k in ("nll","brier_multiclass") else 100):.4f}' for k in METRICS]
        out.append('| '+' | '.join([str(row['seed']),condition_name[row['candidate']],
                                    str(row['selected_epoch']),*cells])+' |')
    out.extend(['','### 同 Seed 配对差异','','下列差值均为 Ranking 平均减参考条件。'
                'W-F1 为正值表示改善，ECE15、NLL、Brier 为负值表示改善。'
                'W-F1 和 ECE15 差值单位为百分点。','','| Seed | 参考 | Δ W-F1 | Δ ECE15 | Δ NLL | Δ Brier |',
                '|---:|---|---:|---:|---:|---:|'])
    for row in pairs:
        if row['candidate']!='cmerc_rank_mean':continue
        out.append(f"| {row['seed']} | {condition_name[row['reference']]} | "
                   f"{row['weighted_f1_delta']*100:+.4f} | {row['ece_delta']*100:+.4f} | "
                   f"{row['nll_delta']:+.6f} | {row['brier_multiclass_delta']:+.6f} |")
    out.extend(['','## 预设指标核对',''])
    out.extend(f"- {name} — {'达到' if passed else '未达到'}" for name,passed in criteria.items())
    for row in (control,m3):
        out.append(f"- 相对 {condition_name[row['reference']]}，ECE15 有 "
                   f"{row['ece_improved_seeds']}/3 Seed 改善，NLL 有 {row['nll_improved_seeds']}/3 Seed 改善，"
                   f"W-F1 最小配对差为 {row['weighted_f1_min_paired_delta_pp']:+.3f} 个百分点。")
    out.extend(['','## 梯度与有效监督对','',
                '梯度覆盖所有可训练模型参数。每个 optimizer update 记录各有效损失分项'
                '梯度向量的范数、分项余弦和有符号总梯度投影。原求和梯度范数由有效 Ranking 梯度与归一化系数换算；公开 CSV 按 Epoch 汇总。'
                '表中统计为三个 Seed 全部训练批次的加权均值，余弦在有效范数非零的批次计算。'
                'Ranking 平均在五视图合格监督对总数上归一化，含 hinge 为零的合格对，'
                '保留原 Ranking 系数 0.005。MSCL 和 CSCL 系数均为 0.05。','',
                '| 条件 | 批次数 | 合格监督对/批 | Ranking 加权梯度 L2 | Ranking/总梯度 L2 | Ranking 投影份额 | 分类与 Ranking 余弦 |',
                '|---|---:|---:|---:|---:|---:|---:|'])
    for name in CANDIDATES:
        rank=[r for r in result['diagnostics'] if r['candidate']==name and r['component']=='rank']
        total=[r for r in result['diagnostics'] if r['candidate']==name and r['component']=='loss']
        batch_count=sum(r['batch_components'] for r in rank)
        support=sum(r['eligible_samples_sum'] for r in rank)/batch_count
        out.append(f'| {condition_name[name]} | {batch_count} | {support:.1f} | '
                   f'{weighted_batch_mean(rank,"scaled_gradient_l2"):.5f} | '
                   f'{weighted_batch_mean(total,"rank_scaled_to_total_norm_ratio"):.5f} | '
                   f'{weighted_batch_mean(total,"rank_signed_total_projection_share"):.5f} | '
                   f'{weighted_batch_mean(total,"cosine_classification__rank"):.5f} |')
    residual=max(r['total_vector_decomposition_relative_residual_max'] for r in result['diagnostics']
                 if r['component']=='loss')
    out.extend(['',
                f'分项加权向量之和对总梯度的最大相对分解残差为 {residual:.3e}。'
                '全部分项梯度和损失有限、未知标签监督对数为零、梯度查询未改变记录的 RNG 状态。'
                'Phase 2.4 已观察到原始 cuDNN GRU 与 CUDA 图累加的重放差异，本轮保持这些历史路径和 RNG 策略，以新训练求和对照开展配对比较。',
                '',
                '## 末段稳定性与成本',
                '',
                '末段预设为 71–80 轮。每个 Seed 先取该区间的均值，再对三个 Seed 汇总。'
                '耗时为整个训练阶段测量值，受历史本地 GPU 上最多两个并行任务影响。',
                '',
                '| 条件 | 末段 W-F1 (%) | 末段 ECE15 (%) | 末段 NLL | 训练时长中位数 (秒) |',
                '|---|---:|---:|---:|---:|'])
    for name in ('m3net_frozen','cmerc_control','cmerc_rank_mean'):
        vals=group[name]
        out.append(f'| {condition_name[name]} | '
                   f'{mean_sd([r["late_epochs_71_80_weighted_f1_mean"] for r in vals],100)} | '
                   f'{mean_sd([r["late_epochs_71_80_ece_mean"] for r in vals],100)} | '
                   f'{mean_sd([r["late_epochs_71_80_nll_mean"] for r in vals])} | '
                   f'{statistics.median(r["elapsed_seconds"] for r in vals):.2f} |')
    out.extend(['','## 判断',''])
    out.append(f"Ranking 平均相对原始求和的 W-F1 提高 "
               f"{control['weighted_f1_paired_delta_mean']*100:+.3f} 个百分点"
               f"（{control['weighted_f1_improved_seeds']}/3 Seed），"
               f"相对历史 M³Net 差值为 {m3['weighted_f1_paired_delta_mean']*100:+.3f} 个百分点。"
               f"ECE15 相对求和的均值变化为 {control['ece_paired_delta_mean']*100:+.3f} 个百分点，"
               f"相对 M³Net 为 {m3['ece_paired_delta_mean']*100:+.3f} 个百分点。"
               f"NLL 相对求和的均值变化为 {control['nll_paired_delta_mean']:+.4f}，"
               f"相对 M³Net 为 {m3['nll_paired_delta_mean']:+.4f}。"
               f"多类 Brier 相对求和的均值变化为 {control['brier_multiclass_paired_delta_mean']:+.4f}"
               f"（{control['brier_multiclass_improved_seeds']}/3 Seed）。"
               "归一化明显抑制 Ranking 的梯度主导作用，完整训练的分类效果和校准表现据此分别评估。")

    dropped=[r for r in pairs if r['candidate']=='cmerc_rank_mean' and r['reference']=='cmerc_control'
             and r['weighted_f1_delta']<0]
    if dropped:
        out.append('相对原始 CMERC，Ranking 平均在 '+ '、'.join(
            f'Seed {r["seed"]} 下降 {-100*r["weighted_f1_delta"]:.3f} 个百分点' for r in dropped)
            +'。这些逐 Seed 实测差值应纳入是否保留该候选的判断。')
    else:
        out.append('三个 Seed 的 Ranking 平均均保持了原始 CMERC 的 W-F1。')
    if all(criteria.values()) and not dropped:
        out.append('Ranking 平均通过预设指标并在三个 Seed 保持分类性能，值得成为新的正式候选。')
    elif all(criteria.values()):
        out.append('Ranking 平均通过均值和 ECE15 跨 Seed 门槛，但逐 Seed 分类结果出现退化。'
                   '本轮证据支持保留受控候选，需评估上述退化幅度后决定正式采用。')
    else:
        out.append('Ranking 平均尚未通过完整验收条件，当前不支持将其提升为新的正式训练候选。'
                   '保留原始 Ranking 求和协议及本次实验结果，便于追踪性能与校准之间的变化。')
    out.extend(['','## 证据与复现','','逐 Seed 和逐 Epoch 指标、梯度统计及直接配对差异见以下文件。','',
                '- [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)',
                '- [PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)',
                '- [TRAINING_CURVES.svg](TRAINING_CURVES.svg)',
                '- [GRADIENT_DIAGNOSTICS.csv](GRADIENT_DIAGNOSTICS.csv)',
                '- [PAIRED_DIFFERENCES.csv](PAIRED_DIFFERENCES.csv)',
                '- [RANKING_CONFIRMATION.csv](RANKING_CONFIRMATION.csv)',
                '- [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)',
                '',
                '历史 M³Net 每轮日志没有多类 Brier，以空字段表示该历史曲线缺测；已选 '
                'Checkpoint 的 Brier 来自 Phase 2.2 签名聚合记录。CMERC 两组的 80 轮曲线'
                '均包含完整 Brier。训练、选模、比较仅使用 Train 和 Validation。',
    ])
    out.extend(['','```bash',
        'export CUDA_DEVICE_ORDER=PCI_BUS_ID',
        'export CUDA_VISIBLE_DEVICES=GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248',
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1',
        'env_root=/data2/yb/conda_envs/cmerc-xp-repro',
        'export LD_LIBRARY_PATH="$env_root/lib/python3.10/site-packages/nvidia/cusparse/lib:$env_root/lib"',
        'py="$env_root/bin/python"',
        'task=experiments/baseline_retraining_20261214/phase2_5_iemocap_ranking_confirmation',
        '"$py" -B "$task/pilot.py" --phase freeze --private "$private"',
        '"$py" -B "$task/pilot.py" --phase smoke --schedule --workers 2 --private "$private"',
        '"$py" -B "$task/pilot.py" --phase train --schedule --workers 2 --private "$private"',
        'PYTHONPATH="$PWD" "$py" -B "$task/report.py" --private "$private" --output "$output"',
        'PYTHONPATH="$PWD" python -B "$task/report.py" --plot-only --output "$output"',
        '```','','复现时 private 和 output 参数均指向新的工作目录。'])
    return '\n'.join(out)+'\n'


def publish(private,output):
    output=Path(output)
    require(not any((output/name).exists() for name in OUTPUTS),'Preserve existing Phase 2.5 aggregates')
    result=collect(private)
    pairs,summaries=comparisons(result['results'])
    output.mkdir(parents=True,exist_ok=True)
    csv_write(output/'PER_SEED_METRICS.csv',result['results'])
    csv_write(output/'PER_EPOCH_METRICS.csv',result['curves'])
    csv_write(output/'GRADIENT_DIAGNOSTICS.csv',result['diagnostics'])
    csv_write(output/'PAIRED_DIFFERENCES.csv',pairs)
    csv_write(output/'RANKING_CONFIRMATION.csv',summaries)
    (output/'DATA_SOURCE_MANIFEST.json').write_text(json.dumps(result['source_manifest'],indent=2,allow_nan=False)+'\n')
    (output/'FINAL_REPORT.md').write_text(render_report(result,pairs,summaries))
    return result



def plot_curves(output):
    """Render aggregate curves using the installed analysis Matplotlib runtime."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output=Path(output)
    path=output/'TRAINING_CURVES.svg'
    require(not path.exists(),'Preserve existing Phase 2.5 curve figure')
    with (output/'PER_EPOCH_METRICS.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    with (output/'PER_SEED_METRICS.csv').open(newline='') as stream:
        best={(int(r['seed']),r['candidate']):r for r in csv.DictReader(stream)}
    palette={'m3net_frozen':('#505d70','M3Net (archived)','--'),
             'cmerc_control':('#BD4F28','CMERC Ranking sum','-'),
             'cmerc_rank_mean':('#007E87','CMERC Ranking mean','-')}
    metrics=[('weighted_f1','Weighted F1 (%)',100),('ece','ECE15 (%)',100),
             ('nll','NLL',1),('brier_multiclass','Multiclass Brier',1)]
    figure,axes=plt.subplots(3,4,figsize=(12,8),sharex=True,layout='constrained')
    matplotlib.rcParams['svg.fonttype']='none'
    for i,seed in enumerate(SEEDS):
        for j,(metric,label,scale) in enumerate(metrics):
            axis=axes[i,j]
            for candidate,(color,legend,style) in palette.items():
                series=[r for r in rows if int(r['seed'])==seed and r['candidate']==candidate]
                series.sort(key=lambda r:int(r['epoch']))
                observed=[(int(r['epoch']),float(r[metric])*scale) for r in series if r[metric]!='']
                if observed:
                    epochs,values=zip(*observed)
                    axis.plot(epochs,values,color=color,linestyle=style,linewidth=1.15)
                selected=best[seed,candidate]
                axis.scatter(int(selected['selected_epoch']),float(selected[metric])*scale,
                             marker='o',s=21,facecolor='white',edgecolor=color,linewidth=.9,zorder=4)
            axis.grid(axis='y',color='#e4e7e9',linewidth=.65)
            axis.spines[['top','right']].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.set_xlim(1,80)
            if i==0:axis.set_title(label,fontsize=11,pad=10)
            if j==0:axis.set_ylabel(f'Seed {seed}',fontsize=9)
            if i==2:axis.set_xlabel('Epoch',fontsize=9)
    handles=[Line2D([0],[0],color=c,linestyle=style,label=label)
             for c,label,style in palette.values()]
    handles.append(Line2D([0],[0],marker='o',linestyle='None',markeredgecolor='black',
                          markerfacecolor='white',label='Selected by W-F1'))
    figure.legend(handles=handles,loc='outside upper center',ncols=4,frameon=False,fontsize=9)
    figure.suptitle('IEMOCAP Validation trajectories | 80 epochs',fontsize=13)
    figure.supxlabel('Archived M3Net Brier available only at selected checkpoint.',fontsize=8)
    figure.savefig(path,bbox_inches='tight',metadata={'Date':None})
    plt.close(figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private')
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if args.plot_only:
        plot_curves(args.output)
        return
    if args.private is None:p.error('--private required for aggregation')
    result=publish(args.private,args.output)
    print(json.dumps({'new_runs':6,'new_epochs':480,'historical_runs':3,
                      'per_epoch_rows':len(result['curves']),
                      'gradient_epoch_component_rows':len(result['diagnostics']),
                      'execution_lock_sha256':result['source_manifest']['execution_lock_sha256']}))


if __name__=='__main__':
    main()
