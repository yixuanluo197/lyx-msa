"""Fixed-checkpoint Train diagnostic of the scoped GRU backend repair.

Uses the previous replay implementation; records aggregate probes, never raw
logits, masks, features, labels or parameter vectors. No optimizer is created.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
GPU = 'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


replay = load_module('phase23_replay', HERE.parent/'phase2_3_cmerc_dynamics/rng_replay.py')
factors = load_module('phase24_factors_for_rng', HERE/'factors.py')


@contextmanager
def paired_profile(model, teacher, profile):
    if profile not in ('control', 'gru_native'):
        raise ValueError('Only the paired GRU backend factor is diagnosed here')
    with factors.gru_backend(model, profile), factors.gru_backend(teacher, profile):
        yield


def comparison_row(profile, condition, result):
    row = {'dataset':'IEMOCAP','model':'cmerc','seed':20261203,'profile':profile,'condition':condition,
           'status':result['status'],'max_logit_difference':None,'max_loss_difference':None,
           'max_gradient_difference':None,'max_gru_output_difference':None,
           'rng_before_same_all_trials':None,'dropout_decisions_same':None,
           'parameters_unchanged':None,'teacher_unchanged':None}
    if result['status'] != 'measured':
        row['error'] = result['error'];return row
    row.update(max_logit_difference=result['max_absolute_logits_difference'],
               max_loss_difference=result['max_absolute_loss_difference'],
               max_gradient_difference=result['max_absolute_gradient_difference'],
               rng_before_same_all_trials=result['rng_before_same_all_trials'],
               dropout_decisions_same=result['explicit_Dropout_decisions_same_on_common_nonzero_inputs'],
               parameters_unchanged=all(x['parameters_unchanged'] for x in result['trials']),
               teacher_unchanged=all(x['teacher_parameters_and_buffers_unchanged'] for x in result['trials']))
    stages = [v['max_abs_difference'] for x in result['trials']
              for name,v in x['stage_differences'].items() if name == 'gru_l.output']
    row['max_gru_output_difference'] = max(stages) if stages else None
    return row


@contextmanager
def observe_gru(model, teacher, profile):
    """Observe flags inside actual GRU calls, after the local factor wraps us."""
    observed, old = {'student':[], 'teacher':[]}, []
    for name, value in (('student',model),('teacher',teacher)):
        gru=value.gru_l; prior=gru.forward; had_override='forward' in gru.__dict__
        def wrapper(*args, _prior=prior, _name=name, **kwargs):
            observed[_name].append(bool(torch.backends.cudnn.enabled))
            return _prior(*args, **kwargs)
        gru.forward=wrapper;old.append((gru,prior,had_override))
    try:
        with paired_profile(model,teacher,profile):yield observed
    finally:
        for gru,prior,had_override in old:
            if had_override:gru.forward=prior
            else:del gru.forward


def timing_summary(rows):
    pairs=[]
    for number in sorted({r['pair'] for r in rows}):
        values={r['profile']:r for r in rows if r['pair']==number}
        if set(values)!={'control','gru_native'}:
            raise ValueError('Every cost pair needs both profiles')
        pairs.append({'pair':number,'native_over_control_gpu_ms':values['gru_native']['gpu_ms']/values['control']['gpu_ms'],
                      'native_over_control_wall_seconds':values['gru_native']['wall_seconds']/values['control']['wall_seconds']})
    return {'pairs':pairs,'median_native_over_control_gpu_ms':statistics.median(r['native_over_control_gpu_ms'] for r in pairs),
            'median_native_over_control_wall_seconds':statistics.median(r['native_over_control_wall_seconds'] for r in pairs),
            'profile_median_gpu_ms':{p:statistics.median(r['gpu_ms'] for r in rows if r['profile']==p) for p in ('control','gru_native')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,default=Path('/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source'))
    p.add_argument('--private',type=Path,default=Path('/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2'))
    p.add_argument('--source-root',type=Path,default=Path('/data2/yb/paper/lyx-msa/CMERC'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--trials',type=int,default=5)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing audit evidence')
    if args.trials<3:raise ValueError('Use at least three fixed-state replay trials')
    if torch.__version__!='1.13.1+cu117' or torch.version.cuda!='11.7':raise ValueError('Use historical Torch1.13.1/cu117')
    sys.path.insert(0,str(args.snapshot.resolve()))
    from baseline_protocol_repair import runner as api
    from baseline_protocol_repair.provenance import verify_source,capture_runtime_modules
    from baseline_protocol_repair.data import load_dataset
    from baseline_protocol_repair.objectives import training_terms
    from hybrid_feature_reproduction.train import order_for_training
    from official_iemocap_reproduction.train import official_batches
    lock=verify_source(args.snapshot);location,gpu=api.device(GPU);api.seed_everything(20261203)
    case=args.private/'cases/IEMOCAP/weighted_nll';selected_path=case/'runs/cmerc/selection.json'
    selected=json.loads(selected_path.read_bytes());checkpoint=case/'runs/cmerc/checkpoint_best.pt'
    if replay.sha(checkpoint)!=selected['checkpoint_sha256'] or selected['source_commit']!=lock['git_commit'] or selected['source_lock_sha256']!=replay.sha(args.snapshot/'SOURCE_LOCK.json'):
        raise ValueError('Checkpoint/source signature mismatch')
    saved=torch.load(checkpoint,map_location='cpu');config=saved['effective']['config']
    if config!=api.configuration('IEMOCAP','cmerc','weighted_nll') or selected['seed']!=20261203 or saved['epoch']!=selected['selected_epoch']:
        raise ValueError('Fixed checkpoint protocol changed')
    train,inputs=load_dataset(args.source_root,'IEMOCAP','train')
    if inputs!=json.loads((case/'INPUT_MANIFEST.json').read_bytes())['train']:raise ValueError('Train signature mismatch')
    difficulty_path=case/'difficulty.json'
    if replay.sha(difficulty_path)!=selected['difficulty']['sha256']:raise ValueError('Difficulty signature mismatch')
    ranks=json.loads(difficulty_path.read_bytes())['dialogues'];ranked=sorted(range(len(ranks)),key=lambda i:ranks[i]['difficulty'])
    order,ratio=order_for_training(train,config,ranked,1)
    batch=next(official_batches(train,order,config,location));api.assert_batch(batch)
    adapter=api.MatchedAvailabilityAdapter('cmerc',False)
    model=adapter.build_model('IEMOCAP',config).to(location);model.load_state_dict(saved['model'],strict=True)
    teacher=adapter.build_model('IEMOCAP',config).to(location).eval().requires_grad_(False);teacher.load_state_dict(saved['model'],strict=True)
    model.eval();anchor=replay.rng_state();baseline=replay.clone_state(model);teacher_state=replay.clone_state(teacher)
    params=tuple(p for p in model.parameters() if p.requires_grad)
    def raw_execute(grad=True,payload=True):
        with torch.enable_grad() if grad else torch.no_grad():
            output=adapter.forward_batch(model,batch)
            terms,_=training_terms(model,batch,output,'weighted_nll',teacher=teacher,adapter=adapter)
            pieces=torch.autograd.grad(terms['loss'],params,allow_unused=True) if grad else ()
            if not payload:return
            vector=torch.cat([g.detach().reshape(-1).cpu() if g is not None else torch.zeros(p.numel())
                              for p,g in zip(params,pieces)]) if grad else None
            logits=output['logits'][batch['umask'].bool()].detach().cpu()
            losses={k:float(v.detach()) for k,v in terms.items()}
            if not torch.isfinite(logits).all() or any(not torch.isfinite(v) for v in terms.values()) or (vector is not None and not torch.isfinite(vector).all()):
                raise ValueError('Nonfinite actual replay result')
            return logits,losses,vector,{'all_parameter_values':sum(p.numel() for p in params),'with_gradient_tensors':sum(g is not None for g in pieces)}
    flags_before={'enabled':torch.backends.cudnn.enabled,'deterministic':torch.backends.cudnn.deterministic,
                  'benchmark':torch.backends.cudnn.benchmark,'strict_algorithms':torch.are_deterministic_algorithms_enabled()}
    profiles,rows={},[];begin=time.monotonic()
    for profile in ('control','gru_native'):
        def execute(grad=True, _profile=profile):
            with paired_profile(model,teacher,_profile):return raw_execute(grad)
        conditions={}
        for name,training,reset,grad in (('eval_no_grad',False,False,False),('eval_with_grad',False,False,True),
                                         ('train_reset_rng',True,True,True),('train_continuous_rng',True,False,True)):
            try:
                conditions[name]=replay.replay_condition(model,teacher,lambda:execute(grad),anchor,
                                                         training=training,reset_each=reset,trials=args.trials)
            except RuntimeError as error:
                if profile!='control' or name!='eval_with_grad' or 'cudnn RNN backward can only be called in training mode' not in str(error):raise
                conditions[name]={'status':'unsupported_backend_path','error':str(error)}
            rows.append(comparison_row(profile,name,conditions[name]))
        model.load_state_dict(baseline,strict=True);teacher.load_state_dict(teacher_state,strict=True)
        model.eval();teacher.eval();replay.restore_rng(anchor);index_flags=[]
        with replay.capture_index_add() as (original,captured,calls):
            capture_wrapper=torch.Tensor.index_add_
            def observed_index_add(*args,**kwargs):
                index_flags.append(bool(torch.backends.cudnn.enabled));return capture_wrapper(*args,**kwargs)
            torch.Tensor.index_add_=observed_index_add
            try:
                with observe_gru(model,teacher,profile) as gru_flags:raw_execute(False)
            finally:torch.Tensor.index_add_=capture_wrapper
        profiles[profile]={'conditions':conditions,'scope':{'gru_call_cudnn_enabled':gru_flags,
                  'graph_index_add_cudnn_enabled_counts':{str(flag):index_flags.count(flag) for flag in set(index_flags)},
                  'index_add_calls':dict(calls),'local_forward_overrides_restored':all('forward' not in m.gru_l.__dict__ for m in (model,teacher))},
                  'actual_index_add_operand_replay':replay.identical_operand_probe(original,captured,10)}
    # Cost uses the same checkpoint/batch, reset states and RNG, AB/BA order;
    # excludes activation logging/CPU gradient-vector export and two warmups.
    times=[]
    for pair in range(-1,args.trials):
        sequence=('control','gru_native') if pair%2==0 else ('gru_native','control')
        for profile in sequence:
            model.load_state_dict(baseline,strict=True);teacher.load_state_dict(teacher_state,strict=True)
            model.train();teacher.eval();replay.restore_rng(anchor)
            torch.cuda.synchronize();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            tick=time.perf_counter();start.record()
            with paired_profile(model,teacher,profile):raw_execute(True,False)
            end.record();torch.cuda.synchronize();wall=time.perf_counter()-tick
            if pair>=0:times.append({'pair':pair,'profile':profile,'gpu_ms':start.elapsed_time(end),'wall_seconds':wall})
    model.load_state_dict(baseline,strict=True);teacher.load_state_dict(teacher_state,strict=True);model.eval();teacher.eval();replay.restore_rng(anchor)
    flags_after={'enabled':torch.backends.cudnn.enabled,'deterministic':torch.backends.cudnn.deterministic,
                 'benchmark':torch.backends.cudnn.benchmark,'strict_algorithms':torch.are_deterministic_algorithms_enabled()}
    if flags_before!=flags_after or not replay.state_matches(model,baseline) or not replay.state_matches(teacher,teacher_state):raise ValueError('Probe leaked backend or tensor state')
    evidence={'schema':'phase24_local_gru_rng_audit_v1','status':'FIXED_CHECKPOINT_TRAIN_DIAGNOSTIC_NO_OPTIMIZER',
              'dataset':'IEMOCAP','model':'cmerc','seed':20261203,'gpu':gpu,'rows':rows,'profiles':profiles,
              'paired_cost':{'measurements':times,**timing_summary(times),'warmup_pairs':1,
                             'scope':'whole CMERC forward/teacher views/total-loss parameter gradient, no optimizer; not epoch throughput'},
              'backend_flags_before':flags_before,'backend_flags_after':flags_after,'all_flags_restored':flags_before==flags_after,
              'fixed_state':{'parameters_and_buffers_restored':True,'teacher_restored':True,'same_rng_anchor_by_profile':True},
              'source_commit':lock['git_commit'],'source_lock_sha256':replay.sha(args.snapshot/'SOURCE_LOCK.json'),
              'sources':{'checkpoint':{'path':str(checkpoint),'sha256':replay.sha(checkpoint)},
                         'selection_sha256':replay.sha(selected_path),'train_input_manifest':inputs,
                         'difficulty_sha256':replay.sha(difficulty_path),'factors_sha256':replay.sha(HERE/'factors.py'),
                         'inherited_replay_sha256':replay.sha(HERE.parent/'phase2_3_cmerc_dynamics/rng_replay.py'),
                         'diagnostic_script_sha256':replay.sha(__file__)},
              'batch':{'role':'train','curriculum_epoch':1,'course_ratio':ratio,'dialogues':len(batch['dialogue_ids']),
                       'real_utterances':int(batch['umask'].sum()),'known_utterances':int(batch['label_mask'].sum()),
                       'ordered_dialogue_keys_sha256':hashlib.sha256(json.dumps(batch['dialogue_ids']).encode()).hexdigest()},
              'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
              'optimizer_steps':0,'test_labels_read':False,'test_forward_runs':0,'per_sample_values_exported':False,
              'seconds':time.monotonic()-begin,'runtime_imports':capture_runtime_modules(args.snapshot,lock=lock),
              'limits':['Only one signed Seed/checkpoint/batch was replayed; do not broadcast to three Seeds or M3Net.',
                        'Identical-operand index_add variation is measured separately from model-path variation.',
                        'Timing excludes data loading, state restoration and optimizer steps; it is not a training speed claim.']}
    args.output.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'rows':rows,'paired_cost':evidence['paired_cost'],'scope':{p:v['scope'] for p,v in profiles.items()}},indent=2))


if __name__=='__main__':main()
