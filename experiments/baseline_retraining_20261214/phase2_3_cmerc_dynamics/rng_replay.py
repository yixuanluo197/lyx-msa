"""Read-only fixed-checkpoint Train replay: RNG, Dropout, and CUDA reductions.

No optimizer is constructed. Only aggregate differences and hashes are exported.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import time
import warnings

import numpy as np
import torch

GPU = 'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(value):
    random.setstate(value['python']); np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch_cpu'])
    if value['torch_cuda']:
        torch.cuda.set_rng_state_all(value['torch_cuda'])


def rng_fingerprints(value):
    return {'python': hashlib.sha256(pickle.dumps(value['python'], protocol=4)).hexdigest(),
            'numpy': hashlib.sha256(pickle.dumps(value['numpy'], protocol=4)).hexdigest(),
            'torch_cpu': array_sha(value['torch_cpu']),
            'torch_cuda': hashlib.sha256(json.dumps([array_sha(v) for v in value['torch_cuda']]).encode()).hexdigest()}


def clone_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def state_matches(model, expected, *, parameters_only=False):
    actual = dict(model.named_parameters()) if parameters_only else model.state_dict()
    return all(name in expected and torch.equal(value.detach().cpu(), expected[name])
               for name, value in actual.items())


def differences(first, other):
    if first is None or other is None:
        if first is not other:
            raise ValueError('Gradient availability changed')
        return None
    if first.shape != other.shape:
        raise ValueError('Replay array shape changed')
    delta = (first.double()-other.double()).abs()
    return {'max_abs_difference': float(delta.max()) if delta.numel() else 0.,
            'mean_abs_difference': float(delta.mean()) if delta.numel() else 0.,
            'changed_elements': int((first != other).sum()), 'elements': first.numel()}


class ActivationRecorder:
    """Observe modules; no resampling or interception of their random draws."""
    def __init__(self, model):
        self.stages, self.dropout, self.handles = {}, {}, []
        first_bn = True
        for name, module in model.named_modules():
            selected = isinstance(module, (torch.nn.Dropout, torch.nn.GRU))
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and first_bn:
                first_bn = False; selected = True
            if selected:
                self.handles.append(module.register_forward_hook(self.hook(name)))

    def hook(self, name):
        def save(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tensor):
                return
            self.stages[name+'.output'] = tensor.detach().cpu().clone()
            if isinstance(module, torch.nn.Dropout):
                x = inputs[0].detach(); y = tensor.detach()
                eligible = x != 0
                dropped = eligible & (y == 0)
                self.stages[name+'.input'] = x.cpu().clone()
                self.dropout[name] = {'eligible': eligible.cpu(), 'dropped': dropped.cpu(),
                                      'p': float(module.p), 'training': module.training}
        return save

    def clear(self):
        self.stages.clear(); self.dropout.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def dropout_comparison(first, other):
    if first.keys() != other.keys():
        raise ValueError('Observed Dropout module inventory changed')
    result = {}
    for name, record in other.items():
        initial = first[name]
        common = initial['eligible'] & record['eligible']
        result[name] = {'p': record['p'], 'training': record['training'],
                        'eligible_elements': int(record['eligible'].sum()),
                        'dropped_nonzero_elements': int(record['dropped'].sum()),
                        'common_eligible_elements': int(common.sum()),
                        'eligible_mask_equal': torch.equal(initial['eligible'], record['eligible']),
                        'different_drop_decisions_on_common_eligible': int(
                            ((initial['dropped'] != record['dropped']) & common).sum()),
                        'eligible_mask_sha256': array_sha(record['eligible']),
                        'observed_drop_mask_sha256': array_sha(record['dropped'])}
    return result


def replay_condition(model, teacher, execute, anchor, *, training, reset_each, trials):
    """Fixed weights/buffers per trial, with either reset or continuous RNG."""
    if trials < 2:
        raise ValueError('At least two replay trials are required')
    initial, teacher_initial = clone_state(model), clone_state(teacher)
    original_mode, teacher_mode, entry_rng = model.training, teacher.training, rng_state()
    recorder = ActivationRecorder(model)
    rows, first = [], None
    restore_rng(anchor)
    try:
        for number in range(trials):
            model.load_state_dict(initial, strict=True); teacher.load_state_dict(teacher_initial, strict=True)
            model.train(training); teacher.eval()
            if reset_each:
                restore_rng(anchor)
            recorder.clear(); before = rng_fingerprints(rng_state())
            logits, losses, gradient, inventory = execute()
            after = rng_fingerprints(rng_state())
            if not state_matches(model, initial, parameters_only=True) or not state_matches(teacher, teacher_initial):
                raise ValueError('Replay changed parameters or frozen-teacher state')
            current = {'logits': logits, 'losses': losses, 'gradient': gradient,
                       'stages': dict(recorder.stages), 'dropout': dict(recorder.dropout)}
            if first is None:
                first = current
            if first['stages'].keys() != current['stages'].keys():
                raise ValueError('Intermediate-stage inventory changed')
            row = {'trial': number+1, 'rng_before': before, 'rng_after': after,
                   'rng_consumed': before != after,
                   'parameters_unchanged': True, 'teacher_parameters_and_buffers_unchanged': True,
                   'model_buffers_unchanged_after_forward': state_matches(model, initial),
                   'logit_differences': differences(first['logits'], logits),
                   'losses': losses,
                   'loss_absolute_differences': {k: abs(v-first['losses'][k]) for k, v in losses.items()},
                   'gradient_differences': differences(first['gradient'], gradient),
                   'gradient_l2': float(gradient.double().norm()) if gradient is not None else None,
                   'gradient_inventory': inventory,
                   'stage_differences': {k: differences(first['stages'][k], v)
                                         for k, v in current['stages'].items()},
                   'dropout_observations': dropout_comparison(first['dropout'], current['dropout'])}
            rows.append(row)
        return {'status': 'measured', 'training': training, 'rng_reset_before_each_trial': reset_each,
                'weights_and_all_BN_buffers_reset_before_each_trial': True,
                'teacher_reset_before_each_trial': True, 'trials': rows,
                'max_absolute_logits_difference': max(r['logit_differences']['max_abs_difference'] for r in rows),
                'max_absolute_loss_difference': max(max(r['loss_absolute_differences'].values()) for r in rows),
                'max_absolute_gradient_difference': max(r['gradient_differences']['max_abs_difference']
                    for r in rows) if rows[0]['gradient_differences'] is not None else None,
                'rng_before_same_all_trials': all(r['rng_before'] == rows[0]['rng_before'] for r in rows),
                'explicit_Dropout_decisions_same_on_common_nonzero_inputs': all(
                    d['different_drop_decisions_on_common_eligible'] == 0
                    for r in rows for d in r['dropout_observations'].values())}
    finally:
        recorder.close(); model.load_state_dict(initial, strict=True); teacher.load_state_dict(teacher_initial, strict=True)
        model.train(original_mode); teacher.train(teacher_mode); restore_rng(entry_rng)


@contextmanager
def scoped_warn_only():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@contextmanager
def capture_index_add():
    """Capture one actual 2-D forward operand set; retain the original operation."""
    original = torch.Tensor.index_add_
    captured = {}
    calls = Counter()
    def wrapped(target, dim, index, source, *, alpha=1):
        calls[str(source.ndim)+'d'] += 1
        if not captured and source.ndim == 2 and source.is_cuda and dim == 0:
            captured.update(base=target.detach().clone(), index=index.detach().clone(),
                            source=source.detach().clone(), dim=dim, alpha=alpha)
        return original(target, dim, index, source, alpha=alpha)
    try:
        torch.Tensor.index_add_ = wrapped
        yield original, captured, calls
    finally:
        torch.Tensor.index_add_ = original


def identical_operand_probe(original, captured, trials):
    if not captured:
        raise ValueError('Actual model did not invoke a representative CUDA index_add_')
    base, index, source = (captured[k] for k in ('base','index','source'))
    first, rows = None, []
    reference = original(base.cpu().double().clone(), captured['dim'], index.cpu(),
                         source.cpu().double(), alpha=captured['alpha'])
    for number in range(trials):
        value = original(base.clone(), captured['dim'], index, source, alpha=captured['alpha']).cpu()
        first = value if first is None else first
        rows.append({'trial': number+1, **differences(first, value),
                     'max_abs_vs_cpu_float64': differences(reference, value)['max_abs_difference']})
    return {'kind': 'identical_operands_captured_from_actual_graph_forward',
            'target_shape': list(base.shape), 'source_shape': list(source.shape),
            'index_shape': list(index.shape), 'dtype': str(source.dtype), 'alpha': captured['alpha'],
            'unique_destination_indices': int(torch.unique(index).numel()),
            'source_rows': source.shape[0],
            'operand_sha256': {k: array_sha(captured[k]) for k in ('base','index','source')},
            'cpu_reference': 'same operand values accumulated with CPU float64 index_add_',
            'trials': rows, 'max_repeat_absolute_difference': max(r['max_abs_difference'] for r in rows),
            'max_abs_vs_cpu_float64': max(r['max_abs_vs_cpu_float64'] for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, default=Path('/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source'))
    p.add_argument('--private', type=Path, default=Path('/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2'))
    p.add_argument('--source-root', type=Path, default=Path('/data2/yb/paper/lyx-msa/CMERC'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--operator-trials', type=int, default=10)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing diagnostic output')
    sys.path.insert(0, str(args.snapshot.resolve()))
    from baseline_protocol_repair import runner as api
    from baseline_protocol_repair.provenance import verify_source, capture_runtime_modules
    from baseline_protocol_repair.data import load_dataset
    from baseline_protocol_repair.objectives import training_terms
    from hybrid_feature_reproduction.train import order_for_training
    from official_iemocap_reproduction.train import official_batches
    lock = verify_source(args.snapshot)
    if torch.__version__ != '1.13.1+cu117' or torch.version.cuda != '11.7':
        raise ValueError('Use the historical Torch 1.13.1+cu117 environment')
    location, gpu = api.device(GPU); api.seed_everything(20261203)
    case = args.private/'cases/IEMOCAP/weighted_nll'
    selection_path = case/'runs/cmerc/selection.json'; selected = json.loads(selection_path.read_bytes())
    checkpoint = case/'runs/cmerc/checkpoint_best.pt'
    if (sha(checkpoint) != selected['checkpoint_sha256'] or selected['seed'] != 20261203
            or selected['model'] != 'cmerc' or selected['test_labels_read'] is not False
            or selected['source_commit'] != lock['git_commit']
            or selected['source_lock_sha256'] != sha(args.snapshot/'SOURCE_LOCK.json')):
        raise ValueError('Fixed CMERC artifact signature does not match its source')
    saved = torch.load(checkpoint, map_location='cpu')
    config = saved['effective']['config']
    if saved['epoch'] != selected['selected_epoch'] or config != api.configuration('IEMOCAP','cmerc','weighted_nll'):
        raise ValueError('Checkpoint configuration or selected epoch changed')
    train, inputs = load_dataset(args.source_root,'IEMOCAP','train')
    signed_inputs = json.loads((case/'INPUT_MANIFEST.json').read_bytes())
    if inputs != signed_inputs['train']:
        raise ValueError('Train inputs differ from signed Phase 2 inputs')
    difficulty = case/'difficulty.json'
    if sha(difficulty) != selected['difficulty']['sha256']:
        raise ValueError('Frozen curriculum difficulty changed')
    ranks = json.loads(difficulty.read_bytes())['dialogues']
    ranked = sorted(range(len(ranks)), key=lambda i: ranks[i]['difficulty'])
    order, ratio = order_for_training(train, config, ranked, 1)
    batch = next(official_batches(train, order, config, location)); api.assert_batch(batch)
    adapter = api.MatchedAvailabilityAdapter('cmerc',False)
    model = adapter.build_model('IEMOCAP',config).to(location)
    model.load_state_dict(saved['model'],strict=True)
    teacher = adapter.build_model('IEMOCAP',config).to(location).eval().requires_grad_(False)
    teacher.load_state_dict(saved['model'],strict=True)
    model.eval(); anchor = rng_state(); parameters = tuple(p for p in model.parameters() if p.requires_grad)
    begin = time.monotonic()
    def execute(with_grad=True):
        with torch.enable_grad() if with_grad else torch.no_grad():
            output = adapter.forward_batch(model,batch)
            terms,_ = training_terms(model,batch,output,'weighted_nll',teacher=teacher,adapter=adapter)
            gradient, present = None, 0
            if with_grad:
                pieces = torch.autograd.grad(terms['loss'],parameters,allow_unused=True)
                present = sum(g is not None for g in pieces)
                gradient = torch.cat([g.detach().reshape(-1).cpu() if g is not None
                                      else torch.zeros(parameter.numel())
                                      for parameter,g in zip(parameters,pieces)])
            logits = output['logits'][batch['umask'].bool()].detach().cpu()
            values = {name: float(value.detach()) for name,value in terms.items()}
            if not torch.isfinite(logits).all() or not all(np.isfinite(v) for v in values.values()) or (
                    gradient is not None and not torch.isfinite(gradient).all()):
                raise ValueError('Nonfinite replay result')
            return logits,values,gradient,{'trainable_parameter_tensors':len(parameters),
                                           'gradient_parameter_tensors':present,
                                           'all_trainable_parameter_values':sum(p.numel() for p in parameters)}
    conditions = {}
    for name, training, reset, gradients in (
        ('eval_no_grad',False,False,False), ('eval_with_grad',False,False,True),
        ('train_reset_rng',True,True,True), ('train_continuous_rng',True,False,True)):
        try:
            conditions[name] = replay_condition(model,teacher,lambda:execute(gradients),anchor,
                                                 training=training,reset_each=reset,trials=args.trials)
        except RuntimeError as error:
            if name != 'eval_with_grad' or 'cudnn RNN backward can only be called in training mode' not in str(error):
                raise
            conditions[name] = {'status': 'unsupported_backend_path', 'error': str(error),
                                'gradient_measured': False,
                                'explanation': 'Native eval GRU forward has no cuDNN training reserve for backward; do not change eval mode.'}
    cudnn_before = (torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    with torch.backends.cudnn.flags(enabled=False, deterministic=True, benchmark=False):
        conditions['eval_with_grad_cudnn_disabled_probe'] = replay_condition(
            model,teacher,execute,anchor,training=False,reset_each=True,trials=args.trials)
        conditions['train_reset_rng_cudnn_disabled_probe'] = replay_condition(
            model,teacher,execute,anchor,training=True,reset_each=True,trials=args.trials)
    cudnn_after = (torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    if cudnn_before != cudnn_after:
        raise ValueError('cuDNN flags leaked beyond scoped native probe')
    flag_before = (torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with scoped_warn_only():
            conditions['scoped_warn_only_train_reset_rng'] = replay_condition(
                model,teacher,execute,anchor,training=True,reset_each=True,trials=args.trials)
    flag_after = (torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())
    if flag_before != flag_after:
        raise ValueError('Deterministic flags leaked beyond diagnostic scope')
    state, teacher_state, entry = clone_state(model), clone_state(teacher), rng_state()
    try:
        model.eval();teacher.eval();restore_rng(anchor)
        with capture_index_add() as (original,captured,calls):
            with torch.autograd.profiler.profile(use_cuda=True,record_shapes=True) as prof:
                execute(False)
        operator = identical_operand_probe(original,captured,args.operator_trials)
        operations = Counter(e.name for e in prof.function_events
                             if any(x in e.name.lower() for x in ('index_add','scatter_add','gather','indexselect')))
    finally:
        model.load_state_dict(state,strict=True);teacher.load_state_dict(teacher_state,strict=True);restore_rng(entry)
    route = args.snapshot/'downstream_v2/cmerc_graph.py'
    output = {'status':'READ_ONLY_FIXED_CHECKPOINT_TRAIN_RNG_CUDA_DIAGNOSTIC',
              'dataset':'IEMOCAP','seed':20261203,'model':'cmerc','objective':'weighted_nll',
              'gpu':gpu,'torch_version':torch.__version__,'cuda_runtime':torch.version.cuda,
              'cudnn_version':torch.backends.cudnn.version(),'source_commit':lock['git_commit'],
              'source_lock_sha256':sha(args.snapshot/'SOURCE_LOCK.json'),
              'diagnostic_script_sha256':sha(__file__),
              'checkpoint_sha256':sha(checkpoint),'selection_sha256':sha(selection_path),
              'selected_epoch':selected['selected_epoch'],'train_input_manifest':inputs,
              'batch':{'role':'train','source':'frozen curriculum epoch1 first batch',
                       'course_ratio':ratio,'dialogues':len(batch['dialogue_ids']),
                       'utterances':int(batch['umask'].sum()),'known':int(batch['label_mask'].sum()),
                       'unknown_context_rows':int((batch['umask'].bool() & (batch['labels']<0)).sum()),
                       'ordered_dialogue_keys_sha256':hashlib.sha256(json.dumps(batch['dialogue_ids']).encode()).hexdigest(),
                       'difficulty_sha256':sha(difficulty)},
              'conditions':conditions,'actual_index_add_operand_replay':operator,
              'actual_route':{'file':'downstream_v2/cmerc_graph.py','sha256':sha(route),
                              'index_add_lines':[i for i,line in enumerate(route.read_text().splitlines(),1) if 'index_add_' in line],
                              'instrumented_index_add_call_counts':dict(calls),
                              'profiler_operation_counts':dict(operations)},
              'deterministic_compatibility':{'flag_before':list(flag_before),'flag_after':list(flag_after),
                                           'flags_restored':flag_before==flag_after,
                                           'cudnn_flags_before':list(cudnn_before),'cudnn_flags_after':list(cudnn_after),
                                           'warn_only_messages':sorted(set(str(w.message) for w in caught)),
                                           'global_strict_enabled_by_this_script':False},
              'gru':{'layers':model.gru_l.num_layers,'dropout':model.gru_l.dropout,
                     'observability_note':'nn.Dropout hooks observe explicit modules; cuDNN GRU internal dropout masks are not exposed'},
              'interpretation_limits':['Whole-path residual and identical-operand index_add residual are distinct measurements.',
                  'Native-cuDNN-disabled and warn-only conditions are scoped diagnostics, not retraining changes.',
                  'Repeated fixed-checkpoint experiments do not measure optimizer trajectory variability.'],
              'optimizer_steps':0,'test_labels_read':False,'test_forward_runs':0,
              'per_sample_values_exported':False,'seconds':time.monotonic()-begin,
              'runtime_imports':capture_runtime_modules(args.snapshot,lock=lock)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{x:v.get(x) for x in ('max_absolute_logits_difference','max_absolute_loss_difference','max_absolute_gradient_difference',
                                         'explicit_Dropout_decisions_same_on_common_nonzero_inputs')}
                      for k,v in conditions.items()},indent=2))
    print('actual index_add maximum repeat difference',operator['max_repeat_absolute_difference'])


if __name__ == '__main__':
    main()
