"""Isolated ten-epoch IEMOCAP pilot around the unchanged signed training loop.

Fresh processes import original per-seed snapshots. Only factor hooks,
Validation multiclass Brier, short fixed budget and source-bound routing differ.
No historical source, feature, checkpoint or report is modified.
"""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/data2/yb/paper')
DATA = BASE/'lyx-msa/CMERC'
OLD = BASE/'.lyx-baseline-phase2-runs-20261211-r2'
NEW = BASE/'.lyx-baseline-phase2_2-runs-20261211/iemocap'
SEEDS = (20261203, 20261205, 20261207)
UUID = 'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248'
CANDIDATES = {'m3net_control': ('m3net', 'control'), 'm3net_gru_native': ('m3net', 'gru_native'),
    'cmerc_control': ('cmerc', 'control'), 'cmerc_gru_native': ('cmerc', 'gru_native'),
    'cmerc_rank_mean': ('cmerc', 'rank_mean'), 'cmerc_rank_matched': ('cmerc', 'rank_matched'),
    'cmerc_curriculum_shared': ('cmerc', 'curriculum_shared')}
STATUS = 'VALIDATION_ONLY_TEN_EPOCH_SINGLE_FACTOR_PILOT_NOT_FINAL_CLAIM'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name+f'.{os.getpid()}.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def paths(seed):
    if seed not in SEEDS:
        raise ValueError('Prespecified seed required')
    return ((OLD/'execution_source', OLD/'cases/IEMOCAP/weighted_nll') if seed == SEEDS[0] else
            (NEW/'execution_source', NEW/f'seed{seed}/cases/IEMOCAP/weighted_nll'))


def case_path(private, seed, candidate):
    if candidate not in CANDIDATES:
        raise ValueError('Prespecified candidate required')
    paths(seed)
    return Path(private)/f'seed{seed}'/candidate/'cases/IEMOCAP/weighted_nll'


def load_factors():
    spec = importlib.util.spec_from_file_location('phase2_4_factors', HERE/'factors.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.SEEDS != SEEDS or module.EPOCHS != 10 or module.REFERENCE_PAIRS != 3733:
        raise ValueError('Frozen factor contract changed')
    return module


def make_lock(private):
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    target = private/'EXECUTION_LOCK.json'
    if target.exists():
        raise FileExistsError('Preserve execution lock')
    files = [HERE/'pilot.py', HERE/'factors.py', HERE/'PROTOCOL.md', HERE/'FACTOR_REFERENCE.json', HERE.parent/'phase2_3_cmerc_dynamics/geometry.py']
    if not all(p.is_file() for p in files):
        raise ValueError('Pilot/factors/protocol/reference/geometry must exist before freezing')
    history = {}
    for seed in SEEDS:
        source, case = paths(seed)
        history[str(seed)] = {'source': str(source), 'case': str(case),
            'source_lock_sha256': sha(source/'SOURCE_LOCK.json'),
            'source_commit': read(source/'SOURCE_LOCK.json')['git_commit'],
            'files_sha256': {str(case/p): sha(case/p) for p in (
                'INPUT_MANIFEST.json', 'difficulty.json', 'runs/m3net/selection.json',
                'runs/m3net/checkpoint_best.pt', 'runs/cmerc/effective.json')}}
    value = {'status': STATUS, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': list(SEEDS), 'candidates': CANDIDATES, 'epochs': 10,
        'new_files_sha256': {str(p): sha(p) for p in files}, 'history': history,
        'data_root': str(DATA), 'gpu_uuid': UUID, 'max_concurrency': 2, 'test_prohibited': True}
    dump(target, value)
    return value


def verify_lock(private):
    target = Path(private)/'EXECUTION_LOCK.json'
    lock = read(target)
    if lock['seeds'] != list(SEEDS) or lock['epochs'] != 10 or lock['candidates'] != {k:list(v) for k,v in CANDIDATES.items()}:
        raise ValueError('Execution protocol mismatch')
    for name, value in lock['new_files_sha256'].items():
        if sha(name) != value:
            raise ValueError('New execution code/protocol changed')
    for seed in SEEDS:
        source, case = paths(seed)
        history = lock['history'][str(seed)]
        if str(source) != history['source'] or str(case) != history['case'] or sha(source/'SOURCE_LOCK.json') != history['source_lock_sha256']:
            raise ValueError('Historical source binding changed')
        for name, value in history['files_sha256'].items():
            if sha(name) != value:
                raise ValueError('Historical artifact changed')
    return lock


def brier(logp, labels, known):
    import numpy as np
    if logp.shape[0] != len(labels) or not np.array_equal(known, labels >= 0) or not known.any():
        raise ValueError('Canonical Validation Brier alignment mismatch')
    p = np.exp(logp[known].astype(np.float64))
    target = np.eye(p.shape[1], dtype=np.float64)[labels[known]]
    return float(np.mean(np.square(p-target).sum(axis=1)))


@contextmanager
def execution(r, seed, candidate, config, factors, historical_case, historical_binding, private):
    import numpy as np
    model_name, profile = CANDIDATES[candidate]
    names = ('SEED', 'STATUS', 'configuration', 'training_terms', 'gradient_diagnostics', 'validate',
             'validation_replay', 'ranked_train', 'require_all_smokes', 'order_for_training')
    original = {n: getattr(r,n) for n in names}
    original_build = r.MatchedAvailabilityAdapter.build_model
    pending = {}
    spec = importlib.util.spec_from_file_location('phase2_3_geometry', HERE.parent/'phase2_3_cmerc_dynamics/geometry.py')
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    import torch
    import baseline_protocol_repair.objectives as objectives
    with ExitStack() as stack:
        def build(adapter, dataset, effective):
            model = original_build(adapter, dataset, effective)
            stack.enter_context(factors.gru_backend(model, profile))
            return model

        def terms(*args, **kwargs):
            raw, supports = original['training_terms'](*args, **kwargs)
            n = sum(v['eligible'] for v in supports['views'].values())
            multiplier = ((1 if profile == 'rank_mean' else factors.REFERENCE_PAIRS) / n if n else 0.) if profile in ('rank_mean','rank_matched') else 1.
            pending.clear()
            pending.update(original_raw_rank_loss=float(raw['rank'].detach()) if 'rank' in raw else None,
                           rank_eligible_pairs=n, rank_multiplier=multiplier)
            return factors.ranking_terms(raw, supports, profile, factors.REFERENCE_PAIRS), supports

        def diagnostics(terms, model, supports):
            parameters = tuple(p for p in model.parameters() if p.requires_grad)
            cached = {}
            original_grad = torch.autograd.grad
            def observed_grad(value, params, **kwargs):
                gradients = original_grad(value, params, **kwargs)
                existing = [v for v in gradients if v is not None]
                cached[id(value)] = (geometry.historical_norm(gradients), len(existing),
                    sum(v.numel() for v in existing), all(bool(torch.isfinite(v).all()) for v in existing))
                return gradients
            before = r.rng_state()
            torch.autograd.grad = observed_grad
            try:
                raw = geometry.vectors(terms, parameters)
            finally:
                torch.autograd.grad = original_grad
            if not geometry.rng_equal(before, r.rng_state()) or any(p.grad is not None for p in parameters):
                raise ValueError('Gradient queries changed RNG or .grad')
            previous_norm = objectives._gradient_norm
            objectives._gradient_norm = lambda value, params: cached[id(value)]
            try:
                rows = original['gradient_diagnostics'](terms, model, supports)
            finally:
                objectives._gradient_norm = previous_norm
            if 'rank' in terms:
                geo = geometry.geometry(raw, supports['weights'], pending['rank_eligible_pairs'])
            else:
                geo = {'total_gradient_l2_float64':float(raw['loss'].norm()),
                       'gradient_coordinate_count':raw['loss'].numel()}
            for row in rows:
                row.update(pending)
                row['rng_unchanged_by_gradient_queries'] = True
                if row['component'] == 'loss':
                    row.update(geo)
                if row['component'] == 'rank':
                    row['original_raw_rank_gradient_l2'] = row['raw_gradient_l2']/pending['rank_multiplier'] if pending['rank_multiplier'] else None
            return rows

        def validate(adapter, model, items, cfg, location, export=None):
            if any(x['split'] != 'validation' for x in items):
                raise ValueError('Validation helper rejects other splits')
            with tempfile.TemporaryDirectory(prefix='phase2_4_val_', dir=private) as temp:
                path = Path(export) if export is not None else Path(temp)/'predictions.npz'
                result = original['validate'](adapter, model, items, cfg, location, path)
                labels = np.concatenate([x['labels'].cpu().numpy() for x in items])
                with np.load(path, allow_pickle=False) as archive:
                    result['brier'] = brier(archive['log_probabilities'], labels, archive['known'])
                return result

        def validation_replay(first, second):
            a, b = dict(first), dict(second)
            delta = abs(a.pop('brier')-b.pop('brier'))
            if delta > 1e-6:
                raise ValueError('Validation Brier checkpoint replay differs')
            result = original['validation_replay'](a,b)
            result['brier_absolute_delta'] = delta
            return result

        def ranked_train(case, train, cfg, binding):
            if model_name != 'cmerc':
                return None, None
            order, lineage = original['ranked_train'](historical_case, train, cfg, historical_binding)
            lineage = {**lineage, 'source_seed':seed, 'path':str(historical_case/'difficulty.json'),
                       'paired_m3net_selection_path':str(historical_case/'runs/m3net/selection.json'),
                       'frozen_historical_teacher':True}
            if profile == 'curriculum_shared':
                records, hashes = [], {}
                for s in SEEDS:
                    _, c = paths(s)
                    table = read(c/'difficulty.json')
                    if table['role'] != 'train' or table['seed'] != s or table['test_labels_read'] is not False:
                        raise ValueError('Shared curriculum requires Train-only signed sources')
                    records.append(table['dialogues'])
                    hashes[str(s)] = sha(c/'difficulty.json')
                order = factors.shared_order(records)
                if digest(order) != '21876ebc88a89dd8b31896b50ccdb6d0edd0bc2823812fe2ab03a4c2af3884b2':
                    raise ValueError('Frozen shared curriculum order mismatch')
                if [row['id'] for row in records[0]] != [str(x['dialogue_id']) for x in train]:
                    raise ValueError('Shared curriculum not aligned to Canonical Train')
                lineage.update(shared_order_sha256=digest(order), shared_difficulty_sha256=hashes)
            return order, lineage

        def order_for_training(items, cfg, ranked, epoch):
            order, ratio = original['order_for_training'](items, cfg, ranked, epoch)
            destination = case_path(private, seed, candidate)/'runs'/model_name
            destination.mkdir(parents=True, exist_ok=True)
            order_path = destination/'training_orders.jsonl'
            if order_path.exists():
                previous = [json.loads(line) for line in order_path.read_text().splitlines()]
                order_path.write_text(''.join(json.dumps(row)+'\n' for row in previous if row['epoch'] < epoch))
            r.append(order_path, {'seed':seed,'candidate':candidate,
                'epoch':epoch,'train_order_sha256':digest(order),'train_dialogues':len(order),
                'course_ratio':ratio,'shared_curriculum':profile == 'curriculum_shared'})
            return order, ratio

        def require_all_smokes(unused, binding):
            gate = read(Path(private)/'SMOKE_GATE.json')
            if gate['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json'):
                raise ValueError('All-candidate real smoke gate is missing or stale')
            for path, expected in gate['smoke_receipt_sha256'].items():
                if sha(path) != expected:
                    raise ValueError('A source-bound real smoke receipt changed')
            if len(gate['smoke_receipt_sha256']) != 21:
                raise ValueError('All 21 real smoke/checkpoint-restoration checks must pass')

        r.SEED, r.STATUS = seed, STATUS
        r.configuration = lambda dataset, model, objective: config
        r.training_terms, r.gradient_diagnostics = terms, diagnostics
        r.validate, r.validation_replay, r.ranked_train = validate, validation_replay, ranked_train
        r.require_all_smokes, r.order_for_training = require_all_smokes, order_for_training
        r.MatchedAvailabilityAdapter.build_model = build
        try:
            yield
        finally:
            for name, value in original.items():
                setattr(r,name,value)
            r.MatchedAvailabilityAdapter.build_model = original_build


def run_worker(args):
    lock = verify_lock(args.private)
    source, historical_case = paths(args.seed)
    sys.path.insert(0,str(source))
    from baseline_protocol_repair import runner as r
    r.verify_source(source)
    factors = load_factors()
    original_effective = read(historical_case/'runs/cmerc/effective.json')
    original_binding = {k:original_effective[k] for k in ('source_lock_sha256','source_commit','input_sha256','config_sha256','test_labels_read')}
    model_name, profile = CANDIDATES[args.candidate]
    original_config = dict(original_effective['config'])
    original_config['model'] = model_name
    config = {**original_config, 'epochs':10, 'status':STATUS}
    case = case_path(args.private,args.seed,args.candidate)
    case.mkdir(parents=True, exist_ok=True)
    location,gpu = r.device(UUID)
    r.seed_everything(args.seed)
    train,tr = r.load_dataset(DATA,'IEMOCAP','train')
    valid,vr = r.load_dataset(DATA,'IEMOCAP','validation')
    inputs = {'train':tr,'validation':vr}
    if inputs != read(historical_case/'INPUT_MANIFEST.json'):
        raise ValueError('Frozen IEMOCAP input cohort changed')
    if (case/'INPUT_MANIFEST.json').exists() and read(case/'INPUT_MANIFEST.json') != inputs:
        raise ValueError('Candidate input receipt changed')
    if not (case/'INPUT_MANIFEST.json').exists():
        dump(case/'INPUT_MANIFEST.json',inputs)
    binding = {'source_lock_sha256':sha(source/'SOURCE_LOCK.json'), 'source_commit':lock['history'][str(args.seed)]['source_commit'],
        'input_sha256':r.digest(inputs), 'config_sha256':r.digest(config), 'test_labels_read':False,
        'execution_lock_sha256':sha(Path(args.private)/'EXECUTION_LOCK.json'),
        'candidate':args.candidate,'profile':profile,'seed':args.seed,'pilot_epochs':10,
        'control_candidate':f'{model_name}_control',
        'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json'),
        'historical_difficulty_path':str(historical_case/'difficulty.json'),
        'historical_difficulty_sha256':sha(historical_case/'difficulty.json')}
    with execution(r,args.seed,args.candidate,config,factors,historical_case,original_binding,args.private):
        adapter = r.MatchedAvailabilityAdapter(model_name,False)
        model = adapter.build_model('IEMOCAP',config).to(location)
        state_digest = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            state_digest.update(name.encode())
            state_digest.update(str(tensor.dtype).encode())
            state_digest.update(str(tuple(tensor.shape)).encode())
            state_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        binding['initial_model_state_sha256'] = state_digest.hexdigest()
        if args.phase == 'smoke':
            result = r.smoke(adapter,model,train,valid,config,location,case/'smoke'/model_name,binding)
        else:
            result = r.train_pilot(adapter,model,train,valid,config,location,case,binding,resume=args.resume)
    imports = r.capture_runtime_modules(source,forbidden_project_roots=(BASE/'lyx-msa',),lock=r.verify_source(source))
    target = case/('smoke' if args.phase == 'smoke' else 'runs')/model_name
    dump(target/'execution_receipt.json', {'phase':args.phase, 'binding':binding, 'gpu':gpu,
        'runtime_imports':imports,'test_labels_read':False,'result_sha256':r.digest(result),
        'new_execution_code_sha256':lock['new_files_sha256'], 'finished_utc':datetime.now(timezone.utc).isoformat()})
    verify_lock(args.private)
    print(json.dumps({'phase':args.phase,'seed':args.seed,'candidate':args.candidate,'complete':True}),flush=True)


def gate(private):
    lock = verify_lock(private)
    receipts = {}
    for seed in SEEDS:
        for candidate,(model,profile) in CANDIDATES.items():
            path = case_path(private,seed,candidate)/'smoke'/model/'smoke_receipt.json'
            receipt = read(path)
            if receipt['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json') or receipt['candidate'] != candidate or receipt['seed'] != seed:
                raise ValueError('Smoke source/config/candidate binding differs')
            if not all(receipt[k] is True for k in ('finite_backward','restored_adam','restored_rng','restored_model_exactly','validation_replay_verified')):
                raise ValueError('Actual smoke/checkpoint restoration did not pass')
            if sha(path.parent/'checkpoint_last.pt') != receipt['checkpoint_sha256']:
                raise ValueError('Restoration checkpoint changed')
            execution_receipt = read(path.parent/'execution_receipt.json')
            if execution_receipt['phase'] != 'smoke' or execution_receipt['result_sha256'] != digest(receipt):
                raise ValueError('Smoke runtime provenance/result receipt missing or mismatched')
            receipts[str(path)] = sha(path)
    target = Path(private)/'SMOKE_GATE.json'
    value = {'execution_lock_sha256':sha(Path(private)/'EXECUTION_LOCK.json'),'smoke_receipt_sha256':receipts}
    if target.exists() and read(target) != value:
        raise ValueError('Smoke gate changed')
    if not target.exists():
        dump(target,value)


def schedule(args):
    """Bounded two-process local scheduling; never silently resubmit failures."""
    verify_lock(args.private)
    scheduler_path = Path(args.private)/f'SCHEDULER_{args.phase}.json'
    if scheduler_path.exists():
        previous = read(scheduler_path)
        try:
            os.kill(previous['pid'],0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('A scheduler PID is already alive; do not duplicate submission')
    dump(scheduler_path, {'pid':os.getpid(),'phase':args.phase,'workers':args.workers,
        'execution_lock_sha256':sha(Path(args.private)/'EXECUTION_LOCK.json'),
        'started_utc':datetime.now(timezone.utc).isoformat()})
    if args.phase == 'train':
        gate(args.private)
    pending = [(s,c) for s in SEEDS for c in CANDIDATES]
    active = []
    logs = Path(args.private)/'logs'
    logs.mkdir(exist_ok=True)
    while pending or active:
        while pending and len(active) < args.workers:
            seed,candidate = pending.pop(0)
            model = CANDIDATES[candidate][0]
            target = case_path(args.private,seed,candidate)/('smoke' if args.phase == 'smoke' else 'runs')/model
            receipt = target/('smoke_receipt.json' if args.phase == 'smoke' else 'selection.json')
            if receipt.exists():
                value = read(receipt)
                if value['execution_lock_sha256'] != sha(Path(args.private)/'EXECUTION_LOCK.json'):
                    raise ValueError('Existing output from another execution lock')
                completed = read(target/'execution_receipt.json')
                if completed['result_sha256'] != digest(value):
                    raise ValueError('Existing output lacks matching completed runtime provenance')
                continue
            if target.exists():
                raise FileExistsError(f'Partial run requires explicit audit/resume: {target}')
            log = (logs/f'{args.phase}_{seed}_{candidate}.log').open('x')
            command = [sys.executable,'-u','-B',str(HERE/'pilot.py'),'--phase',args.phase,'--seed',str(seed),
                       '--candidate',candidate,'--private',str(args.private)]
            child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
            active.append((child,log,seed,candidate))
            print(json.dumps({'launched':child.pid,'phase':args.phase,'seed':seed,'candidate':candidate}),flush=True)
        for item in list(active):
            child,log,seed,candidate = item
            status = child.poll()
            if status is not None:
                log.close()
                active.remove(item)
                if status:
                    # Let already-running isolated workers finish, but submit no new work.
                    for p,l,_,_ in active:
                        p.wait();l.close()
                    raise RuntimeError(f'Worker failed {seed}/{candidate}; inspect its log')
        if active:
            time.sleep(1)
    if args.phase == 'smoke':
        gate(args.private)
    record = read(scheduler_path)
    record.update(completed=True,completed_utc=datetime.now(timezone.utc).isoformat())
    dump(scheduler_path,record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('freeze','smoke','train','gate'),required=True)
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--candidate',choices=tuple(CANDIDATES))
    p.add_argument('--schedule',action='store_true')
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    if args.phase == 'freeze':
        make_lock(args.private)
    elif args.phase == 'gate':
        gate(args.private)
    elif args.schedule:
        if args.resume:
            raise ValueError('Resume an audited individual worker, not the entire queue')
        schedule(args)
    else:
        if args.seed is None or args.candidate is None:
            p.error('Individual worker requires seed and candidate')
        run_worker(args)


if __name__ == '__main__':
    main()
