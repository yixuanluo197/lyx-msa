"""Fresh-process paired training for the four unseen historical XP04 Seeds."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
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
PREVIOUS = BASE/'.lyx-baseline-phase2_2-runs-20261211/iemocap'
SOURCE = PREVIOUS/'execution_source'
REFERENCE = PREVIOUS/'seed20261205/cases/IEMOCAP/weighted_nll'
PHASE26 = BASE/'.lyx-baseline-phase2_6-runs-20261220/EXECUTION_LOCK.json'
SEEDS = (42, 2024, 3407, 67137)
MODELS = ('m3net', 'cmerc')
STATUS = 'XP04_SEED_CONFIRMATION_VALIDATION_ONLY'
GPU_BY_SEED = dict(zip(SEEDS, (
    'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248',
    'GPU-eed2f34f-b4c0-7b7a-498e-71a026e30c5a',
    'GPU-d17e4326-9d3b-2025-fbf8-c9b0d16623a0',
    'GPU-e53c5e2b-cabd-d4e7-ab11-b12f94557456')))


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_name(path.name+f'.{os.getpid()}.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def case_path(private, seed):
    if seed not in SEEDS:
        raise ValueError('Only prescribed new XP04 seeds may train')
    return Path(private)/f'seed{seed}/cases/IEMOCAP/weighted_nll'


def configuration(seed, model):
    if seed not in SEEDS or model not in MODELS:
        raise ValueError('Scope is four unseen XP04 seeds and two IEMOCAP models')
    config = read(REFERENCE/'runs'/model/'effective.json')['config']
    return {**config, 'seed':seed, 'status':STATUS}


def make_lock(private):
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    path = private/'EXECUTION_LOCK.json'
    if path.exists():
        raise FileExistsError('Preserve previous execution lock')
    history = read(PHASE26)['history']['20261205']
    if str(SOURCE) != history['source'] or sha(SOURCE/'SOURCE_LOCK.json') != history['source_lock_sha256']:
        raise ValueError('Historical source lock differs from signed Phase 2.6 reference')
    for name in ('INPUT_MANIFEST.json', 'runs/m3net/effective.json', 'runs/cmerc/effective.json'):
        p = REFERENCE/name
        if sha(p) != history['files_sha256'][str(p)]:
            raise ValueError(f'Historical input/config changed: {name}')
    files = [HERE/'runner.py', HERE/'PROTOCOL.md', HERE/'test_runner.py', PHASE26,
             REFERENCE/'INPUT_MANIFEST.json', REFERENCE/'runs/m3net/effective.json',
             REFERENCE/'runs/cmerc/effective.json']
    lock = {'status':STATUS, 'created_utc':datetime.now(timezone.utc).isoformat(),
            'seeds':list(SEEDS),'models':list(MODELS),'epochs':80,
            'gpu_by_seed':GPU_BY_SEED, 'source':str(SOURCE),
            'source_lock_sha256':sha(SOURCE/'SOURCE_LOCK.json'),
            'source_commit':read(SOURCE/'SOURCE_LOCK.json')['git_commit'],
            'files_sha256':{str(p):sha(p) for p in files},
            'reference_input_sha256':digest(read(REFERENCE/'INPUT_MANIFEST.json')),
            'reference_case':str(REFERENCE),'test_prohibited':True}
    dump(path, lock)
    return lock


def verify_lock(private):
    lock = read(Path(private)/'EXECUTION_LOCK.json')
    expected = {'status':STATUS, 'seeds':list(SEEDS), 'models':list(MODELS),
                'epochs':80,'gpu_by_seed':{str(k):v for k,v in GPU_BY_SEED.items()},
                'source':str(SOURCE),'test_prohibited':True}
    if any(lock[k] != v for k,v in expected.items()):
        raise ValueError('Protocol changed')
    if sha(SOURCE/'SOURCE_LOCK.json') != lock['source_lock_sha256']:
        raise ValueError('Historical source lock changed')
    for name, value in lock['files_sha256'].items():
        if sha(name) != value:
            raise ValueError(f'Execution source or signed reference changed: {name}')
    return lock


def brier(logp, labels, known):
    import numpy as np
    if logp.shape[0] != len(labels) or not np.array_equal(known, labels >= 0) or not known.any():
        raise ValueError('Canonical Validation Brier alignment mismatch')
    p = np.exp(logp[known].astype(np.float64))
    target = np.eye(p.shape[1], dtype=np.float64)[labels[known]]
    return float(np.mean(np.square(p-target).sum(axis=1)))


def check_smoke(private, seed, model):
    path = case_path(private,seed)/'smoke'/model/'smoke_receipt.json'
    rec = read(path)
    if rec['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json') or rec['seed'] != seed or rec['model'] != model:
        raise ValueError('Smoke source/config/job changed')
    required = ('finite_backward','restored_adam','restored_rng','restored_model_exactly','validation_replay_verified')
    if not all(rec[k] is True for k in required) or sha(path.parent/'checkpoint_last.pt') != rec['checkpoint_sha256']:
        raise ValueError('Real smoke and checkpoint restore failed')
    receipt = read(path.parent/'execution_receipt.json')
    if receipt['phase'] != 'smoke' or receipt['result_sha256'] != digest(rec):
        raise ValueError('Smoke runtime receipt changed')
    return sha(path)


def gate(private):
    verify_lock(private)
    receipts = {}
    for seed in SEEDS:
        for model in MODELS:
            path = case_path(private,seed)/'smoke'/model/'smoke_receipt.json'
            receipts[str(path)] = check_smoke(private,seed,model)
    value = {'execution_lock_sha256':sha(Path(private)/'EXECUTION_LOCK.json'),
             'smoke_receipt_sha256':receipts}
    target = Path(private)/'SMOKE_GATE.json'
    if target.exists() and read(target) != value:
        raise ValueError('Existing smoke gate changed')
    if not target.exists():
        dump(target, value)
    return value


@contextmanager
def execution(r, seed, model, config, case, private):
    """Reuse original optimizer/objectives; only Brier and provenance instrumentation."""
    import numpy as np
    original = {n:getattr(r,n) for n in ('SEED','STATUS','configuration','jobs','validate',
                'validation_replay','require_all_smokes','order_for_training','ranked_train')}

    def validate(adapter, model, items, cfg, location, export=None):
        if any(x['split'] != 'validation' for x in items):
            raise ValueError('Validation helper accepts Validation only')
        with tempfile.TemporaryDirectory(prefix='phase2_7_val_', dir=private) as temp:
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

    def require_all_smokes(unused, binding):
        current = read(Path(private)/'SMOKE_GATE.json')
        if current['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json'):
            raise ValueError('All eight real smokes must pass')
        if len(current['smoke_receipt_sha256']) != len(SEEDS)*len(MODELS):
            raise ValueError('Incomplete smoke gate')
        for path, expected in current['smoke_receipt_sha256'].items():
            if sha(path) != expected:
                raise ValueError('Smoke gate receipt changed')

    def ranked_train(location, train, cfg, binding):
        order, lineage = original['ranked_train'](location,train,cfg,binding)
        if model == 'cmerc':
            difficulty_path = case/'difficulty.json'
            receipt = read(case/'difficulty_execution_receipt.json')
            if receipt['result_sha256'] != digest(read(difficulty_path)) or receipt['phase'] != 'difficulty':
                raise ValueError('Difficulty runtime receipt changed')
            lineage = {**lineage, 'source_seed':seed,'path':str(difficulty_path),
                       'paired_m3net_selection_path':str(case/'runs/m3net/selection.json'),
                       'frozen_historical_teacher':False}
        return order,lineage

    def order_for_training(items, cfg, ranked, epoch):
        order, ratio = original['order_for_training'](items, cfg, ranked, epoch)
        path = case/'runs'/model/'training_orders.jsonl'
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows if row['epoch'] < epoch))
        r.append(path, {'seed':seed,'model':model,'epoch':epoch,
                       'train_order_sha256':digest(order),'train_dialogues':len(order),
                       'course_ratio':ratio})
        return order, ratio

    r.SEED, r.STATUS = seed, STATUS
    r.configuration = lambda dataset, name, objective: configuration(seed,name)
    r.jobs = lambda: [('IEMOCAP','weighted_nll',m) for m in MODELS]
    r.validate, r.validation_replay = validate, validation_replay
    r.require_all_smokes, r.order_for_training, r.ranked_train = require_all_smokes, order_for_training, ranked_train
    try:
        yield
    finally:
        for name,value in original.items():
            setattr(r,name,value)


def run_worker(args):
    lock = verify_lock(args.private)
    if args.phase == 'difficulty' and args.model != 'm3net':
        raise ValueError('Only same-Seed M3Net generates difficulty')
    sys.path.insert(0,str(SOURCE))
    from baseline_protocol_repair import runner as r
    r.verify_source(SOURCE)
    config = configuration(args.seed,args.model)
    case = case_path(args.private,args.seed)
    case.mkdir(parents=True,exist_ok=True)
    location,gpu = r.device(GPU_BY_SEED[args.seed])
    r.seed_everything(args.seed)
    train,tr = r.load_dataset(DATA,'IEMOCAP','train')
    valid,vr = r.load_dataset(DATA,'IEMOCAP','validation')
    inputs = {'train':tr,'validation':vr}
    if inputs != read(REFERENCE/'INPUT_MANIFEST.json') or digest(inputs) != lock['reference_input_sha256']:
        raise ValueError('Canonical Train/Validation input changed')
    if (case/'INPUT_MANIFEST.json').exists() and read(case/'INPUT_MANIFEST.json') != inputs:
        raise ValueError('Candidate input changed')
    if not (case/'INPUT_MANIFEST.json').exists():
        dump(case/'INPUT_MANIFEST.json',inputs)
    with execution(r,args.seed,args.model,config,case,args.private):
        adapter = r.MatchedAvailabilityAdapter(args.model,False)
        model = adapter.build_model('IEMOCAP',config).to(location)
        state = hashlib.sha256()
        for name,tensor in model.state_dict().items():
            state.update(name.encode())
            state.update(str(tensor.dtype).encode())
            state.update(str(tuple(tensor.shape)).encode())
            state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        binding = {'source_lock_sha256':lock['source_lock_sha256'],'source_commit':lock['source_commit'],
            'input_sha256':digest(inputs),'config_sha256':digest(config),'test_labels_read':False,
            'execution_lock_sha256':sha(Path(args.private)/'EXECUTION_LOCK.json'),
            'seed':args.seed,'model':args.model,'status':STATUS,
            'initial_model_state_sha256':state.hexdigest(),
            'train_input_manifest_sha256':sha(case/'INPUT_MANIFEST.json')}
        if args.phase == 'smoke':
            result = r.smoke(adapter,model,train,valid,config,location,case/'smoke'/args.model,binding)
        elif args.phase == 'difficulty':
            result = r.difficulty(adapter,model,train,config,location,case,binding)
        else:
            result = r.train_pilot(adapter,model,train,valid,config,location,case,binding,resume=args.resume)
    imports = r.capture_runtime_modules(SOURCE,forbidden_project_roots=(DATA,),lock=r.verify_source(SOURCE))
    receipt = {'phase':args.phase,'binding':binding,'gpu':gpu,'runtime_imports':imports,
               'test_labels_read':False,'result_sha256':digest(result),
               'new_execution_code_sha256':lock['files_sha256'],
               'finished_utc':datetime.now(timezone.utc).isoformat()}
    if args.phase == 'difficulty':
        target = case/'difficulty_execution_receipt.json'
    else:
        target = case/('smoke' if args.phase=='smoke' else 'runs')/args.model/'execution_receipt.json'
    dump(target,receipt)
    verify_lock(args.private)
    print(json.dumps({'phase':args.phase,'seed':args.seed,'model':args.model,'complete':True}),flush=True)


def gpu_memory(uuid):
    raw = subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True)
    actual,used,total,util = map(str.strip,raw.strip().split(','))
    if actual != uuid:
        raise ValueError('GPU UUID mismatch')
    return {'memory_used_mib':int(used),'memory_total_mib':int(total),'utilization_pct':int(util)}


def schedule(private, phase):
    verify_lock(private)
    if phase == 'train':
        gate(private)
    private = Path(private)
    scheduler_path = private/f'SCHEDULER_{phase}.json'
    if scheduler_path.exists():
        previous = read(scheduler_path)
        try:
            os.kill(previous['pid'],0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('Scheduler already active')
    dump(scheduler_path, {'pid':os.getpid(),'phase':phase,'gpu_by_seed':GPU_BY_SEED,
        'execution_lock_sha256':sha(private/'EXECUTION_LOCK.json'),
        'started_utc':datetime.now(timezone.utc).isoformat()})
    # Independent seed chains. At most two smokes per GPU, one new training job
    # per seed (M3Net -> Train-only difficulty -> CMERC).
    queues = {seed:([('smoke',m) for m in MODELS] if phase=='smoke' else
                     [('train','m3net'),('difficulty','m3net'),('train','cmerc')]) for seed in SEEDS}
    active = []
    logs = private/'logs'; logs.mkdir(exist_ok=True)
    while active or any(queues.values()):
        for seed,pending in queues.items():
            capacity = 2 if phase == 'smoke' else 1
            while pending and sum(job[2]==seed for job in active)<capacity:
                stage,model = pending[0]
                case = case_path(private,seed)
                if stage=='difficulty':
                    result = case/'difficulty.json'
                    receipt = case/'difficulty_execution_receipt.json'
                else:
                    folder = case/('smoke' if stage=='smoke' else 'runs')/model
                    result = folder/('smoke_receipt.json' if stage=='smoke' else 'selection.json')
                    receipt = folder/'execution_receipt.json'
                if result.exists():
                    if read(receipt)['result_sha256'] != digest(read(result)) or read(result)['execution_lock_sha256'] != sha(private/'EXECUTION_LOCK.json'):
                        raise ValueError('Previously completed receipt differs')
                    pending.pop(0)
                    continue
                if stage != 'difficulty' and folder.exists():
                    raise FileExistsError(f'Partial run requires explicit audit/resume: {folder}')
                uuid = GPU_BY_SEED[seed]; memory=gpu_memory(uuid)
                if memory['memory_total_mib']-memory['memory_used_mib'] < 3000:
                    break
                log=(logs/f'{stage}_{seed}_{model}.log').open('x')
                command=[sys.executable,'-u','-B',str(HERE/'runner.py'),'--phase',stage,
                         '--private',str(private),'--seed',str(seed),'--model',model]
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                      env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':uuid})
                pending.pop(0);active.append((child,log,seed,stage,model))
                event={'pid':child.pid,'seed':seed,'phase':stage,'model':model,
                       'gpu_uuid':uuid,'gpu_before_launch':memory}
                with (logs/'launches.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
                time.sleep(1)
        for item in list(active):
            child,log,seed,stage,model=item
            status=child.poll()
            if status is not None:
                log.close();active.remove(item)
                if status:
                    for p,l,*_ in active:p.wait();l.close()
                    raise RuntimeError(f'{seed}/{stage}/{model} failed; inspect log')
        if active or any(queues.values()):time.sleep(1)
    if phase == 'smoke':gate(private)
    rec=read(scheduler_path);rec.update(completed=True,completed_utc=datetime.now(timezone.utc).isoformat())
    dump(scheduler_path,rec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('freeze','smoke','train','difficulty'),required=True)
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.phase=='freeze':make_lock(args.private)
    elif args.schedule:
        if args.phase not in ('smoke','train') or args.resume:
            parser.error('Schedule only smoke or train chains; audit an individual resume separately')
        schedule(args.private,args.phase)
    else:
        if args.seed is None or args.model is None:
            parser.error('Individual worker requires Seed and model')
        run_worker(args)


if __name__=='__main__':
    main()
