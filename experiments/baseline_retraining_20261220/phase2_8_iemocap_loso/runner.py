"""Fresh-process paired downstream Leave-One-Session-Out training."""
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
SEEDS = (20261203, 20261205, 20261207)
FOLDS = (1, 2, 3, 4)
MODELS = ('m3net', 'cmerc')
STATUS = 'IEMOCAP_LOSO_FROZEN_FEATURE_DIAGNOSTIC'
GPU_BY_FOLD = dict(zip(FOLDS, (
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


def case_path(private, fold, seed):
    if seed not in SEEDS or fold not in FOLDS:
        raise ValueError('Only prescribed LOSO fold and seed may train')
    return Path(private)/f'fold{fold}'/f'seed{seed}'/'cases/IEMOCAP/weighted_nll'


def configuration(seed, model):
    if seed not in SEEDS or model not in MODELS:
        raise ValueError('Scope is prescribed LOSO seeds and two IEMOCAP models')
    config = read(REFERENCE/'runs'/model/'effective.json')['config']
    return {**config, 'seed':seed, 'status':STATUS}


ORDER_POLICY = 'canonical_train_then_validation_preserving_dialogue_and_utterance_order'
BATCH_POLICY = 'original_contiguous_batches_max16_then_greedy_consecutive_split_only_if_over_capacity'


def fold_partition(train, valid, fold):
    if fold not in FOLDS:
        raise ValueError('Heldout session must be 1–4')
    pool = [*train, *valid]
    ids = [str(item['dialogue_id']) for item in pool]
    if len(ids) != len(set(ids)) or any(k[:5] not in tuple(f'Ses0{i}' for i in FOLDS) for k in ids):
        raise ValueError('Train/Validation session or identity scope changed')
    return (
        [{**x, 'split':'train'} for x in pool if str(x['dialogue_id'])[:5] != f'Ses0{fold}'],
        [{**x, 'split':'validation'} for x in pool if str(x['dialogue_id'])[:5] == f'Ses0{fold}'],
    )


def role_summary(items, original_train, original_valid, role):
    import numpy as np
    ids = [str(x['dialogue_id']) for x in items]
    rows = sum(len(x['utterance_ids']) for x in items)
    labels = np.concatenate([x['labels'].cpu().numpy() for x in items])
    known = int((labels >= 0).sum())
    result = {'role':role,'rows':rows,'dialogues':len(items),'known_supervised_rows':known,
              'unknown_context_rows':rows-known,'unknown_supervised_rows':0,
              'supervised_label_counts':np.bincount(labels[labels>=0],minlength=6).tolist(),
              'ordered_dialogues_sha256':digest(ids),
              'ordered_utterances_sha256':digest([[str(x['dialogue_id']),str(u)] for x in items for u in x['utterance_ids']])}
    for previous,members in [('train',original_train),('validation',original_valid)]:
        subset=[x for x in items if str(x['dialogue_id']) in members]
        result[f'original_canonical_{previous}_rows']=sum(len(x['utterance_ids']) for x in subset)
        result[f'original_canonical_{previous}_known_rows']=sum(int((x['labels']>=0).sum()) for x in subset)
    return result


def pool_inputs(r):
    train,tr = r.load_dataset(DATA,'IEMOCAP','train')
    valid,vr = r.load_dataset(DATA,'IEMOCAP','validation')
    source = {'train':tr,'validation':vr}
    if source != read(REFERENCE/'INPUT_MANIFEST.json'):
        raise ValueError('Signed canonical pool differs from reference')
    if len(train)!=108 or len(valid)!=12 or sum(len(x['utterance_ids']) for x in [*train,*valid])!=5810:
        raise ValueError('Canonical pool cardinality changed')
    return train,valid,source


def fold_inputs(train, valid, source, fold):
    original_train={str(x['dialogue_id']) for x in train}
    original_valid={str(x['dialogue_id']) for x in valid}
    fit,held = fold_partition(train,valid,fold)
    tr=role_summary(fit,original_train,original_valid,'train')
    va=role_summary(held,original_train,original_valid,'validation')
    receipt={'train':tr,'validation':va,'canonical_source_input_sha256':digest(source),
             'fold':fold,'order_policy':ORDER_POLICY,'batch_policy':BATCH_POLICY,
             'feature_fit_overlap':{'heldout_original_canonical_train_rows':va['original_canonical_train_rows'],
                 'heldout_original_canonical_train_known_rows':va['original_canonical_train_known_rows'],
                 'scope':'frozen_feature_downstream_only_not_full_session_independent'}}
    return fit,held,receipt


def batch_partition(items, order, config):
    """Preserve all ordinary blocks; split only an oversized consecutive block."""
    order=list(order);size=config['batch_size'];cap=config['max_utterances']
    groups=[];oversized=0
    for offset in range(0,len(order),size):
        block=order[offset:offset+size]
        if sum(len(items[i]['utterance_ids']) for i in block)>cap:
            oversized+=1
        current=[];length=0
        for j in block:
            n=len(items[j]['utterance_ids'])
            if n>cap:raise ValueError('Single dialogue exceeds graph capacity')
            if current and length+n>cap:
                groups.append(current);current=[];length=0
            current.append(j);length+=n
        if current: groups.append(current)
    if [i for group in groups for i in group]!=order: raise ValueError('Batch partition lost traversal')
    return groups,oversized


def batch_evidence(items, order, config):
    groups,oversized=batch_partition(items,order,config)
    return {'batch_count':len(groups),'max_batch_utterances':max(sum(len(items[i]['utterance_ids']) for i in g) for g in groups),
            'oversized_blocks_split':oversized,'batch_groups_sha256':digest(groups)}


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
    sys.path.insert(0,str(SOURCE))
    from baseline_protocol_repair import runner as r
    r.verify_source(SOURCE)
    train,valid,source=pool_inputs(r)
    fold_receipts={}
    for fold in FOLDS:
        fit,held,receipt=fold_inputs(train,valid,source,fold)
        cfg=configuration(SEEDS[0],'m3net')
        receipt['base_train_batch_evidence']=batch_evidence(fit,range(len(fit)),cfg)
        receipt['validation_batch_evidence']=batch_evidence(held,range(len(held)),cfg)
        fold_receipts[str(fold)]=receipt
    fold_manifest=private/'FOLD_MANIFEST.json'
    dump(fold_manifest,fold_receipts)
    files = [fold_manifest,HERE/'runner.py', HERE/'PROTOCOL.md', HERE/'test_runner.py', PHASE26,
             REFERENCE/'INPUT_MANIFEST.json', REFERENCE/'runs/m3net/effective.json',
             REFERENCE/'runs/cmerc/effective.json']
    lock = {'status':STATUS, 'created_utc':datetime.now(timezone.utc).isoformat(),
            'seeds':list(SEEDS),'folds':list(FOLDS),'models':list(MODELS),'epochs':80,
            'gpu_by_fold':GPU_BY_FOLD, 'source':str(SOURCE),
            'source_lock_sha256':sha(SOURCE/'SOURCE_LOCK.json'),
            'source_commit':read(SOURCE/'SOURCE_LOCK.json')['git_commit'],
            'files_sha256':{str(p):sha(p) for p in files},
            'reference_input_sha256':digest(read(REFERENCE/'INPUT_MANIFEST.json')),
            'reference_case':str(REFERENCE),'fold_inputs':{k:digest(v) for k,v in fold_receipts.items()},'test_prohibited':True}
    dump(path, lock)
    return lock


def verify_lock(private):
    lock = read(Path(private)/'EXECUTION_LOCK.json')
    expected = {'status':STATUS, 'seeds':list(SEEDS), 'folds':list(FOLDS), 'models':list(MODELS),
                'epochs':80,'gpu_by_fold':{str(k):v for k,v in GPU_BY_FOLD.items()},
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


def check_smoke(private, fold, seed, model):
    path = case_path(private,fold,seed)/'smoke'/model/'smoke_receipt.json'
    rec = read(path)
    if rec['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json') or rec['fold'] != fold or rec['seed'] != seed or rec['model'] != model:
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
    for fold in FOLDS:
        for seed in SEEDS:
            for model in MODELS:
                path = case_path(private,fold,seed)/'smoke'/model/'smoke_receipt.json'
                receipts[str(path)] = check_smoke(private,fold,seed,model)
    value = {'execution_lock_sha256':sha(Path(private)/'EXECUTION_LOCK.json'),
             'smoke_receipt_sha256':receipts}
    target = Path(private)/'SMOKE_GATE.json'
    if target.exists() and read(target) != value:
        raise ValueError('Existing smoke gate changed')
    if not target.exists():
        dump(target, value)
    return value


@contextmanager
def execution(r, fold, seed, model, config, case, private):
    """Reuse original optimizer/objectives; only Brier and provenance instrumentation."""
    import numpy as np
    original = {n:getattr(r,n) for n in ('SEED','STATUS','configuration','jobs','validate',
                'validation_replay','require_all_smokes','order_for_training','ranked_train','official_batches','stress_groups')}

    def validate(adapter, model, items, cfg, location, export=None):
        if any(x['split'] != 'validation' for x in items):
            raise ValueError('Validation helper accepts Validation only')
        with tempfile.TemporaryDirectory(prefix='phase2_8_val_', dir=private) as temp:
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
            raise ValueError('All 24 real smokes must pass')
        if len(current['smoke_receipt_sha256']) != len(FOLDS)*len(SEEDS)*len(MODELS):
            raise ValueError('Incomplete smoke gate')
        for path, expected in current['smoke_receipt_sha256'].items():
            if sha(path) != expected:
                raise ValueError('Smoke gate receipt changed')

    def ranked_train(location, train, cfg, binding):
        order, lineage = original['ranked_train'](location,train,cfg,binding)
        if model == 'cmerc':
            difficulty_path = case/'difficulty.json'
            receipt = read(case/'difficulty_execution_receipt.json')
            if receipt['binding']['fold'] != fold or receipt['result_sha256'] != digest(read(difficulty_path)) or receipt['phase'] != 'difficulty':
                raise ValueError('Difficulty runtime receipt changed')
            lineage = {**lineage, 'source_seed':seed,'source_fold':fold,'path':str(difficulty_path),
                       'paired_m3net_selection_path':str(case/'runs/m3net/selection.json'),
                       'frozen_historical_teacher':False}
        return order,lineage

    def order_for_training(items, cfg, ranked, epoch):
        order, ratio = original['order_for_training'](items, cfg, ranked, epoch)
        path = case/'runs'/model/'training_orders.jsonl'
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows if row['epoch'] < epoch))
        r.append(path, {'fold':fold,'seed':seed,'model':model,'epoch':epoch,
                       'train_order_sha256':digest(order),'train_dialogues':len(order),
                       'course_ratio':ratio,**batch_evidence(items,order,cfg)})
        return order, ratio

    def official_batches(items, order, cfg, location):
        groups,_=batch_partition(items,order,cfg)
        for group in groups:
            yield from original['official_batches'](items,group,cfg,location)

    def stress_groups(items, cfg):
        groups,_=batch_partition(items,range(len(items)),cfg)
        packed=max(groups,key=lambda g:sum(len(items[i]['utterance_ids']) for i in g))
        padded=max(groups,key=lambda g:len(g)*max(len(items[i]['utterance_ids']) for i in g))
        return packed,padded

    r.official_batches,r.stress_groups=official_batches,stress_groups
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
    case = case_path(args.private,args.fold,args.seed)
    case.mkdir(parents=True,exist_ok=True)
    location,gpu = r.device(GPU_BY_FOLD[args.fold])
    r.seed_everything(args.seed)
    original_train,original_valid,source=pool_inputs(r)
    train,valid,inputs=fold_inputs(original_train,original_valid,source,args.fold)
    inputs['base_train_batch_evidence']=batch_evidence(train,range(len(train)),config)
    inputs['validation_batch_evidence']=batch_evidence(valid,range(len(valid)),config)
    if digest(inputs)!=lock['fold_inputs'][str(args.fold)]:
        raise ValueError('Frozen LOSO fold inputs changed')
    if (case/'INPUT_MANIFEST.json').exists() and read(case/'INPUT_MANIFEST.json') != inputs:
        raise ValueError('Candidate input changed')
    if not (case/'INPUT_MANIFEST.json').exists():
        dump(case/'INPUT_MANIFEST.json',inputs)
    with execution(r,args.fold,args.seed,args.model,config,case,args.private):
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
            'fold':args.fold,'seed':args.seed,'model':args.model,'status':STATUS,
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
    print(json.dumps({'phase':args.phase,'fold':args.fold,'seed':args.seed,'model':args.model,'complete':True}),flush=True)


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
    dump(scheduler_path, {'pid':os.getpid(),'phase':phase,'gpu_by_fold':GPU_BY_FOLD,
        'execution_lock_sha256':sha(private/'EXECUTION_LOCK.json'),
        'started_utc':datetime.now(timezone.utc).isoformat()})
    # Interleave folds and seeds, preserving same-fold/seed model ordering.
    queues = {(fold,seed):([('smoke',m) for m in MODELS] if phase=='smoke' else
                           [('train','m3net'),('difficulty','m3net'),('train','cmerc')])
              for seed in SEEDS for fold in FOLDS}
    active = []
    logs = private/'logs'; logs.mkdir(exist_ok=True)
    while active or any(queues.values()):
        for (fold,seed),pending in queues.items():
            if not pending or any(job[2:4]==(fold,seed) for job in active):
                continue
            uuid=GPU_BY_FOLD[fold]
            capacity=1
            cap_path=private/'GPU_CAPACITY.json'
            if cap_path.exists():capacity=read(cap_path)['workers_per_gpu']
            if capacity not in (1,2):raise ValueError('GPU worker capacity must be 1 or 2')
            if sum(job[2]==fold for job in active)>=capacity:continue
            stage,model=pending[0]
            case=case_path(private,fold,seed)
            if stage=='difficulty':
                result=case/'difficulty.json';receipt=case/'difficulty_execution_receipt.json'
            else:
                folder=case/('smoke' if stage=='smoke' else 'runs')/model
                result=folder/('smoke_receipt.json' if stage=='smoke' else 'selection.json')
                receipt=folder/'execution_receipt.json'
            if result.exists():
                if read(receipt)['result_sha256']!=digest(read(result)) or read(result)['execution_lock_sha256']!=sha(private/'EXECUTION_LOCK.json'):
                    raise ValueError('Previously completed receipt differs')
                pending.pop(0);continue
            if stage!='difficulty' and folder.exists():
                raise FileExistsError(f'Partial run requires explicit audit/resume: {folder}')
            memory=gpu_memory(uuid)
            if memory['memory_total_mib']-memory['memory_used_mib']<3000:continue
            log=(logs/f'{stage}_fold{fold}_{seed}_{model}.log').open('x')
            command=[sys.executable,'-u','-B',str(HERE/'runner.py'),'--phase',stage,
                     '--private',str(private),'--fold',str(fold),'--seed',str(seed),'--model',model]
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                  env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':uuid})
            pending.pop(0);active.append((child,log,fold,seed,stage,model))
            event={'pid':child.pid,'fold':fold,'seed':seed,'phase':stage,'model':model,
                   'gpu_uuid':uuid,'gpu_before_launch':memory,'workers_per_gpu':capacity}
            with (logs/'launches.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True);time.sleep(1)
        for item in list(active):
            child,log,fold,seed,stage,model=item;status=child.poll()
            if status is not None:
                log.close();active.remove(item)
                if status:
                    for p,l,*_ in active:p.wait();l.close()
                    raise RuntimeError(f'{fold}/{seed}/{stage}/{model} failed; inspect log')
        if active or any(queues.values()):time.sleep(1)
    if phase == 'smoke':gate(private)
    rec=read(scheduler_path);rec.update(completed=True,completed_utc=datetime.now(timezone.utc).isoformat())
    dump(scheduler_path,rec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('freeze','smoke','train','difficulty'),required=True)
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--fold',type=int,choices=FOLDS)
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
        if args.fold is None or args.seed is None or args.model is None:
            parser.error('Individual worker requires fold, Seed and model')
        run_worker(args)


if __name__=='__main__':
    main()
