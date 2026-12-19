"""Phase 2.6 signed IEMOCAP learning-rate strategy runner."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1]/'baseline_retraining_20261214/phase2_5_iemocap_ranking_confirmation'
spec = importlib.util.spec_from_file_location('phase25_pilot', PREVIOUS/'pilot.py')
phase25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase25)
BASE, DATA, SEEDS, EPOCHS = phase25.BASE, phase25.DATA, phase25.SEEDS, phase25.EPOCHS
read, sha, digest, dump = phase25.read, phase25.sha, phase25.digest, phase25.dump
paths, brier, load_factors = phase25.paths, phase25.brier, phase25.load_factors
CANDIDATES = {f'{model}_{strategy}': (model, strategy)
              for model in ('m3net', 'cmerc') for strategy in ('fixed_2e4', 'cosine')}
STATUS = 'VALIDATION_ONLY_LR_STRATEGY'
INITIAL_LR, ETA_MIN = 2e-4, 1e-6
GPU_BY_SEED = dict(zip(SEEDS, (
    'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248',
    'GPU-eed2f34f-b4c0-7b7a-498e-71a026e30c5a',
    'GPU-d17e4326-9d3b-2025-fbf8-c9b0d16623a0')))
PHASE25_PRIVATE = BASE/'.lyx-baseline-phase2_5-runs-20261219'
PHASE24_PRIVATE = BASE/'.lyx-baseline-phase2_4-runs-20261214'


def case_path(private, seed, candidate):
    if candidate not in CANDIDATES:
        raise ValueError('Only prescribed learning-rate candidates are allowed')
    paths(seed)
    return Path(private)/f'seed{seed}'/candidate/'cases/IEMOCAP/weighted_nll'


def expected_lr(strategy, completed_epochs):
    if strategy not in ('fixed_2e4', 'cosine') or not 0 <= completed_epochs <= EPOCHS:
        raise ValueError('Invalid learning-rate strategy or epoch')
    if strategy == 'fixed_2e4':
        return INITIAL_LR
    return ETA_MIN + (INITIAL_LR-ETA_MIN)*(1+math.cos(math.pi*completed_epochs/EPOCHS))/2


def optimizer_lr(optimizer):
    values = {group['lr'] for group in optimizer.param_groups}
    if len(values) != 1:
        raise ValueError('Expected a single common Adam learning rate')
    return values.pop()


def make_scheduler(optimizer, config):
    import torch
    strategy = config['lr_strategy']
    if strategy == 'fixed_2e4':
        return None
    if strategy != 'cosine' or config['T_max'] != EPOCHS or config['eta_min'] != ETA_MIN:
        raise ValueError('Unapproved scheduler settings')
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['T_max'], eta_min=config['eta_min'])


def check_lr(optimizer, scheduler, config, completed):
    actual = optimizer_lr(optimizer)
    if not math.isclose(actual, expected_lr(config['lr_strategy'], completed), rel_tol=1e-12, abs_tol=1e-16):
        raise ValueError(f'Actual optimizer LR mismatch at completed epoch {completed}: {actual}')
    if scheduler is not None and (scheduler.last_epoch != completed or scheduler.get_last_lr() != [actual]):
        raise ValueError('Cosine scheduler epoch/state differs from actual Adam LR')
    return actual


def scheduler_state(scheduler):
    return None if scheduler is None else scheduler.state_dict()


def restore_scheduler(scheduler, state):
    if (scheduler is None) != (state is None):
        raise ValueError('Checkpoint scheduler strategy changed')
    if scheduler is not None:
        scheduler.load_state_dict(state)


def make_lock(private):
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    target = private/'EXECUTION_LOCK.json'
    if target.exists():
        raise FileExistsError('Preserve execution lock')
    files = [HERE/'pilot.py', HERE/'PROTOCOL.md', HERE/'A_REFERENCE_AUDIT.json',
             PREVIOUS/'pilot.py', PREVIOUS.parent/'phase2_4_training_repair/factors.py',
             PREVIOUS.parent/'phase2_4_training_repair/FACTOR_REFERENCE.json',
             PREVIOUS.parent/'phase2_3_cmerc_dynamics/geometry.py']
    if not all(p.is_file() for p in files):
        raise ValueError('Source, protocol and A reference audit are required before freezing')
    history = {}
    old_lock = phase25.verify_lock(PHASE25_PRIVATE)
    for seed in SEEDS:
        source, case = paths(seed)
        history[str(seed)] = {'source': str(source), 'case': str(case),
            'source_lock_sha256': sha(source/'SOURCE_LOCK.json'),
            'source_commit': read(source/'SOURCE_LOCK.json')['git_commit'],
            'files_sha256': {str(case/p): sha(case/p) for p in (
                'INPUT_MANIFEST.json', 'difficulty.json', 'runs/m3net/selection.json',
                'runs/m3net/checkpoint_best.pt', 'runs/cmerc/effective.json',
                'runs/m3net/effective.json')}}
        for name, expected in old_lock['history'][str(seed)]['files_sha256'].items():
            if history[str(seed)]['files_sha256'].get(name) != expected:
                raise ValueError('Prior historical asset changed')
        baseline = phase25.case_path(PHASE25_PRIVATE, seed, 'cmerc_rank_mean')/'runs/cmerc'
        original_m3 = PHASE24_PRIVATE/f'seed{seed}/m3net_control/cases/IEMOCAP/weighted_nll/runs/m3net'
        for name in ('selection.json', 'effective.json', 'training_orders.jsonl'):
            for base in (baseline, original_m3):
                path = base/name
                history[str(seed)]['files_sha256'][str(path)] = sha(path)
        history[str(seed)]['initial_states'] = {
            'm3net': read(original_m3/'effective.json')['initial_model_state_sha256'],
            'cmerc': read(baseline/'effective.json')['initial_model_state_sha256']}
    value = {'status': STATUS, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': list(SEEDS), 'candidates': CANDIDATES, 'epochs': EPOCHS,
        'new_files_sha256': {str(p): sha(p) for p in files}, 'history': history,
        'data_root': str(DATA), 'gpu_by_seed': GPU_BY_SEED, 'max_concurrency': 6,
        'test_prohibited': True, 'phase25_execution_lock_sha256': sha(PHASE25_PRIVATE/'EXECUTION_LOCK.json')}
    dump(target, value)
    return value


def verify_lock(private):
    lock = read(Path(private)/'EXECUTION_LOCK.json')
    if (lock['seeds'] != list(SEEDS) or lock['epochs'] != EPOCHS
        or lock['candidates'] != {k:list(v) for k,v in CANDIDATES.items()}
        or lock['gpu_by_seed'] != {str(k):v for k,v in GPU_BY_SEED.items()}):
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
    if sha(PHASE25_PRIVATE/'EXECUTION_LOCK.json') != lock['phase25_execution_lock_sha256']:
        raise ValueError('Phase 2.5 execution lock changed')
    return lock


@contextmanager
def execution(r, seed, candidate, config, factors, historical_case, historical_binding, private):
    # Keep the exact Phase 2.5 objective/gradient/Validation/ordering wrappers.
    # Only their explicit run roster and receipt status differ.
    old = phase25.CANDIDATES, phase25.STATUS, phase25.case_path
    phase25.CANDIDATES = {key:(model, 'rank_mean' if model == 'cmerc' else 'control')
                          for key,(model, strategy) in CANDIDATES.items()}
    phase25.STATUS, phase25.case_path = STATUS, case_path
    try:
        with phase25.execution(r, seed, candidate, config, factors,
                               historical_case, historical_binding, private):
            yield
    finally:
        phase25.CANDIDATES, phase25.STATUS, phase25.case_path = old


def smoke(r, adapter, model, train, valid, config, location, output, binding):
    import torch
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = make_scheduler(optimizer, config)
    smoke_lr = check_lr(optimizer, scheduler, config, 0)
    teacher = r.make_teacher(adapter, model, config, location)
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    model.train()
    losses = []
    for index, group in enumerate(r.stress_groups(train, config), 1):
        batch = next(r.official_batches(train, group, config, location))
        losses.append(r.step(adapter, model, teacher, batch, optimizer, config,
                           output/"gradient_diagnostics.jsonl", "smoke", 1, index))
    r.seed_everything(binding["seed"])
    result = r.validate(adapter, model, valid, config, location)
    if scheduler is not None:
        scheduler.step()
    smoke_next_lr = check_lr(optimizer, scheduler, config, 1)
    path = output/"checkpoint_last.pt"
    r.tensor_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "rng": r.rng_state(), "epoch": 1, "binding": binding,
                      "scheduler": scheduler_state(scheduler)})
    expected_rng = r.rng_probe()
    saved = torch.load(path, map_location="cpu")
    restored = adapter.build_model(config["dataset"], config).to(location)
    restored.load_state_dict(saved["model"], strict=True)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    restored_scheduler = make_scheduler(restored_optimizer, config)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restore_scheduler(restored_scheduler, saved["scheduler"])
    if check_lr(restored_optimizer, restored_scheduler, config, 1) != smoke_next_lr or scheduler_state(restored_scheduler) != scheduler_state(scheduler):
        raise ValueError("Smoke scheduler state restore failed")
    r.restore_rng(saved["rng"])
    replay = r.validate(adapter, restored, valid, config, location)
    replay_check = r.validation_replay(result, replay)
    original_state, restored_state = model.state_dict(), restored.state_dict()
    if (original_state.keys() != restored_state.keys() or
            any(not torch.equal(value, restored_state[name]) for name, value in original_state.items())):
        raise ValueError("Smoke checkpoint model parameter/buffer restore failed")
    if r.rng_probe() != expected_rng or saved["epoch"] != 1:
        raise ValueError("Smoke checkpoint/RNG/Validation replay failed")
    before = optimizer.state_dict(); after = restored_optimizer.state_dict()
    if before["param_groups"] != after["param_groups"] or before["state"].keys() != after["state"].keys():
        raise ValueError("Smoke Adam groups/state inventory changed")
    for key, state in before["state"].items():
        for name, value in state.items():
            other = after["state"][key][name]
            if torch.is_tensor(value):
                if not torch.equal(value.cpu(), other.cpu()):raise ValueError("Smoke Adam moments changed")
            elif value != other:raise ValueError("Smoke Adam scalar state changed")
    receipt = {**binding, "status": STATUS, "phase": "smoke", "config": config,
        "finite_backward": True, "restored_adam": True, "restored_rng": True,
        "restored_epoch": 1, "restored_model_exactly": True,
        "restored_scheduler": True, "smoke_lr": smoke_lr, "smoke_next_lr": smoke_next_lr,
        "validation_replay_verified": True, "validation_replay": replay_check, "validation": result,
        "checkpoint_sha256": sha(path), "optimizer_steps": 2,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.monotonic()-begin}
    dump(output/"smoke_receipt.json", receipt)
    return receipt


def train_pilot(r, adapter, model, train, valid, config, location, case, binding, *, resume=False):
    import torch
    r.require_all_smokes(case.parents[2], binding)
    smoke_sha = r.require_smoke(case, config["model"], binding)
    ranked, lineage = r.ranked_train(case, train, config, binding)
    output = case/"runs"/config["model"]
    output.mkdir(parents=True, exist_ok=resume)
    if (output/"selection.json").exists():raise FileExistsError("Completed Pilot is immutable")
    effective = {"config": config, **binding, "difficulty": lineage, "smoke_receipt_sha256": smoke_sha,
                 "started_from_baseline_weights": False, "test_labels_read": False}
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = make_scheduler(optimizer, config)
    teacher = r.make_teacher(adapter, model, config, location)
    start_epoch, best, selected_epoch, history = 1, -1., 0, []
    elapsed_before = 0.
    if resume:
        saved = torch.load(output/"checkpoint_last.pt", map_location="cpu")
        if saved["effective"] != effective or json.loads((output/"effective.json").read_bytes()) != effective:
            raise ValueError("Complete resume requires unchanged source/config/inputs/teacher")
        model.load_state_dict(saved["model"], strict=True);optimizer.load_state_dict(saved["optimizer"])
        restore_scheduler(scheduler, saved["scheduler"])
        check_lr(optimizer, scheduler, config, saved["epoch"])
        r.restore_rng(saved["rng"])
        start_epoch, best, selected_epoch, history = saved["epoch"]+1, saved["best"], saved["selected_epoch"], saved["history"]
        if [r["epoch"] for r in history] != list(range(1,start_epoch)):
            raise ValueError("Incomplete checkpoint epoch history")
        if sha(output/"checkpoint_best.pt") != saved["best_checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed before resume")
        elapsed_before = saved["elapsed_seconds"]
        # Discard only uncommitted diagnostic rows after the last complete epoch.
        diag_path = output/"gradient_diagnostics.jsonl"
        if diag_path.exists():
            rows = [json.loads(line) for line in diag_path.read_text().splitlines()]
            diag_path.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows if r["epoch"] < start_epoch))
    else:
        dump(output/"effective.json", effective)
    begin = time.monotonic();optimizer_updates = sum(row["optimizer_updates"] for row in history)
    for epoch in range(start_epoch, config["epochs"]+1):
        lr = check_lr(optimizer, scheduler, config, epoch-1)
        tick = time.monotonic();r.seed_everything(binding["seed"])
        order, ratio = r.order_for_training(train, config, ranked, epoch)
        if teacher is not None:teacher.load_state_dict(model.state_dict(), strict=True)
        model.train();torch.cuda.reset_peak_memory_stats()
        sums, updates, real_count, known_count, skipped = {}, 0, 0, 0, 0
        for index, batch in enumerate(r.official_batches(train, order, config, location), 1):
            real_count += int(batch["umask"].sum());known_count += int(batch["label_mask"].sum())
            result = r.step(adapter,model,teacher,batch,optimizer,config,output/"gradient_diagnostics.jsonl","train",epoch,index)
            if result is None:skipped += 1;continue
            for name,value in result["terms"].items():sums[name] = sums.get(name,0.)+value
            updates += 1
        if not updates:raise ValueError("An epoch has no known-label optimizer updates")
        optimizer_updates += updates
        r.seed_everything(binding["seed"]);validation = r.validate(adapter,model,valid,config,location)
        if validation["weighted_f1"] > best:
            best, selected_epoch = validation["weighted_f1"], epoch
            r.tensor_save(output/"checkpoint_best.pt", {"model":model.state_dict(),"epoch":epoch,
                "effective":effective,"validation":validation})
        if scheduler is not None:
            scheduler.step()
        next_lr = check_lr(optimizer, scheduler, config, epoch)
        row = {"epoch":epoch,"lr":lr,"next_lr":next_lr,"train":{k:v/updates for k,v in sums.items()},"validation":validation,
            "train_dialogues":len(order),"train_utterances":real_count,"train_supervised":known_count,
            "optimizer_updates":updates,"skipped_unsupervised_batches":skipped,"course_ratio":ratio,
            "selected_epoch":selected_epoch,"epoch_seconds":time.monotonic()-tick,
            "peak_gpu_bytes":torch.cuda.max_memory_allocated(),"peak_gpu_reserved_bytes":torch.cuda.max_memory_reserved()}
        history.append(row)
        elapsed = elapsed_before+time.monotonic()-begin
        r.tensor_save(output/"checkpoint_last.pt", {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
            "rng":r.rng_state(),"scheduler":scheduler_state(scheduler),"epoch":epoch,"best":best,"selected_epoch":selected_epoch,"history":history,
            "effective":effective,"best_checkpoint_sha256":sha(output/"checkpoint_best.pt"),"elapsed_seconds":elapsed})
        (output/"epochs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in history))
        print(json.dumps({"dataset":config["dataset"],"model":config["model"],"objective":config["objective"],**row}),flush=True)
    saved = torch.load(output/"checkpoint_best.pt", map_location="cpu")
    model.load_state_dict(saved["model"], strict=True);r.seed_everything(binding["seed"])
    selected = r.validate(adapter,model,valid,config,location,output/"validation_predictions.npz")
    replay_check = r.validation_replay(history[selected_epoch-1]["validation"], selected)
    record = {"dataset":config["dataset"],"objective":config["objective"],"model":config["model"],"seed":binding["seed"],
        "status":STATUS,**binding,"selected_epoch":selected_epoch,"selected_validation_weighted_f1":best,
        "selected_validation":selected,"epochs_completed":len(history),"optimizer_updates":optimizer_updates,
        "checkpoint_sha256":sha(output/"checkpoint_best.pt"),"last_checkpoint_sha256":sha(output/"checkpoint_last.pt"),
        "effective_config_sha256":sha(output/"effective.json"),"epochs_sha256":sha(output/"epochs.jsonl"),
        "diagnostics_sha256":sha(output/"gradient_diagnostics.jsonl"),"difficulty":lineage,
        "test_labels_read":False,"criterion":"validation_weighted_f1",
        "validation_replay_verified":True,"validation_replay":replay_check,
        "final_next_lr":check_lr(optimizer,scheduler,config,config["epochs"]),
        "scheduler_last_epoch":None if scheduler is None else scheduler.last_epoch,
        "elapsed_seconds":elapsed_before+time.monotonic()-begin}
    dump(output/"selection.json",record)
    return record


def run_worker(args):
    lock = verify_lock(args.private)
    source, historical_case = paths(args.seed)
    sys.path.insert(0, str(source))
    from baseline_protocol_repair import runner as r
    r.verify_source(source)
    factors = load_factors()
    model_name, strategy = CANDIDATES[args.candidate]
    ranking_profile = 'rank_mean' if model_name == 'cmerc' else 'control'
    original_effective = read(historical_case/'runs'/model_name/'effective.json')
    original_binding = {k:original_effective[k] for k in ('source_lock_sha256','source_commit','input_sha256','config_sha256','test_labels_read')}
    config = {**original_effective['config'], 'model':model_name, 'epochs':EPOCHS, 'status':STATUS,
              'lr':INITIAL_LR, 'lr_strategy':strategy,
              'eta_min':ETA_MIN if strategy == 'cosine' else None,
              'T_max':EPOCHS if strategy == 'cosine' else None}
    case = case_path(args.private, args.seed, args.candidate)
    case.mkdir(parents=True, exist_ok=True)
    location,gpu = r.device(GPU_BY_SEED[args.seed])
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
    binding = {'source_lock_sha256':sha(source/'SOURCE_LOCK.json'),
        'source_commit':lock['history'][str(args.seed)]['source_commit'],
        'input_sha256':r.digest(inputs), 'config_sha256':r.digest(config), 'test_labels_read':False,
        'execution_lock_sha256':sha(Path(args.private)/'EXECUTION_LOCK.json'),
        'candidate':args.candidate,'profile':strategy,'ranking_profile':ranking_profile,
        'seed':args.seed,'pilot_epochs':EPOCHS,
        'control_candidate':'m3net_control' if model_name == 'm3net' else 'cmerc_rank_mean',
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
        if binding['initial_model_state_sha256'] != lock['history'][str(args.seed)]['initial_states'][model_name]:
            raise ValueError('Candidate initialization differs from signed same-Seed reference')
        if args.phase == 'smoke':
            result = smoke(r,adapter,model,train,valid,config,location,case/'smoke'/model_name,binding)
        else:
            result = train_pilot(r,adapter,model,train,valid,config,location,case,binding,resume=args.resume)
    imports = r.capture_runtime_modules(source,forbidden_project_roots=(BASE/'lyx-msa',),lock=r.verify_source(source))
    target = case/('smoke' if args.phase == 'smoke' else 'runs')/model_name
    dump(target/'execution_receipt.json', {'phase':args.phase, 'binding':binding, 'gpu':gpu,
        'runtime_imports':imports,'test_labels_read':False,'result_sha256':r.digest(result),
        'new_execution_code_sha256':lock['new_files_sha256'], 'finished_utc':datetime.now(timezone.utc).isoformat()})
    verify_lock(args.private)
    print(json.dumps({'phase':args.phase,'seed':args.seed,'candidate':args.candidate,'complete':True}),flush=True)


def gate(private):
    verify_lock(private)
    receipts = {}
    for seed in SEEDS:
        for candidate,(model,strategy) in CANDIDATES.items():
            path = case_path(private,seed,candidate)/'smoke'/model/'smoke_receipt.json'
            receipt = read(path)
            if receipt['execution_lock_sha256'] != sha(Path(private)/'EXECUTION_LOCK.json') or receipt['candidate'] != candidate or receipt['seed'] != seed:
                raise ValueError('Smoke source/config/candidate binding differs')
            if not all(receipt[k] is True for k in ('finite_backward','restored_adam','restored_rng','restored_model_exactly','validation_replay_verified','restored_scheduler')):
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


def gpu_memory(uuid):
    raw = subprocess.check_output(['nvidia-smi','-i',uuid,
        '--query-gpu=uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    actual,used,total,util = map(str.strip,raw.strip().split(','))
    if actual != uuid:
        raise ValueError('GPU query returned unexpected host device')
    return {'memory_used_mib':int(used),'memory_total_mib':int(total),'utilization_pct':int(util)}


def schedule(args):
    """Seed-bound GPU workers, up to two per physical device."""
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
        'gpu_by_seed':GPU_BY_SEED,'execution_lock_sha256':sha(Path(args.private)/'EXECUTION_LOCK.json'),
        'started_utc':datetime.now(timezone.utc).isoformat()})
    if args.phase == 'train':
        gate(args.private)
    # Interleave seeds to avoid serializing otherwise independent GPUs.
    pending = [(s,c) for c in CANDIDATES for s in SEEDS]
    active = []
    logs = Path(args.private)/'logs'
    logs.mkdir(exist_ok=True)
    while pending or active:
        # A private capacity file allows increasing the 4-worker initial budget
        # to 6 after observed memory/compute load, without altering the run grid.
        capacity_path = Path(args.private)/'SCHEDULER_CAPACITY.json'
        capacity = read(capacity_path)['workers'] if capacity_path.exists() else args.workers
        if not isinstance(capacity,int) or not 1 <= capacity <= 6:
            raise ValueError('Invalid scheduler capacity')
        for job in pending[:]:
            if len(active) >= capacity:
                break
            seed,candidate = job
            gpu = GPU_BY_SEED[seed]
            if sum(item[2] == seed for item in active) >= 2:
                continue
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
                pending.remove(job)
                continue
            if target.exists():
                raise FileExistsError(f'Partial run requires explicit audit/resume: {target}')
            memory = gpu_memory(gpu)
            if memory['memory_total_mib']-memory['memory_used_mib'] < 3000:
                continue
            log = (logs/f'{args.phase}_{seed}_{candidate}.log').open('x')
            command = [sys.executable,'-u','-B',str(HERE/'pilot.py'),'--phase',args.phase,'--seed',str(seed),
                       '--candidate',candidate,'--private',str(args.private)]
            env = {**os.environ,'CUDA_VISIBLE_DEVICES':gpu,'CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
            child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            active.append((child,log,seed,candidate))
            pending.remove(job)
            event = {'launched':child.pid,'phase':args.phase,'seed':seed,'candidate':candidate,
                     'gpu_uuid':gpu,'gpu_before_launch':memory,'capacity':capacity}
            with (logs/'launches.jsonl').open('a') as stream:
                stream.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
            # Stagger starts on the same host and allow startup allocations to settle.
            time.sleep(1)
        for item in list(active):
            child,log,seed,candidate = item
            status = child.poll()
            if status is not None:
                log.close()
                active.remove(item)
                if status:
                    for p,l,_,_ in active:
                        p.wait();l.close()
                    raise RuntimeError(f'Worker failed {seed}/{candidate}; inspect its log')
        if active or pending:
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
    p.add_argument('--workers',type=int,choices=range(1,7),default=4)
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
