"""Synthetic CPU-only acceptance gates; never launch a real worker or Test I/O."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from baseline_protocol_repair.test_report import input_manifest, replay, validation
from . import launch
from .protocol import REPLICATES, all_jobs, configuration


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def setup_source(tmp_path):
    snapshot = tmp_path/'snapshot'; snapshot.mkdir()
    dump(snapshot/'SOURCE_LOCK.json', {'synthetic': True})
    return {'snapshot': str(snapshot), 'git_commit': 'a'*40,
            'mutable_repository': str(tmp_path/'mutable')}


def fixture_smoke(private, task, lock):
    replicate, _, dataset, objective, model = task
    config = configuration(dataset, model, objective, replicate)
    case = private/replicate/'cases'/dataset/objective
    dump(case/'INPUT_MANIFEST.json', input_manifest(dataset))
    _, binding = launch.expected_binding(private, task, lock)
    target = launch.receipt_path(private, task)
    target.parent.mkdir(parents=True, exist_ok=True)
    (target.parent/'checkpoint_last.pt').write_bytes(b'synthetic smoke checkpoint')
    metric = validation(dataset)
    value = {**binding, 'phase':'smoke', 'config':config, 'status':config['status'],
             'finite_backward':True, 'restored_adam':True, 'restored_rng':True,
             'restored_model_exactly':True, 'validation_replay_verified':True,
             'restored_epoch':1, 'optimizer_steps':2, 'validation':metric,
             'validation_replay':replay(metric),
             'checkpoint_sha256':launch.sha256(target.parent/'checkpoint_last.pt')}
    dump(target,value)
    return value


def fixture_train(private, task, lock):
    replicate, _, dataset, objective, model = task
    smoke_task = (replicate,'smoke',dataset,objective,model)
    fixture_smoke(private,smoke_task,lock)
    config,binding = launch.expected_binding(private,task,lock)
    target = launch.receipt_path(private,task); target.parent.mkdir(parents=True,exist_ok=True)
    for name in ('checkpoint_best.pt','checkpoint_last.pt'):
        (target.parent/name).write_bytes(b'synthetic checkpoint')
    metrics = validation(dataset)
    epochs = [{'epoch':e,'optimizer_updates':1,'validation':metrics} for e in range(1,config['epochs']+1)]
    (target.parent/'epochs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in epochs))
    (target.parent/'gradient_diagnostics.jsonl').write_text('synthetic already-signed private diagnostics\n')
    lineage = None
    if model == 'cmerc':
        difficulty_task = (replicate,'difficulty',dataset,objective,'m3net')
        fixture_difficulty(private,difficulty_task,lock)
        dpath=launch.receipt_path(private,difficulty_task);teacher=launch.read(dpath)
        lineage={'sha256':launch.sha256(dpath),'teacher_checkpoint_sha256':teacher['m3net_checkpoint_sha256']}
    effective={**binding,'config':config,'started_from_baseline_weights':False,'difficulty':lineage,
               'smoke_receipt_sha256':launch.sha256(launch.receipt_path(private,smoke_task))}
    dump(target.parent/'effective.json',effective)
    value={**binding,'dataset':dataset,'objective':objective,'model':model,'seed':config['seed'],
           'status':config['status'],'criterion':'validation_weighted_f1','epochs_completed':config['epochs'],
           'selected_epoch':1,'selected_validation_weighted_f1':metrics['weighted_f1'],
           'selected_validation':metrics,'optimizer_updates':config['epochs'],'difficulty':lineage,
           'validation_replay_verified':True,'validation_replay':replay(metrics)}
    for filename,field in [('checkpoint_best.pt','checkpoint_sha256'),('checkpoint_last.pt','last_checkpoint_sha256'),
                           ('effective.json','effective_config_sha256'),('epochs.jsonl','epochs_sha256'),
                           ('gradient_diagnostics.jsonl','diagnostics_sha256')]:
        value[field]=launch.sha256(target.parent/filename)
    dump(target,value);return value


def fixture_difficulty(private,task,lock):
    replicate,_,dataset,objective,_=task
    m3=(replicate,'train',dataset,objective,'m3net')
    if not launch.receipt_path(private,m3).exists():fixture_train(private,m3,lock)
    teacher_path=launch.receipt_path(private,m3);teacher=launch.read(teacher_path)
    config,binding=launch.expected_binding(private,task,lock)
    total,known=launch.COUNTS[dataset]['train'];n=108 if dataset=='IEMOCAP' else 1038
    rows=[{'id':str(i),'known':0,'utterances':0,'difficulty':.2} for i in range(n)]
    rows[0].update(known=known,utterances=total)
    value={**binding,'dataset':dataset,'objective':objective,'model':'m3net','seed':config['seed'],
           'status':config['status'],'role':'train','context_rows':total,'known_supervised_rows':known,
           'unknown_supervised_rows':0,'m3net_checkpoint_sha256':teacher['checkpoint_sha256'],
           'm3net_selection_sha256':launch.sha256(teacher_path),'dialogues':rows}
    dump(launch.receipt_path(private,task),value);return value


def test_predeclared_counts_and_seed_isolated_topological_dependencies():
    smoke=launch.tasks_for_stage('smoke');pilot=launch.tasks_for_stage('pilot')
    assert len(smoke)==len(set(smoke))==16
    assert len(pilot)==len(set(pilot))==24
    done=set()
    for task in pilot:
        assert set(launch.dependencies(task)) <= done
        assert all(d[0]==task[0] and d[2:4]==task[2:4] for d in launch.dependencies(task))
        done.add(task)
    assert {t[0] for t in smoke} == set(REPLICATES)
    with pytest.raises(ValueError):launch.tasks_for_stage('test')


def test_worker_command_keeps_replica_private_root(tmp_path):
    args=SimpleNamespace(source_root=tmp_path/'data',private=tmp_path/'private')
    task=('official','train','MELD','ce','cmerc');command=launch.worker_command(task,args,'GPU-x')
    assert command[command.index('--private')+1]==str(args.private/'official')
    assert command[command.index('--replicate')+1]=='official'
    assert command[command.index('--dataset')+1]=='MELD'
    assert 'baseline_seed_confirmation.runner' in command
    assert '--seed' not in command
    with pytest.raises(ValueError):launch.receipt_path(args.private,('..','train','MELD','ce','m3net'))


def test_all_sixteen_smokes_are_source_bound_not_presence_cached(tmp_path):
    private=tmp_path/'private';lock=setup_source(tmp_path)
    for task in launch.tasks_for_stage('smoke'):fixture_smoke(private,task,lock)
    launch.require_all_smokes(private,lock)
    task=launch.tasks_for_stage('smoke')[-1];path=launch.receipt_path(private,task)
    value=launch.read(path);value['config']['seed']=1;dump(path,value)
    with pytest.raises(ValueError,match='configuration'):launch.require_all_smokes(private,lock)


def test_missing_smoke_fails_before_any_pilot(tmp_path):
    private=tmp_path/'private';lock=setup_source(tmp_path)
    for task in launch.tasks_for_stage('smoke')[:-1]:fixture_smoke(private,task,lock)
    with pytest.raises(ValueError,match='sixteen'):launch.require_all_smokes(private,lock)


@pytest.mark.parametrize('kind',['source','checkpoint','restore','unknown'])
def test_smoke_rejects_changed_source_weight_state_or_input(tmp_path,kind):
    private=tmp_path/'private';lock=setup_source(tmp_path);task=launch.tasks_for_stage('smoke')[0]
    fixture_smoke(private,task,lock);path=launch.receipt_path(private,task);value=launch.read(path)
    if kind=='source':value['source_commit']='b'*40
    elif kind=='checkpoint':(path.parent/'checkpoint_last.pt').write_bytes(b'changed')
    elif kind=='restore':value['restored_rng']=False
    else:
        source=private/task[0]/'cases'/task[2]/task[3]/'INPUT_MANIFEST.json'
        inputs=launch.read(source);inputs['train']['unknown_supervised_rows']=51;dump(source,inputs)
    dump(path,value)
    with pytest.raises(ValueError):launch.verify_completed(private,task,lock)


def test_completed_teacher_chain_and_earliest_tie_are_checked(tmp_path):
    private=tmp_path/'private';lock=setup_source(tmp_path)
    task=('official','train','IEMOCAP','weighted_nll','cmerc')
    fixture_train(private,task,lock)
    assert launch.verify_completed(private,task,lock)
    path=launch.receipt_path(private,task);value=launch.read(path)
    value['selected_epoch']=2;dump(path,value)
    with pytest.raises(ValueError,match='earliest-best'):launch.verify_completed(private,task,lock)


def test_completed_cmerc_cannot_use_different_seed_teacher(tmp_path):
    private=tmp_path/'private';lock=setup_source(tmp_path)
    task=('additional','train','MELD','ce','cmerc')
    fixture_train(private,task,lock)
    assert launch.verify_completed(private,task,lock)
    dpath=launch.receipt_path(private,('additional','difficulty','MELD','ce','m3net'))
    value=launch.read(dpath);value['seed']=67137;dump(dpath,value)
    with pytest.raises(ValueError,match='identity'):launch.verify_completed(private,task,lock)


def test_partial_directories_are_not_overwritten(tmp_path):
    task=('official','train','MELD','ce','m3net')
    launch.receipt_path(tmp_path,task).parent.mkdir(parents=True)
    with pytest.raises(FileExistsError,match='recovery'):launch.reject_partial_output(tmp_path,task)


def test_live_recorded_pid_blocks_duplicate_launch(tmp_path,monkeypatch):
    path=tmp_path/'state.json';dump(path,{'launches':[{'pid':123}]})
    monkeypatch.setattr(launch.os,'kill',lambda *_:None)
    with pytest.raises(RuntimeError,match='still live'):launch.reject_live_scheduler(path)
    monkeypatch.setattr(launch.os,'kill',Mock(side_effect=ProcessLookupError))
    launch.reject_live_scheduler(path)


def inventory():
    rows=[{'uuid':f'GPU-{i}','health_whitelisted':True} for i in range(4)]
    current={f'GPU-{i}':{'index':i,'name':'NVIDIA TITAN Xp','used_mib':0,'total_mib':12288} for i in range(4)}
    return {'hardware':{'gpu_inventory_at_probe':rows}},current


def test_gpu_inventory_uses_recorded_healthy_host_uuids():
    env,current=inventory();assert launch.healthy_uuids(env,current)==[f'GPU-{i}' for i in range(4)]
    current['GPU-2']['index']=4
    with pytest.raises(ValueError,match='inventory'):launch.healthy_uuids(env,current)


def test_concurrency_reference_is_hash_bound_and_unchanged(tmp_path):
    reference=tmp_path/'reference.json'
    value={'selected_workers_per_gpu':2,'steady_throughput_ratio':1.778,'batch_size':16,'precision':'FP32',
           'one_worker':{'max_worker_peak_gpu_bytes':500},'two_workers':{'max_worker_peak_gpu_bytes':500}}
    dump(reference,value);dump(tmp_path/'FROZEN_CONFIG.json',{'concurrency_reference_sha256':launch.sha256(reference)})
    assert launch.concurrency_policy(tmp_path,reference,2)['workers_per_gpu']==2
    value['batch_size']=8;dump(reference,value)
    with pytest.raises(ValueError,match='signature'):launch.concurrency_policy(tmp_path,reference,2)
    assert launch.concurrency_policy(tmp_path,None,1) is None
    with pytest.raises(ValueError):launch.concurrency_policy(tmp_path,None,3)


def test_failed_worker_stops_dependency_chain_without_launching_successors(tmp_path,monkeypatch):
    lock=setup_source(tmp_path);snapshot=Path(lock['snapshot']);private=tmp_path/'private'
    env,current=inventory();dump(snapshot/'FROZEN_ENVIRONMENT.json',env)
    tasks=[('official','train','MELD','ce','m3net'),('official','difficulty','MELD','ce','m3net'),
           ('official','train','MELD','ce','cmerc')]
    monkeypatch.setattr(launch,'ROOT',snapshot)
    monkeypatch.setattr(launch,'verify_source',lambda _:lock)
    monkeypatch.setattr(launch,'resources',lambda:current)
    monkeypatch.setattr(launch,'tasks_for_stage',lambda _:tasks)
    monkeypatch.setattr(launch,'require_all_smokes',lambda *_:None)
    monkeypatch.setattr(launch,'verify_completed',lambda *_:False)
    process=SimpleNamespace(pid=12345,poll=lambda:1)
    popen=Mock(return_value=process);monkeypatch.setattr(launch.subprocess,'Popen',popen)
    args=SimpleNamespace(snapshot=snapshot,private=private,source_root=tmp_path/'data',stage='pilot',
                         workers_per_gpu=1,concurrency_reference=None)
    with pytest.raises(RuntimeError,match='Stage stopped'):launch.run(args)
    state=launch.read(private/'PILOT_LAUNCH_STATE.json')
    assert popen.call_count==1 and len(state['failed'])==1 and len(state['pending'])==2 and state['running']==0
