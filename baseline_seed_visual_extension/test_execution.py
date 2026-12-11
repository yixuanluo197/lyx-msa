"""CPU-only tests of the fixed Seed scope and inherited execution gates."""
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from baseline_protocol_repair import protocol as old_protocol
from baseline_protocol_repair import runner as old_runner
from baseline_seed_confirmation import launch as old_launch
from baseline_seed_confirmation import test_launch as fixtures
from . import launch, runner
from .protocol import ALL_SEEDS, DATASET, GPU_UUID, GROUPS, SEEDS, STATUS, all_jobs, configuration, group_name, group_seed, jobs


@contextmanager
def fixture_context(monkeypatch):
    with launch.scheduler_context() as scheduler:
        with monkeypatch.context() as local:
            local.setattr(fixtures, 'configuration', scheduler.configuration)
            yield scheduler


def test_exactly_three_new_and_six_analysis_seeds_without_hyperparameter_drift():
    assert SEEDS == (20261205, 20261206, 20261207)
    assert ALL_SEEDS == (1475, 20261203, 20261204, 20261205, 20261206, 20261207)
    assert len(all_jobs()) == 6
    for seed, d, o, m in all_jobs():
        now = configuration(d, m, o, seed); before = old_protocol.configuration(d, m, o)
        assert (d, o) == ('IEMOCAP', 'weighted_nll')
        assert now['seed'] == seed and now['status'] == STATUS
        assert {k:v for k,v in now.items() if k not in ('seed','status')} == {
            k:v for k,v in before.items() if k not in ('seed','status')}
        assert now['epochs'] == 80 and now['lr'] == 1e-4
    assert all(len(jobs(s)) == 2 for s in SEEDS)


@pytest.mark.parametrize('seed', [1475, 20261203, 20261204, 20261208, '20261205', 20261205.0])
def test_unauthorized_or_reused_seed_cannot_train(seed):
    with pytest.raises(ValueError):configuration('IEMOCAP','m3net','weighted_nll',seed)


@pytest.mark.parametrize('dataset,objective', [('MELD','legacy'), ('Test','weighted_nll'), ('IEMOCAP','ce')])
def test_only_iemocap_weighted_nll_is_executable(dataset,objective):
    with pytest.raises(ValueError):configuration(dataset,'m3net',objective,20261205)


def test_seed_group_names_are_exact_and_nontraversable():
    for s in SEEDS:
        assert group_seed(group_name(s)) == s
    for name in ('../seed20261205','seed20261203','official','seed20261205/extra'):
        with pytest.raises(ValueError):group_seed(name)


def test_worker_context_restores_all_historical_bindings_even_on_failure():
    saved={n:getattr(old_runner,n) for n in ('SEED','STATUS','configuration','jobs')}
    with pytest.raises(RuntimeError):
        with runner.execution_context(20261206) as current:
            assert current.SEED == 20261206 and current.STATUS == STATUS
            assert current.jobs() == jobs(20261206)
            assert current.configuration('IEMOCAP','cmerc','weighted_nll')['seed'] == 20261206
            raise RuntimeError('synthetic failure')
    assert all(getattr(old_runner,n) is v for n,v in saved.items())


def test_worker_cli_dispatches_seed_to_unchanged_loop_and_restores_argv(tmp_path,monkeypatch):
    seen={}
    def fake_main():
        import sys
        seen.update(seed=old_runner.SEED,argv=list(sys.argv),jobs=old_runner.jobs())
    monkeypatch.setattr(old_runner,'main',fake_main)
    runner.main(['--seed','20261207','--phase','smoke','--private',str(tmp_path/'seed20261207'),
                 '--source-root',str(tmp_path/'data'),'--objective','weighted_nll','--model','m3net',
                 '--gpu-uuid',GPU_UUID])
    assert seen['seed'] == 20261207 and seen['jobs'] == jobs(20261207)
    assert seen['argv'].count('--dataset') == 1
    assert seen['argv'][seen['argv'].index('--dataset')+1] == DATASET
    with pytest.raises(ValueError,match='matching private'):
        runner.main(['--seed','20261207','--phase','smoke','--private',str(tmp_path/'wrong')])
    with pytest.raises(SystemExit):
        runner.main(['--seed','20261207','--dataset','MELD','--phase','smoke','--private',str(tmp_path/'seed20261207')])


def test_scheduler_six_smokes_and_nine_tasks_have_seed_local_dependencies():
    smokes=launch.tasks_for_stage('smoke');tasks=launch.tasks_for_stage('pilot')
    assert len(smokes)==len(set(smokes))==6
    assert len(tasks)==len(set(tasks))==9
    done=set()
    for task in tasks:
        assert task[0] in GROUPS and task[2:4] == ('IEMOCAP','weighted_nll')
        assert set(launch.dependencies(task)) <= done
        assert all(x[0] == task[0] for x in launch.dependencies(task))
        done.add(task)
    with pytest.raises(ValueError):launch.tasks_for_stage('test')


def test_scheduler_context_restores_original_seed_confirmation_protocol():
    names=('REPLICATES','all_jobs','configuration','jobs','require_all_smokes','worker_command','healthy_uuids','ROOT')
    saved={n:getattr(old_launch,n) for n in names}
    with pytest.raises(RuntimeError):
        with launch.scheduler_context() as scheduler:
            assert len(scheduler.tasks_for_stage('smoke')) == 6
            assert set(scheduler.REPLICATES) == set(GROUPS)
            raise RuntimeError('synthetic failure')
    assert all(getattr(old_launch,n) is v for n,v in saved.items())
    assert len(old_launch.tasks_for_stage('smoke')) == 16


def test_reserved_gpu_zero_identity_and_worker_path(tmp_path):
    environment={'hardware':{'gpu_inventory_at_probe':[{'uuid':GPU_UUID,'health_whitelisted':True},
                                                       {'uuid':'visual-gpu','health_whitelisted':True}]}}
    current={GPU_UUID:{'index':0,'name':'NVIDIA TITAN Xp'},'visual-gpu':{'index':1,'name':'NVIDIA TITAN Xp'}}
    assert launch.healthy_uuids(environment,current) == [GPU_UUID]
    args=SimpleNamespace(source_root=tmp_path/'data',private=tmp_path/'private')
    task=('seed20261205','train','IEMOCAP','weighted_nll','cmerc')
    command=launch.worker_command(task,args,GPU_UUID)
    assert 'baseline_seed_visual_extension.runner' in command
    assert command[command.index('--seed')+1] == '20261205'
    assert command[command.index('--private')+1] == str(args.private/'seed20261205')
    with pytest.raises(ValueError):launch.worker_command(task,args,'visual-gpu')
    current[GPU_UUID]['index']=1
    with pytest.raises(ValueError,match='GPU0'):launch.healthy_uuids(environment,current)


def test_all_six_smoke_gate_checks_source_and_checkpoint_not_presence(tmp_path,monkeypatch):
    lock=fixtures.setup_source(tmp_path);private=tmp_path/'private'
    with fixture_context(monkeypatch) as scheduler:
        tasks=scheduler.tasks_for_stage('smoke')
        for task in tasks[:-1]:fixtures.fixture_smoke(private,task,lock)
        with pytest.raises(ValueError,match='six'):scheduler.require_all_smokes(private,lock)
        fixtures.fixture_smoke(private,tasks[-1],lock)
        scheduler.require_all_smokes(private,lock)
        path=scheduler.receipt_path(private,tasks[-1]);value=json.loads(path.read_text())
        value['source_commit']='b'*40;fixtures.dump(path,value)
        with pytest.raises(ValueError,match='lineage'):scheduler.require_all_smokes(private,lock)


def test_completed_cmerc_requires_same_seed_teacher_and_earliest_tie(tmp_path,monkeypatch):
    lock=fixtures.setup_source(tmp_path);private=tmp_path/'private'
    task=('seed20261206','train','IEMOCAP','weighted_nll','cmerc')
    with fixture_context(monkeypatch) as scheduler:
        fixtures.fixture_train(private,task,lock)
        assert scheduler.verify_completed(private,task,lock)
        target=scheduler.receipt_path(private,task);saved=json.loads(target.read_text())
        changed={**saved,'selected_epoch':2};fixtures.dump(target,changed)
        with pytest.raises(ValueError,match='earliest-best'):scheduler.verify_completed(private,task,lock)
        fixtures.dump(target,saved)
        teacher=scheduler.receipt_path(private,('seed20261206','train','IEMOCAP','weighted_nll','m3net'))
        value=json.loads(teacher.read_text());value['seed']=20261205;fixtures.dump(teacher,value)
        with pytest.raises(ValueError,match='identity'):scheduler.verify_completed(private,task,lock)


def test_partial_outputs_and_live_workers_remain_protected(tmp_path,monkeypatch):
    task=('seed20261207','train','IEMOCAP','weighted_nll','m3net')
    with launch.scheduler_context() as scheduler:
        scheduler.receipt_path(tmp_path,task).parent.mkdir(parents=True)
        with pytest.raises(FileExistsError,match='recovery'):scheduler.reject_partial_output(tmp_path,task)
        p=tmp_path/'state.json';fixtures.dump(p,{'launches':[{'pid':12345}]})
        monkeypatch.setattr(scheduler.os,'kill',lambda *_:None)
        with pytest.raises(RuntimeError,match='still live'):scheduler.reject_live_scheduler(p)
