import pytest
from baseline_protocol_repair import protocol as old_protocol
from baseline_protocol_repair import runner as old_runner
from .protocol import REPLICATES, STATUS, configuration, all_jobs, jobs, seed_for
from .runner import execution_context


def test_exactly_sixteen_predeclared_jobs_and_only_seed_status_differ():
    assert len(all_jobs()) == 16
    for rep, ds, obj, model in all_jobs():
        previous = old_protocol.configuration(ds, model, obj)
        current = configuration(ds, model, obj, rep)
        assert current['seed'] == REPLICATES[rep][ds]
        assert current['status'] == STATUS
        assert {k:v for k,v in current.items() if k not in ('seed','status')} == {
            k:v for k,v in previous.items() if k not in ('seed','status')}
        assert current['lr'] == 1e-4
        assert current['epochs'] == (80 if ds == 'IEMOCAP' else 40)
    assert len(jobs('official')) == len(jobs('additional')) == 8


def test_official_seed_binding_is_dataset_specific():
    assert seed_for('IEMOCAP','official') == 1475
    assert seed_for('MELD','official') == 67137
    assert seed_for('IEMOCAP','additional') == seed_for('MELD','additional') == 20261204
    for ds,rep in [('Test','official'),('MELD','arbitrary')]:
        with pytest.raises(ValueError):seed_for(ds,rep)


@pytest.mark.parametrize('rep,ds',[('official','IEMOCAP'),('official','MELD'),('additional','IEMOCAP')])
def test_worker_seed_drives_epoch_init_teacher_and_smoke_config_without_state_leak(rep,ds):
    before = {n:getattr(old_runner,n) for n in ('SEED','STATUS','configuration','jobs')}
    with execution_context(rep,ds) as worker:
        assert worker.SEED == REPLICATES[rep][ds]
        assert worker.STATUS == STATUS
        for d,o,m in worker.jobs():
            assert worker.configuration(d,m,o)['seed'] == REPLICATES[rep][d]
        assert worker.SEED == REPLICATES[rep][ds]
    assert all(getattr(old_runner,k) is v for k,v in before.items())


def test_exception_restores_historical_execution_globals():
    seed=old_runner.SEED;config=old_runner.configuration
    with pytest.raises(RuntimeError):
        with execution_context('official','MELD'):
            raise RuntimeError('synthetic failure')
    assert old_runner.SEED == seed and old_runner.configuration is config
