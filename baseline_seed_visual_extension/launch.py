"""Schedule six new IEMOCAP models, reserving local GPU0 for this lane."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

from baseline_seed_confirmation import launch as previous
from .protocol import DATASET, GROUPS, GPU_UUID, SEEDS, all_jobs, configuration, group_name, group_seed, jobs

ROOT = Path(__file__).resolve().parents[1]
sha256, read = previous.sha256, previous.read


def healthy_uuids(environment, current):
    recorded = environment['hardware']['gpu_inventory_at_probe']
    previous.require(any(r['uuid'] == GPU_UUID and r.get('health_whitelisted') is True for r in recorded)
                     and GPU_UUID in current and current[GPU_UUID]['index'] == 0
                     and current[GPU_UUID]['name'] == 'NVIDIA TITAN Xp',
                     'Historical local GPU0 UUID is unavailable or changed; do not use visual-lane GPUs')
    return [GPU_UUID]


def _require_all_smokes(private, lock):
    tasks = previous.tasks_for_stage('smoke')
    previous.require(len(tasks) == 6 and all(previous.verify_completed(private, task, lock) for task in tasks),
                     'All six source-bound real smokes must pass before any new IEMOCAP training')


def worker_command(task, args, uuid):
    group, phase, dataset, objective, model = task
    seed = group_seed(group)
    configuration(dataset, model, objective, seed)
    previous.require(uuid == GPU_UUID, 'IEMOCAP execution must remain on its reserved local GPU0')
    return [sys.executable, '-u', '-B', '-m', 'baseline_seed_visual_extension.runner',
            '--seed', str(seed), '--phase', phase, '--source-root', str(args.source_root),
            '--private', str(args.private/group), '--dataset', dataset,
            '--objective', objective, '--model', model, '--gpu-uuid', uuid]


@contextmanager
def scheduler_context():
    names = ('REPLICATES', 'all_jobs', 'configuration', 'jobs', 'require_all_smokes',
             'worker_command', 'healthy_uuids', 'ROOT')
    saved = {n: getattr(previous, n) for n in names}
    previous.REPLICATES = {name: {DATASET: seed} for name, seed in GROUPS.items()}
    previous.all_jobs = lambda: [(group_name(s), d, o, m) for s, d, o, m in all_jobs()]
    previous.configuration = lambda d, m, o, name: configuration(d, m, o, group_seed(name))
    previous.jobs = lambda name: jobs(group_seed(name))
    previous.require_all_smokes = _require_all_smokes
    previous.worker_command = worker_command
    previous.healthy_uuids = healthy_uuids
    previous.ROOT = ROOT
    try:
        yield previous
    finally:
        for name, value in saved.items():
            setattr(previous, name, value)


def tasks_for_stage(stage):
    with scheduler_context() as scheduler:
        return scheduler.tasks_for_stage(stage)


def dependencies(task):
    return previous.dependencies(task)


def receipt_path(private, task):
    with scheduler_context() as scheduler:
        return scheduler.receipt_path(private, task)


def expected_binding(private, task, lock):
    with scheduler_context() as scheduler:
        return scheduler.expected_binding(private, task, lock)


def verify_completed(private, task, lock):
    with scheduler_context() as scheduler:
        return scheduler.verify_completed(private, task, lock)


def require_all_smokes(private, lock):
    with scheduler_context():
        return _require_all_smokes(private, lock)


def run(args):
    with scheduler_context() as scheduler:
        return scheduler.run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'pilot'), required=True)
    for name in ('snapshot', 'source-root', 'private'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers-per-gpu', type=int, choices=(1, 2), default=2)
    parser.add_argument('--concurrency-reference', type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
