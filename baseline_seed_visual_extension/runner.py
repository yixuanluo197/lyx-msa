"""Run the unchanged Phase 2 loop with an authorized IEMOCAP Seed only."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

from .protocol import DATASET, SEEDS, STATUS, checked_seed, configuration, group_name, jobs


@contextmanager
def execution_context(seed):
    from baseline_protocol_repair import runner as phase2
    chosen = checked_seed(seed)
    saved = {n: getattr(phase2, n) for n in ('SEED', 'STATUS', 'configuration', 'jobs')}
    phase2.SEED, phase2.STATUS = chosen, STATUS
    phase2.configuration = lambda d, m, o: configuration(d, m, o, chosen)
    phase2.jobs = lambda: jobs(chosen)
    try:
        yield phase2
    finally:
        for name, value in saved.items():
            setattr(phase2, name, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--dataset', choices=(DATASET,), default=DATASET)
    parser.add_argument('--phase', choices=('smoke', 'train', 'difficulty'), required=True)
    parser.add_argument('--private', type=Path, required=True)
    args, remaining = parser.parse_known_args(argv)
    if args.private.name != group_name(args.seed):
        raise ValueError('Each new Seed requires its own matching private seed<id> directory')
    saved_argv = sys.argv
    sys.argv = [sys.argv[0], *remaining, '--dataset', args.dataset,
                '--phase', args.phase, '--private', str(args.private)]
    try:
        with execution_context(args.seed) as phase2:
            phase2.main()
    finally:
        sys.argv = saved_argv


if __name__ == '__main__':
    main()
