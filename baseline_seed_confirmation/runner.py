"""Execute the unchanged Phase 2 loop with a predeclared dataset/Seed binding."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

from .protocol import STATUS, REPLICATES, configuration, jobs, seed_for


@contextmanager
def execution_context(replicate, dataset):
    # The shared historical source file remains byte-identical. Each worker is
    # a separate process; temporary bindings are also restored for CPU tests.
    from baseline_protocol_repair import runner as phase2
    chosen = seed_for(dataset, replicate)
    saved = {n: getattr(phase2, n) for n in ('SEED', 'STATUS', 'configuration', 'jobs')}
    phase2.SEED, phase2.STATUS = chosen, STATUS
    phase2.configuration = lambda d, m, o: configuration(d, m, o, replicate)
    phase2.jobs = lambda: jobs(replicate)
    try:
        yield phase2
    finally:
        for name, value in saved.items():
            setattr(phase2, name, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicate', choices=tuple(REPLICATES), required=True)
    parser.add_argument('--dataset', choices=('IEMOCAP', 'MELD'), required=True)
    parser.add_argument('--phase', choices=('smoke', 'train', 'difficulty'), required=True)
    parser.add_argument('--private', type=Path, required=True)
    args, remaining = parser.parse_known_args(argv)
    if args.private.name != args.replicate:
        raise ValueError('Separate each Seed replica under its matching private directory')
    saved_argv = sys.argv
    sys.argv = [sys.argv[0], *remaining, '--dataset', args.dataset, '--phase', args.phase,
                '--private', str(args.private)]
    try:
        with execution_context(args.replicate, args.dataset) as phase2:
            phase2.main()
    finally:
        sys.argv = saved_argv


if __name__ == '__main__':
    main()
