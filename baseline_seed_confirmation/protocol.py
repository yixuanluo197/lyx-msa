"""Predeclared Seed extension; no training hyperparameter changes."""
from baseline_protocol_repair import protocol as phase2

PARENT = 'cddf719dec5069ad56042cbf126937c13a6939de'
STATUS = 'VALIDATION_SEED_CONFIRMATION_NOT_TEST_EVALUATION'
REPLICATES = {'official': {'IEMOCAP': 1475, 'MELD': 67137},
              'additional': {'IEMOCAP': 20261204, 'MELD': 20261204}}
ALL_SEEDS = {'IEMOCAP': (20261203, 1475, 20261204),
             'MELD': (20261203, 67137, 20261204)}


def seed_for(dataset, replicate):
    if replicate not in REPLICATES or dataset not in phase2.DATASETS:
        raise ValueError('Only the predeclared two new Seed replicas are allowed')
    return REPLICATES[replicate][dataset]


def configuration(dataset, model, objective, replicate):
    return {**phase2.configuration(dataset, model, objective),
            'seed': seed_for(dataset, replicate), 'status': STATUS}


def jobs(replicate):
    seed_for('IEMOCAP', replicate)
    return phase2.jobs()


def all_jobs():
    return [(r, d, o, m) for r in REPLICATES for d, o, m in jobs(r)]
