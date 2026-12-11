"""Predeclared IEMOCAP Seeds; all training hyperparameters remain unchanged."""
from baseline_protocol_repair import protocol as phase2

PARENT = '1382081727310ca3bdc1f9d9e6423a09c8c14846'
STATUS = 'IEMOCAP_SEED_EXTENSION_VALIDATION_ONLY_NOT_TEST_EVALUATION'
DATASET = 'IEMOCAP'
OBJECTIVE = 'weighted_nll'
SEEDS = (20261205, 20261206, 20261207)
EXISTING_SEEDS = (1475, 20261203, 20261204)
ALL_SEEDS = (*EXISTING_SEEDS, *SEEDS)
GPU_UUID = 'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248'
GROUPS = {f'seed{seed}': seed for seed in SEEDS}


def checked_seed(seed):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Only the three new predeclared IEMOCAP Seeds may execute')
    return seed


def group_name(seed):
    return f'seed{checked_seed(seed)}'


def group_seed(name):
    if name not in GROUPS:
        raise ValueError('Unknown Seed output group')
    return GROUPS[name]


def configuration(dataset, model, objective, seed):
    if dataset != DATASET or objective != OBJECTIVE:
        raise ValueError('This extension permits IEMOCAP Weighted NLL only')
    return {**phase2.configuration(dataset, model, objective),
            'seed': checked_seed(seed), 'status': STATUS}


def jobs(seed):
    checked_seed(seed)
    return [(DATASET, OBJECTIVE, model) for model in phase2.MODELS]


def all_jobs():
    return [(seed, dataset, objective, model) for seed in SEEDS
            for dataset, objective, model in jobs(seed)]
