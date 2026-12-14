"""Single-factor transforms for the signed IEMOCAP pilot."""
from contextlib import contextmanager

import numpy as np
from scipy.stats import rankdata
import torch

REFERENCE_PAIRS = 3733
SEEDS = (20261203, 20261205, 20261207)
EPOCHS = 10


@contextmanager
def gru_backend(model, profile='gru_native'):
    """Scope cuDNN disabling to the text GRU call, including auxiliary views."""
    if profile != 'gru_native':
        yield
        return

    gru = model.gru_l
    forward = gru.forward
    had_override = 'forward' in gru.__dict__

    def native_forward(*args, **kwargs):
        with torch.backends.cudnn.flags(
            enabled=False,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            return forward(*args, **kwargs)

    gru.forward = native_forward
    try:
        yield
    finally:
        if had_override:
            gru.forward = forward
        else:
            del gru.forward


def ranking_terms(terms, supports, profile, reference_pairs=REFERENCE_PAIRS):
    """Return effective terms using the original coefficient and current support."""
    if profile not in ('rank_mean', 'rank_matched'):
        return terms
    pairs = sum(view['eligible'] for view in supports['views'].values())
    if pairs < 0 or reference_pairs <= 0:
        raise ValueError('Invalid supervision count or reference scale')
    numerator = 1 if profile == 'rank_mean' else reference_pairs
    rank = terms['rank'] * (numerator / pairs if pairs else 0.0)
    weights = supports['weights']
    total = (terms['classification'] + weights['rank'] * rank
             + weights['modal_contrast'] * terms['modal_contrast']
             + weights['context_contrast'] * terms['context_contrast'])
    return {**terms, 'rank': rank, 'loss': total}


def shared_order(records):
    """Average completion-time Train Difficulty ranks with canonical ties."""
    if len(records) != len(SEEDS) or not records[0]:
        raise ValueError('Exactly three nonempty signed Difficulty tables required')
    ids = [row['id'] for row in records[0]]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated Dialogue key')
    scores = []
    for table in records:
        if [row['id'] for row in table] != ids:
            raise ValueError('Difficulty tables must match canonical order')
        values = np.asarray([row['difficulty'] for row in table], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite Difficulty')
        scores.append(rankdata(values, method='average'))
    return np.argsort(np.mean(scores, axis=0), kind='stable').tolist()
