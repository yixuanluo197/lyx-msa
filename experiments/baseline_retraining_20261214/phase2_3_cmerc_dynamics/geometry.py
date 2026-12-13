"""First-epoch CMERC gradient geometry, using original signed execution sources.

One fresh process per seed. Only Train is loaded. Additional autograd queries
reuse the original stochastic graph; no extra forward, optimizer trajectory,
validation evaluation, checkpoint, or altered loss is introduced.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

SEEDS = (20261203, 20261205, 20261207)
UUID = 'GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248'
COMPONENTS = ('classification', 'rank', 'modal_contrast', 'context_contrast')
BASE = Path('/data2/yb/paper')
DATA = BASE / 'lyx-msa/CMERC'
NEW = BASE / '.lyx-baseline-phase2_2-runs-20261211/iemocap'
OLD = BASE / '.lyx-baseline-phase2-runs-20261211-r2'


def source_paths(seed):
    if seed not in SEEDS:
        raise ValueError('Only prespecified seeds are permitted')
    group = OLD if seed == 20261203 else NEW / f'seed{seed}'
    source = OLD / 'execution_source' if seed == 20261203 else NEW / 'execution_source'
    return source, group / 'cases/IEMOCAP/weighted_nll'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def historical_norm(gradients):
    import torch
    existing = [g for g in gradients if g is not None]
    return float(torch.stack([g.detach().float().norm().double().square() for g in existing]).sum().sqrt()) if existing else 0.


def vectors(terms, parameters):
    """Full parameter coordinates; unused derivatives have mathematical zero."""
    import torch
    result = {}
    for name, value in terms.items():
        gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
        vector = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1).double()
                            for p, g in zip(parameters, gradients)])
        if not torch.isfinite(vector).all():
            raise ValueError('Nonfinite gradient vector')
        result[name] = vector
    return result


def cosine(left, right):
    n = float(left.norm() * right.norm())
    return float(left.dot(right)) / n if n else None


def geometry(raw, weights, rank_pairs):
    """Describe original weighted gradients; normalization is posthoc only."""
    import torch
    scaled = {n: raw[n] * weights[n] for n in COMPONENTS}
    total = raw['loss']
    norm = float(total.norm())
    combined = sum(scaled.values())
    row = {'total_gradient_l2_float64': norm, 'gradient_coordinate_count': total.numel(),
           'total_vector_decomposition_residual_l2': float((total - combined).norm()),
           'rank_eligible_utterance_view_pairs': rank_pairs,
           'rank_normalization_status': 'defined' if rank_pairs else 'undefined_zero_eligible_pairs',
           'cosine_zero_norm_policy': 'undefined_is_empty_not_zero'}
    row['total_vector_decomposition_relative_residual'] = row['total_vector_decomposition_residual_l2'] / norm if norm else None
    self_term = sum(float(v.dot(v)) for v in scaled.values())
    cross = 0.
    for i, a in enumerate(COMPONENTS):
        av = scaled[a]
        an = float(av.norm())
        row[f'{a}_raw_gradient_l2_float64'] = float(raw[a].norm())
        row[f'{a}_scaled_gradient_l2_float64'] = an
        row[f'{a}_scaled_to_total_norm_ratio'] = an / norm if norm else None
        row[f'{a}_cosine_total'] = cosine(av, total)
        row[f'{a}_signed_total_projection_share'] = float(av.dot(total)) / (norm * norm) if norm else None
        for b in COMPONENTS[i+1:]:
            row[f'cosine_{a}__{b}'] = cosine(av, scaled[b])
            row[f'dot_scaled_{a}__{b}'] = float(av.dot(scaled[b]))
            cross += 2 * row[f'dot_scaled_{a}__{b}']
    row.update(total_squared_norm=norm * norm, squared_norm_self_terms=self_term,
               squared_norm_cross_terms=cross,
               squared_norm_decomposition_absolute_residual=abs(norm * norm - self_term - cross),
               scaled_component_sum_norm=float(combined.norm()),
               rank_raw_gradient_l2_per_eligible_pair=float(raw['rank'].norm()) / rank_pairs if rank_pairs else None,
               rank_scaled_gradient_l2_per_eligible_pair=float(scaled['rank'].norm()) / rank_pairs if rank_pairs else None)
    return row


def rng_equal(a, b):
    import numpy as np
    import torch
    return (a['python'] == b['python'] and a['numpy'][0] == b['numpy'][0]
            and np.array_equal(a['numpy'][1], b['numpy'][1]) and a['numpy'][2:] == b['numpy'][2:]
            and torch.equal(a['torch'], b['torch'])
            and ((a['cuda'] is None and b['cuda'] is None) or torch.equal(a['cuda'], b['cuda'])))


def replay(seed, private):
    source, case = source_paths(seed)
    sys.path.insert(0, str(source))
    import torch
    from baseline_protocol_repair import runner as r
    lock = r.verify_source(source)
    context = nullcontext(r)
    if seed != 20261203:
        from baseline_seed_visual_extension.runner import execution_context
        context = execution_context(seed)
    output = Path(private) / f'seed{seed}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Preserve completed diagnostic receipt')
    effective = json.loads((case/'runs/cmerc/effective.json').read_bytes())
    historic = [json.loads(line) for line in (case/'runs/cmerc/gradient_diagnostics.jsonl').read_text().splitlines()]
    historic = [x for x in historic if x['epoch'] == 1 and x['phase'] == 'train']
    epoch = json.loads((case/'runs/cmerc/epochs.jsonl').read_text().splitlines()[0])
    immutable = [source/'SOURCE_LOCK.json', case/'INPUT_MANIFEST.json', case/'difficulty.json',
                 case/'runs/m3net/selection.json', case/'runs/m3net/checkpoint_best.pt',
                 case/'runs/cmerc/effective.json', case/'runs/cmerc/gradient_diagnostics.jsonl',
                 case/'runs/cmerc/epochs.jsonl', Path(__file__).resolve()]
    before_hashes = {str(p): sha(p) for p in immutable}
    rows = []
    with context:
        config = r.configuration('IEMOCAP', 'cmerc', 'weighted_nll')
        if config != effective['config'] or sha(source/'SOURCE_LOCK.json') != effective['source_lock_sha256']:
            raise ValueError('Historical configuration/source binding mismatch')
        binding = {k: effective[k] for k in ('source_lock_sha256', 'source_commit', 'input_sha256', 'config_sha256', 'test_labels_read')}
        if r.digest(config) != binding['config_sha256'] or r.digest(json.loads((case/'INPUT_MANIFEST.json').read_bytes())) != binding['input_sha256']:
            raise ValueError('Effective input/config signature mismatch')
        location, gpu = r.device(UUID)
        r.seed_everything(seed)
        train, receipt = r.load_dataset(DATA, 'IEMOCAP', 'train')
        if receipt != json.loads((case/'INPUT_MANIFEST.json').read_bytes())['train']:
            raise ValueError('Signed Train input receipt mismatch')
        adapter = r.MatchedAvailabilityAdapter('cmerc', False)
        model = adapter.build_model('IEMOCAP', config).to(location)
        ranked, lineage = r.ranked_train(case, train, config, binding)
        if lineage != effective['difficulty']:
            raise ValueError('Paired teacher lineage mismatch')
        optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        teacher = r.make_teacher(adapter, model, config, location)
        r.seed_everything(seed)
        order, ratio = r.order_for_training(train, config, ranked, 1)
        teacher.load_state_dict(model.state_dict(), strict=True)
        model.train()
        actual_batches = math.ceil(len(order) / config['batch_size'])
        if (actual_batches != epoch['optimizer_updates'] or len(order) != epoch['train_dialogues']
                or ratio != epoch['course_ratio'] or epoch['skipped_unsupervised_batches'] != 0):
            raise ValueError('Historical epoch1 trajectory differs')
        for index, batch in enumerate(r.official_batches(train, order, config, location), 1):
            if index > min(3, actual_batches):
                break
            if batch['split'] != 'train' or not r.assert_batch(batch):
                raise ValueError('Train-only known supervision required')
            optimizer.zero_grad(set_to_none=True)
            out = adapter.forward_batch(model, batch)
            r.check_logits(out, batch, config['classes'])
            terms, supports = r.training_terms(model, batch, out, config['objective'], teacher=teacher, adapter=adapter)
            prior_rng = r.rng_state()
            diagnostic = r.gradient_diagnostics(terms, model, supports)
            parameters = tuple(p for p in model.parameters() if p.requires_grad)
            raw = vectors(terms, parameters)
            if not rng_equal(prior_rng, r.rng_state()) or any(p.grad is not None for p in parameters):
                raise ValueError('Geometry altered RNG or populated .grad')
            rank_pairs = sum(v['eligible'] for v in supports['views'].values())
            row = dict(seed=seed, epoch=1, batch=index, status='TRAIN_ONLY_FIRST_EPOCH_DIAGNOSTIC',
                       source_commit=binding['source_commit'], source_lock_sha256=binding['source_lock_sha256'],
                       difficulty_sha256=lineage['sha256'], real_utterances=supports['real_utterances'],
                       supervised_utterances=supports['supervised_utterances'],
                       unknown_context_utterances=supports['canonical_unknown_real_utterances'],
                       unknown_auxiliary_eligible=sum(v['canonical_unknown_eligible'] for v in supports['views'].values()),
                       dialogue_order_sha256=r.digest([str(x) for x in batch['dialogue_ids']]),
                       rng_unchanged_by_gradient_queries=True, parameter_grad_untouched_before_backward=True,
                       **geometry(raw, supports['weights'], rank_pairs))
            for name, value in terms.items():
                h = next(x for x in historic if x['batch'] == index and x['component'] == name)
                d = next(x for x in diagnostic if x['component'] == name)
                for key in ('eligible_samples', 'positive_support', 'negative_support', 'real_utterances', 'supervised_utterances', 'view_support'):
                    if h[key] != d[key]:
                        raise ValueError(f'Historical support mismatch: {name}/{key}')
                row[f'{name}_raw_loss'] = float(value.detach())
                row[f'{name}_weight'] = supports['weights'][name]
                row[f'{name}_historical_raw_loss'] = h['raw_loss']
                row[f'{name}_historical_loss_absolute_delta'] = abs(d['raw_loss'] - h['raw_loss'])
                row[f'{name}_historical_gradient_l2'] = h['raw_gradient_l2']
                row[f'{name}_replay_gradient_l2_historical_reduction'] = d['raw_gradient_l2']
                row[f'{name}_historical_gradient_absolute_delta'] = abs(d['raw_gradient_l2'] - h['raw_gradient_l2'])
            row['rank_raw_loss_per_eligible_pair'] = float(terms['rank'].detach()) / rank_pairs if rank_pairs else None
            row['loss_linear_decomposition_absolute_residual'] = abs(float(terms['loss'].detach()) - sum(float(terms[n].detach()) * supports['weights'][n] for n in COMPONENTS))
            terms['loss'].backward()
            row['actual_backward_gradient_l2'] = r.finite_gradients(model)
            row['diagnostic_vs_backward_norm_absolute_delta'] = abs(row['actual_backward_gradient_l2'] - next(d['raw_gradient_l2'] for d in diagnostic if d['component'] == 'loss'))
            optimizer.step()
            rows.append(row)
            del raw
        modules = r.capture_runtime_modules(source, forbidden_project_roots=(BASE/'lyx-msa',), lock=lock)
    if before_hashes != {str(p): sha(p) for p in immutable}:
        raise ValueError('Historical/source file modified')
    r.verify_source(source)
    result = {'seed': seed, 'requested_max_batches': 3, 'actual_epoch1_batches': actual_batches,
              'replayed_batches': len(rows), 'unavailable_requested_batch_indices': list(range(actual_batches+1, 4)),
              'limitation': 'Only first epoch replayed; nonexistent epoch1 batches are not replaced by epoch2',
              'historical_epoch1_optimizer_updates': epoch['optimizer_updates'], 'gpu': gpu,
              'train_only': True, 'validation_loaded': False, 'test_loaded': False,
              'no_checkpoint_written': True, 'immutable_sha256': before_hashes,
              'runtime_imports': modules, 'rows': rows}
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'seed': seed, 'batches': len(rows), 'private_receipt': str(output)}))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(private, output):
    receipts = [json.loads((Path(private)/f'seed{s}.json').read_bytes()) for s in SEEDS]
    rows, summaries = [], []
    for result in receipts:
        rows.extend(result['rows'])
        numeric = [k for k, v in result['rows'][0].items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ('seed', 'epoch', 'batch')]
        summary = {k: result[k] for k in ('seed', 'requested_max_batches', 'actual_epoch1_batches', 'replayed_batches', 'historical_epoch1_optimizer_updates')}
        summary.update(unavailable_requested_batch_indices=';'.join(map(str, result['unavailable_requested_batch_indices'])),
                       within_seed_batch_sd='not_estimable_n_equals_1' if len(result['rows']) == 1 else 'not_reported',
                       normalization='posthoc_rank_sum_divided_by_actual_eligible_utterance_view_pairs',
                       train_only=True, validation_loaded=False, test_loaded=False,
                       geometry_script_sha256=sha(__file__))
        for key in numeric:
            summary[key+'_mean'] = sum(row[key] for row in result['rows']) / len(result['rows'])
        summary['max_historical_loss_absolute_delta'] = max(v for row in result['rows'] for k,v in row.items() if k.endswith('_historical_loss_absolute_delta'))
        summary['max_historical_gradient_absolute_delta'] = max(v for row in result['rows'] for k,v in row.items() if k.endswith('_historical_gradient_absolute_delta'))
        summaries.append(summary)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'GRADIENT_GEOMETRY_PER_BATCH.csv', rows)
    write_csv(output/'GRADIENT_GEOMETRY_SUMMARY.csv', summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seed', type=int, choices=SEEDS)
    mode.add_argument('--aggregate', action='store_true')
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.private, args.output)
    else:
        replay(args.seed, args.private)


if __name__ == '__main__':
    main()
