"""Probe a frozen first-seed checkpoint with extra Validation right padding."""
import argparse
import json
from pathlib import Path

import torch

from downstream_v2.run import collate_dialogues
from scripts.evaluate_checkpoint import classification_metrics, dataset_config

from . import train


def append_zeros(value, dimension, count, fill=0):
    shape = list(value.shape)
    shape[dimension] = count
    return torch.cat((value, value.new_full(shape, fill)), dim=dimension)


def extra_right_padding(batch, extra):
    result = dict(batch)
    for name in ('text', 'audio', 'visual', 'qmask'):
        result[name] = append_zeros(batch[name], 0, extra)
    result['text_layers'] = tuple(result['text'].unbind(dim=2))
    for name in ('umask', 'label_mask', 'labels'):
        result[name] = append_zeros(batch[name], 1, extra, -1 if name == 'labels' else 0)
    result['modality_valid'] = {name: append_zeros(value, 1, extra) for name, value in batch['modality_valid'].items()}
    return result


def pool_statistics(batch):
    observed = batch['umask']
    records = []
    for layer in batch['text_layers']:
        values = layer.transpose(0, 1)
        real_rows = values[observed]
        all_rows = values.flatten(0, 1)
        # These compare raw batch statistics, without altering any checkpoint's running state.
        records.append({'mean_abs_channel_mean_shift': float((all_rows.mean(0) - real_rows.mean(0)).abs().mean()),
                        'mean_abs_channel_variance_shift': float((all_rows.var(0, unbiased=False) -
                                                                 real_rows.var(0, unbiased=False)).abs().mean())})
    return records


@torch.inference_mode()
def replay(root, arm, model_name, seed, original, padded):
    config = train.configuration(arm, model_name, seed)
    adapter = train.adapter_for(arm, model_name)
    net = adapter.build_model('IEMOCAP', config).eval()
    checkpoint, receipt = train.selection(root, arm, model_name, seed, root / 'aligned')
    state = torch.load(checkpoint, map_location='cpu')
    net.load_state_dict(state['model'], strict=True)
    examples = []
    for batch in (original, padded):
        logits = adapter.forward_batch(net, batch)['logits'][batch['umask']]
        if not torch.isfinite(logits).all():
            raise ValueError(f'Padding probe produced nonfinite logits {arm}/{model_name}')
        examples.append(logits)
    first, second = examples
    known = original['label_mask'][original['umask']]
    labels = original['labels'][original['umask']][known].numpy()
    pred = [logits.argmax(1) for logits in examples]
    both = [classification_metrics(labels, value[known].numpy(), dataset_config('IEMOCAP').class_names)
            for value in pred]
    delta = (first - second).abs()
    return {'arm': arm, 'model': model_name, 'seed': seed, 'selected_epoch': receipt['selected_epoch'],
            'checkpoint_sha256': receipt['checkpoint_sha256'], 'absolute_logit_difference_max': float(delta.max()),
            'absolute_logit_difference_average': float(delta.mean()),
            'utterances_with_prediction_change': int((pred[0] != pred[1]).sum()),
            'known_utterances_with_prediction_change': int((pred[0][known] != pred[1][known]).sum()),
            'before_weighted_f1': both[0]['weighted_f1'], 'after_weighted_f1': both[1]['weighted_f1']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = train.load('validation', 'official_cache', args.root / 'aligned', selection=True)
    original = collate_dialogues(rows)
    added_steps = 16
    padded = extra_right_padding(original, added_steps)
    if (len(rows) != 12 or int(original['umask'].sum()) != 647 or int(original['label_mask'].sum()) != 646 or
            int(padded['umask'].sum()) != 647 or int(padded['label_mask'].sum()) != 646):
        raise ValueError('Padding modified Canonical identity or scoring cohort')
    results = [replay(args.root, arm, model, train.SEEDS[0], original, padded)
               for model in ('m3net', 'cmerc') for arm in ('official_cache', 'mask_cache')]
    record = {'role': 'validation', 'seed': train.SEEDS[0], 'added_right_steps': added_steps,
              'normal_shape': list(original['umask'].shape), 'padded_shape': list(padded['umask'].shape),
              'training_steps': 0, 'test_files_accessed': False, 'role_size': 647, 'scored_size': 646,
              'unaltered_batch_statistics_shift_pad_vs_real': pool_statistics(original), 'results': results}
    with args.output.open('x') as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
