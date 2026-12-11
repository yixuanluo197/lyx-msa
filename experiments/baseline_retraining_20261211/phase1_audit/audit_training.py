"""Audit twenty frozen Train/Validation protocols without model or Test data access.

Only source metadata, actual effective configurations, selection receipts,
Train/Validation epoch logs, Train-only Difficulty and historical smoke receipts
are deserialized. Checkpoints are streamed for SHA-256 only, never torch.load'ed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

SEEDS = tuple(range(20261203, 20261208))
SOURCE_FILES = (
    'hybrid_feature_reproduction/train.py', 'hybrid_feature_reproduction/data.py',
    'hybrid_feature_reproduction/adapters.py', 'official_iemocap_reproduction/train.py',
    'official_iemocap_reproduction/adapters.py', 'audio_visual_reconstruction/downstream.py',
    'audio_visual_reconstruction/downstream_data.py', 'downstream_v2/run.py',
    'downstream_v2/cmerc_adapter.py', 'downstream_v2/objectives.py',
    'downstream_v2/m3net_adapter.py', 'downstream_v2/protocol.json',
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    if path.name.lower().startswith(('test', 'final_test')) or path.suffix in ('.npz', '.pkl', '.pt'):
        raise ValueError('This auditor never deserializes Test data or binary model/data files')
    return json.loads(path.read_text())


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.source_root.resolve(), args.output.resolve()
    registry_path = root / 'cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json'
    registry = read(registry_path)  # Descriptor metadata only: no target values.
    rows, runs, accessed = [], [], {str(registry_path): sha(registry_path)}
    source_evidence = {name: {'path': str(root / name), 'sha256': sha(root / name)} for name in SOURCE_FILES}
    for group_name in ('iemocap_d', 'meld_minmax_b'):
        group = registry['datasets'][group_name]
        dataset = group['dataset']
        for seed in SEEDS:
            paired_teacher = group['seeds'][str(seed)]['m3net']
            for model in ('m3net', 'cmerc'):
                descriptor = group['seeds'][str(seed)][model]
                config_path, selection_path = map(Path, (descriptor['effective_config'], descriptor['selection']))
                run_dir = config_path.parent
                epoch_path = run_dir / 'epochs.jsonl'
                config, selected = read(config_path), read(selection_path)
                assert sha(config_path) == descriptor['effective_config_sha256'] == selected['effective_config_sha256']
                assert sha(selection_path) == descriptor['selection_sha256']
                assert sha(epoch_path) == descriptor['epochs_sha256'] == selected['epochs_sha256']
                checkpoint = Path(descriptor['checkpoint'])
                assert sha(checkpoint) == descriptor['checkpoint_sha256'] == selected['checkpoint_sha256']
                assert sha(run_dir / 'checkpoint_last.pt') == selected['last_checkpoint_sha256']
                assert config['seed'] == selected['seed'] == seed
                assert config['dataset'] == selected['dataset'] == dataset
                assert config['model'] == selected['model'] == model
                assert config['arm'] == selected['arm'] == 'D'
                assert selected['criterion'] == 'validation_weighted_f1'
                assert selected['epochs_completed'] == config['epochs'] == (80 if dataset == 'IEMOCAP' else 40)
                assert config['test_labels_read'] is False and selected['test_labels_read'] is False
                assert config['started_from_baseline_weights'] is False
                assert config['arm_variant'] == {'audio': 'rebuilt', 'visual': 'rebuilt'}
                assert config['feature_manifest_sha256'] == selected['feature_manifest_sha256']
                code = {name: sha(root / name) for name in config['code_sha256']}
                assert code == config['code_sha256']
                logs = [json.loads(line) for line in epoch_path.read_text().splitlines()]
                assert finite(logs) and [r['epoch'] for r in logs] == list(range(1, config['epochs'] + 1))
                best = max(row['validation']['weighted_f1'] for row in logs)
                first_best = next(row['epoch'] for row in logs if row['validation']['weighted_f1'] == best)
                assert selected['selected_epoch'] == first_best
                assert selected['selected_validation_weighted_f1'] == best
                assert all(row['validation']['known'] == (646 if dataset == 'IEMOCAP' else 1109) for row in logs)
                smoke_path = Path(group['root']) / 'D' / 'smoke' / f'{model}_{dataset}' / 'smoke_receipt.json'
                smoke = read(smoke_path)
                assert sha(smoke_path) == config['smoke_receipt_sha256']
                assert smoke['roles'] == ['train', 'validation'] and smoke['test_labels_read'] is False
                assert all(smoke[k] is True for k in ('finite_backward', 'restored_adam', 'restored_rng', 'replayed_validation_confusion'))
                assert smoke['code_sha256'] == config['code_sha256']
                difficulty_proof = None
                if model == 'cmerc':
                    difficulty_path = Path(group['root']) / 'D' / 'difficulty' / f'{dataset}_{seed}.json'
                    difficulty = read(difficulty_path)
                    assert difficulty['role'] == 'train' and difficulty['test_labels_read'] is False
                    assert difficulty['seed'] == seed and difficulty['dataset'] == dataset and difficulty['arm'] == 'D'
                    assert difficulty['m3net_checkpoint_sha256'] == paired_teacher['checkpoint_sha256']
                    assert difficulty['m3net_selection_sha256'] == paired_teacher['selection_sha256']
                    assert sha(difficulty_path) == config['difficulty']['sha256'] == selected['difficulty']['sha256']
                    assert difficulty['m3net_checkpoint_sha256'] == config['difficulty']['teacher_sha256']
                    assert len(difficulty['dialogues']) == (108 if dataset == 'IEMOCAP' else 1038)
                    assert all(math.isfinite(v['difficulty']) for v in difficulty['dialogues'])
                    difficulty_proof = {'path': str(difficulty_path), 'sha256': sha(difficulty_path),
                                        'teacher_sha256': difficulty['m3net_checkpoint_sha256'],
                                        'dialogues': len(difficulty['dialogues']), 'role': 'train'}
                    accessed[str(difficulty_path)] = sha(difficulty_path)
                else:
                    assert config['difficulty'] is None and selected['difficulty'] is None
                for path in (config_path, selection_path, epoch_path, smoke_path):
                    accessed[str(path)] = sha(path)
                entry = {k: config[k] for k in ('optimizer', 'lr', 'weight_decay', 'batch_size', 'max_utterances',
                    'precision', 'base_model', 'norm', 'modalities', 'num_threads', 'epochs', 'dropout', 'num_L', 'num_K',
                    'audio', 'visual', 'course_ratio', 'rank_weight', 'mscl_weight', 'cscl_weight', 'epoch_reseed',
                    'batch_order', 'validation_batch_order', 'label_policy', 'validation_selection_label_policy', 'host', 'torch')}
                entry.update(dataset=dataset, model=model, seed=seed, logical_group=group_name, runtime_arm='D',
                    selected_epoch=first_best, validation_selected_wf1=100*best,
                    validation_final_wf1=100*logs[-1]['validation']['weighted_f1'],
                    optimizer_updates=sum(row['train_batches'] for row in logs),
                    final_train_supervised=logs[-1]['train_supervised'], final_train_utterances=logs[-1]['train_utterances'],
                    validation_known=logs[-1]['validation']['known'], scheduler_present=False,
                    cc_enabled=model == 'cmerc', mscl_enabled=model == 'cmerc', cscl_enabled=model == 'cmerc',
                    hscl_enabled=model == 'cmerc', curriculum_enabled=model == 'cmerc',
                    independent_initialization=True, selection='Validation Weighted-F1; earliest epoch on exact tie',
                    config_path=str(config_path), config_sha256=sha(config_path),
                    selection_path=str(selection_path), selection_sha256=sha(selection_path),
                    epochs_path=str(epoch_path), epochs_sha256=sha(epoch_path),
                    checkpoint_path=str(checkpoint), checkpoint_sha256=descriptor['checkpoint_sha256'],
                    checked_runtime_source_files=len(code), runtime_source_hash_match=True)
                rows.append(entry)
                own = {'dataset': dataset, 'model': model, 'seed': seed, 'configuration': entry,
                    'all_epoch_logs_finite': True, 'epoch_count': len(logs),
                    'selected_train_terms': logs[first_best - 1]['train'],
                    'final_train_terms': logs[-1]['train'], 'first_best_verified': True,
                    'curriculum_start': [{k: row[k] for k in ('epoch', 'course_ratio', 'train_dialogues', 'train_batches')}
                                         for row in logs[:7]],
                    'current_runtime_source_sha256': code, 'paired_train_difficulty': difficulty_proof,
                    'historical_smoke': {'path': str(smoke_path), 'sha256': sha(smoke_path),
                        'seed': smoke['seed'], 'finite_backward': smoke['finite_backward'],
                        'restored_adam': smoke['restored_adam'], 'restored_rng': smoke['restored_rng'],
                        'per_loss_gradient_norms_logged': False},
                    'loss_reconstruction_max_abs_error': None}
                if model == 'cmerc':
                    errors, ratios = [], []
                    for row in logs:
                        t = row['train']
                        expected_loss = (t['classification'] + config['rank_weight'] * t['rank']
                            + config['mscl_weight'] * t['modal_contrast'] + config['cscl_weight'] * t['context_contrast'])
                        errors.append(abs(expected_loss - t['loss']))
                        ratios.append((t['loss'] - t['classification']) / t['classification'])
                    own['loss_reconstruction_max_abs_error'] = max(errors)
                    assert max(errors) < 1e-6
                    own['auxiliary_to_classification_ratio_range'] = [min(ratios), max(ratios)]
                    own['weighted_terms_ranges'] = {
                        key: [weight * min(row['train'][key] for row in logs),
                              weight * max(row['train'][key] for row in logs)]
                        for key, weight in (('rank', config['rank_weight']), ('modal_contrast', config['mscl_weight']),
                                            ('context_contrast', config['cscl_weight']))}
                runs.append(own)
    assert len(rows) == 20
    aggregate = {}
    for dataset in ('IEMOCAP', 'MELD'):
        aggregate[dataset] = {}
        for model in ('m3net', 'cmerc'):
            subset = [r for r in rows if r['dataset'] == dataset and r['model'] == model]
            values = [r['validation_selected_wf1'] for r in subset]
            aggregate[dataset][model] = {'selected_validation_wf1_mean': mean(values),
                'selected_validation_wf1_sample_sd': stdev(values),
                'selected_epochs': [r['selected_epoch'] for r in subset],
                'optimizer_updates': [r['optimizer_updates'] for r in subset]}
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'ACTUAL_RUN_CONFIGS.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    evidence = {'audit_scope': 'Train/Validation metadata and logged objectives only',
        'test_labels_read': False, 'test_forward_runs': 0, 'training_runs_started': 0,
        'learning_rate_search_runs': 0, 'checkpoint_tensors_deserialized': 0,
        'official_feature_inputs_loaded': False, 'data_or_weight_copies': 0,
        'source_root': str(root), 'registry_metadata_sha256': sha(registry_path),
        'actual_runs_checked': 20, 'epoch_records_checked': sum(r['epoch_count'] for r in runs),
        'runtime_source_hash_checks': sum(r['configuration']['checked_runtime_source_files'] for r in runs),
        'all_runtime_source_hashes_match': True, 'source_evidence': source_evidence,
        'historical_runtime_environment': {
            'torch_versions': sorted({v['configuration']['torch'] for v in runs}),
            'hosts': sorted({v['configuration']['host'] for v in runs}),
            'pyg_extension_versions_in_effective_config': 'not_recorded; do not infer from official requirements',
            'current_source_audit_synthetic_probe_torch': '2.2.2+cu121; logic only, not historical numerical replay',
            'new_dependencies_installed': False},
        'metadata_and_logs_sha256': accessed, 'summary': aggregate, 'runs': runs,
        'limitations': ['Historical smoke validates global finite nonzero backward, not per-term gradients at each epoch.',
            'No new Train/Validation model forward or optimizer step was run by this auditor.',
            'No historical Test probabilities or labels were opened; Test scores remain historical references.',
            'No checkpoint tensors were deserialized, so fixed LR is established from executed source + effective settings, not saved Adam param_groups replay.']}
    (output / 'TRAINING_EVIDENCE.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print('TRAINING_AUDIT_PASS', len(rows), 'runs,', evidence['epoch_records_checked'], 'epoch records,',
          evidence['runtime_source_hash_checks'], 'source hash checks')


if __name__ == '__main__':
    main()
