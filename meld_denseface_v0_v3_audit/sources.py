"""Authorized Train/Validation visual matrices and labels, with explicit field access.

The base V3 asset loader supplies frozen V0 DenseFace features, masks, media
identities and lazy crop references. Official vectors come only from the signed
aligned Train/Validation NPZ files, never from the original mixed-split pickle.
Labels are returned for this audit's explicitly authorized linear diagnostics.
No audio/text array is decoded and no model or video decoder is initialized.
"""

import csv
from hashlib import sha256
import json
from numbers import Integral
from pathlib import Path
import subprocess

import numpy as np

from meld_visual_reconstruction_v3.assets import ROSTER, SPLITS, file_sha, load_assets, row_key

BASE = '3a94eb112ae40c26fb183f85b199325e9dc98f52'
HYBRID = 'hybrid_feature_reproduction/HYBRID_FEATURE_MANIFEST.json'
ALIGNED = 'features_reconstructed_v2/hybrid_text_20261204/aligned'
CLASSES = ('neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger')
IDENTITY_FIELDS = ('dialogue_id', 'utterance_id', 'source_utterance_index')
OFFICIAL_FIELDS = (*IDENTITY_FIELDS, 'visual', 'visual_valid')
LABEL_FILENAMES = {'train': 'train_sent_emo.csv', 'validation': 'dev_sent_emo.csv'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _row_digest(rows):
    return sha256(json.dumps([row_key(row) for row in rows], separators=(',', ':')).encode()).hexdigest()


def load_official(path, rows, expected_sha256, split):
    """Read only visual/mask/identity members, then reorder by exact Canonical keys."""
    _require(split in SPLITS and all(r['split'] == split for r in rows), 'Only Train/Validation visual rows are allowed')
    _require(file_sha(path) == expected_sha256, 'Official aligned visual archive SHA-256 mismatch')
    expected = [row_key(row) for row in rows]
    _require(len(expected) == len(set(expected)), 'Duplicate Canonical visual key')
    with np.load(path, allow_pickle=False) as package:
        columns = [package[name] for name in IDENTITY_FIELDS]
        _require(all(a.shape == (len(rows),) and a.dtype.kind in 'iu' for a in columns),
                 'Malformed official aligned identity columns')
        keys = [tuple(map(int, key)) for key in zip(*columns, strict=True)]
        positions = {key: index for index, key in enumerate(keys)}
        _require(len(positions) == len(keys) and set(positions) == set(expected),
                 'Official visual row keys differ from the complete Canonical split')
        order = np.asarray([positions[key] for key in expected], dtype=np.int64)
        raw_features, raw_valid = package['visual'], package['visual_valid']
        _require(raw_features.shape == (len(rows), 342) and raw_features.dtype.kind == 'f'
                 and np.isfinite(raw_features).all(), 'Invalid official visual matrix')
        _require(raw_valid.dtype == np.bool_ and raw_valid.shape == (len(rows),)
                 and np.array_equal(raw_valid, np.any(raw_features != 0, axis=1)),
                 'Official visual validity must match nonzero vectors')
        features, valid = raw_features[order].copy(), raw_valid[order].copy()
    return {'features': features, 'valid': valid}, {
        'sha256': expected_sha256, 'array_fields_read': list(OFFICIAL_FIELDS),
        'shape': list(features.shape), 'dtype': str(features.dtype), 'valid_vectors': int(valid.sum()),
        'canonical_key_digest': _row_digest(rows), 'row_order_reindex_count': int(np.count_nonzero(order != np.arange(len(order)))),
        'numeric_values_preserved_without_cast': True, 'non_visual_arrays_decompressed': False}


def load_labels(roster, expected_sha256, rows):
    """Join signed MELD labels to both original annotation CSVs by raw identity."""
    _require(set(rows) == set(SPLITS), 'Label diagnostics require explicit Train/Validation only')
    _require(file_sha(roster) == expected_sha256, 'Original Train/Validation label roster SHA-256 mismatch')
    labels_by_key = {split: {} for split in SPLITS}
    with Path(roster).open(encoding='utf-8') as stream:
        for line in stream:
            raw = json.loads(line)
            _require(raw['split'] in SPLITS, 'Forbidden split in the signed Train/Validation roster')
            if raw['dataset'] != 'MELD':
                continue
            split, key = raw['split'], row_key(raw)
            _require(key not in labels_by_key[split], 'Duplicate signed MELD label identity')
            label = raw['label']
            _require(isinstance(label, Integral) and not isinstance(label, bool) and 0 <= label < len(CLASSES),
                     'Every MELD diagnostic row requires a known original emotion label')
            labels_by_key[split][key] = {name: raw[name] for name in (
                'label', 'raw_dialogue_id', 'utterance_id', 'speaker', 'source_emotion', 'label_source', 'label_source_sha256')}
    out, proof = {}, {}
    for split in SPLITS:
        expected = [row_key(row) for row in rows[split]]
        records = labels_by_key[split]
        _require(all(row['split'] == split and row.get('dataset', 'MELD') == 'MELD' for row in rows[split])
                 and len(set(expected)) == len(expected) and set(records) == set(expected),
                 'Original labels differ from complete Canonical MELD rows')
        locations = {(r['label_source'], r['label_source_sha256']) for r in records.values()}
        _require(len(locations) == 1, 'One signed original annotation CSV is required per split')
        source, signature = next(iter(locations))
        _require(Path(source).name == LABEL_FILENAMES[split], 'Unexpected annotation CSV for the allowed split')
        _require(file_sha(source) == signature, 'Original annotation CSV SHA-256 mismatch')
        annotations = {}
        with Path(source).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            _require({'Dialogue_ID', 'Utterance_ID', 'Emotion', 'Speaker'} <= set(reader.fieldnames or ()),
                     'Original emotion CSV lacks required identity/label columns')
            for row in reader:
                key = int(row['Dialogue_ID']), int(row['Utterance_ID'])
                _require(key not in annotations, 'Duplicate original annotation CSV identity')
                annotations[key] = row['Emotion'].strip().casefold(), row['Speaker'].strip()
        raw_keys = {(int(r['raw_dialogue_id']), int(r['utterance_id'])) for r in records.values()}
        _require(set(annotations) == raw_keys, 'Annotation CSV does not match the full Canonical label roster')
        values = []
        for source_row in rows[split]:
            record = records[row_key(source_row)]
            emotion, speaker = annotations[int(record['raw_dialogue_id']), int(record['utterance_id'])]
            _require(emotion == CLASSES[record['label']] == record['source_emotion'].strip().casefold()
                     and speaker == record['speaker'] == source_row['speaker'],
                     'Original CSV emotion/speaker differs from the signed Canonical label')
            values.append(record['label'])
        out[split] = np.asarray(values, dtype=np.int64)
        proof[split] = {'rows': len(values), 'known_label_rows': len(values), 'source_csv': str(source),
            'source_csv_sha256': signature, 'source_type': 'original MELD emotion CSV',
            'columns_used': ['Dialogue_ID', 'Utterance_ID', 'Emotion', 'Speaker'],
            'join': 'raw_dialogue_id + utterance_id to original CSV; final vector follows full Canonical source keys',
            'csv_label_and_speaker_checks': len(values), 'canonical_key_digest': _row_digest(rows[split])}
    return out, {'roster_sha256': expected_sha256, 'classes_in_integer_order': list(CLASSES),
                 'splits': proof, 'scope': 'Authorized MELD Train/Validation linear diagnostics only',
                 'labels_or_raw_text_publicly_exported_by_loader': False}


def load_sources(source_root, repo):
    """Return base assets unchanged, official visual matrices, labels and provenance."""
    source_root, repo = Path(source_root).resolve(), Path(repo).resolve()
    assets = load_assets(source_root, repo)
    _require(set(assets['rows']) == set(SPLITS), 'Base loader changed the Train/Validation whitelist')
    raw = subprocess.check_output(['git', 'show', f'{BASE}:{HYBRID}'], cwd=repo)
    hybrid = json.loads(raw)
    sources = assets['manifest']['source_sha256']
    canonical_signatures = {value for key, value in sources.items() if key.endswith(':canonical_split/canonical_split_manifest.json')}
    _require(canonical_signatures == {hybrid['canonical_sha256']}, 'Official and base visual Canonical signatures differ')
    official, evidence = {}, {}
    for split in SPLITS:
        record = hybrid['datasets']['MELD']['roles'][split]
        _require(record['path'] == f'MELD/{split}.npz', 'Unexpected official aligned split path')
        path = source_root / ALIGNED / record['path']
        official[split], evidence[split] = load_official(path, assets['rows'][split], record['sha256'], split)
        evidence[split]['path'] = str(path)
    roster = source_root / ROSTER
    expected = sources[str(roster)]
    labels, label_proof = load_labels(roster, expected, assets['rows'])
    return {'assets': assets, 'official': official, 'labels': labels, 'manifest': {
        'base_commit': BASE, 'dataset': 'MELD', 'allowed_splits': list(SPLITS),
        'human_review_status': 'PENDING_HUMAN_REVIEW',
        'public_hybrid_manifest_sha256': sha256(raw).hexdigest(), 'official_visual': evidence,
        'label_provenance': label_proof, 'base_asset_provenance': assets['manifest'],
        'base_asset_loader_supervision_returned': False, 'label_arrays_returned_by_this_authorized_audit': True,
        'official_mixed_split_pickle_opened': False, 'test_arrays_or_media_opened_this_load': False,
        'audio_or_text_arrays_decompressed': False, 'model_or_video_inference_calls': 0,
        'label_arrays_saved_or_published_by_loader': False}}
