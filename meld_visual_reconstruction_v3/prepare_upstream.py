"""Verify already-downloaded official assets and rebuild private V3 receipts.

This command reads the published aggregate manifest and local upstream code and
checkpoints only. It never downloads, imports an upstream model, opens dataset
rows, initializes Torch, trains, or modifies an official checkout.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys

from . import light_asd, talknet


def _sha(path):
    checksum = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def _runtime():
    packages = {}
    for name in ('numpy', 'torch', 'scipy', 'python-speech-features', 'opencv-python'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {'preparation_only': True, 'python': platform.python_version(),
            'executable': sys.executable, 'host': platform.node(), 'packages': packages}


def _validate(spec, repo, weights, *, repository, commit, source_sha, weight_sha):
    if spec['repository'].rstrip('/') != repository or spec['commit'] != commit:
        raise ValueError('Published upstream differs from the pinned official repository/commit')
    if spec['checkpoint_sha256'] != weight_sha:
        raise ValueError('Published checkpoint differs from the pinned official AVA checkpoint')
    for name, expected in source_sha.items():
        if spec['source_sha256'].get(name) != expected:
            raise ValueError('Published core source SHA-256 differs from the pinned inference adapter')
    for name, expected in spec['source_sha256'].items():
        relative = Path(name)
        path = (repo / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or '.git' in relative.parts or not path.is_relative_to(repo):
            raise ValueError('Published source path escapes the official checkout')
        if _sha(path) != expected:
            raise ValueError(f'Published upstream source SHA-256 mismatch: {name}')
    if _sha(weights) != weight_sha or weights.stat().st_size != spec['checkpoint_bytes']:
        raise ValueError('Local official AVA checkpoint bytes/SHA-256 differ from publication')
    for name in ('checkpoint_name', 'download_url', 'license', 'runtime', 'input_protocol', 'training_overlap_risk'):
        if name not in spec:
            raise ValueError(f'Published upstream provenance lacks {name}')


def prepare(manifest_path, talknet_repo, talknet_weights, light_asd_repo, light_asd_weights, dest):
    """Return compatible receipt paths after checking every input and existing file."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_bytes())
    models = manifest['upstream_models']
    if set(models) != {'talknet', 'light_asd'}:
        raise ValueError('Expected exactly two published AVA upstream model records')
    tr, tw, lr, lw = (Path(path).resolve() for path in (talknet_repo, talknet_weights, light_asd_repo, light_asd_weights))
    _validate(models['talknet'], tr, tw, repository='https://github.com/TaoRuijie/TalkNet-ASD',
              commit=talknet.COMMIT, source_sha=talknet.SOURCE_SHA256, weight_sha=talknet.WEIGHTS_SHA256)
    _validate(models['light_asd'], lr, lw, repository=light_asd.UPSTREAM_URL,
              commit=light_asd.UPSTREAM_COMMIT, source_sha=light_asd.SOURCE_SHA256, weight_sha=light_asd.WEIGHT_SHA256)
    # These existing helpers additionally verify Git HEAD and the pinned core;
    # neither helper imports or initializes a neural model.
    talknet.verify_sources(tr, tw)
    light_asd._verify_sources(lr)
    common = {'human_review_status': 'PENDING_HUMAN_REVIEW',
        'prepared_from_public_manifest_sha256': _sha(manifest_path),
        'verification': {'source_files_verified': True, 'checkpoint_verified': True,
                         'models_loaded': False, 'network_calls': 0, 'training_calls': 0,
                         'dataset_or_raw_sample_files_opened': 0}}
    runtime = _runtime()
    talk, light = models['talknet'], models['light_asd']
    receipts = {
        'talknet': {**deepcopy(common), 'official_repository': talk['repository'], 'commit': talk['commit'],
            'repo_path': str(tr), 'checkpoint_path': str(tw), 'checkpoint_name': talk['checkpoint_name'],
            'checkpoint_sha256': talk['checkpoint_sha256'], 'checkpoint_bytes': talk['checkpoint_bytes'],
            'checkpoint_download_url': talk['download_url'], 'source_file_sha256': deepcopy(talk['source_sha256']),
            'license': deepcopy(talk['license']), 'runtime': deepcopy(runtime),
            'published_reference_runtime': deepcopy(talk['runtime']), 'input_protocol': deepcopy(talk['input_protocol']),
            'training_overlap_risk': deepcopy(talk['training_overlap_risk'])},
        'light_asd': {**deepcopy(common), 'status': 'LOCAL_ASSETS_VERIFIED',
            'upstream': {'repository': light['repository'], 'commit': light['commit'], 'repo_path': str(lr),
                         'source_sha256': deepcopy(light['source_sha256'])},
            'weights': {'selected': light['checkpoint_name'], 'local_path': str(lw),
                        'sha256': light['checkpoint_sha256'], 'bytes': light['checkpoint_bytes'],
                        'download_url': light['download_url']},
            'license': deepcopy(light['license']), 'environment': deepcopy(runtime),
            'published_reference_runtime': deepcopy(light['runtime']), 'input_contract': deepcopy(light['input_protocol']),
            'training_overlap_risk': deepcopy(light['training_overlap_risk'])}}
    root = Path(dest).resolve()
    paths = {name: root / 'upstream' / directory / 'upstream_receipt.json'
             for name, directory in (('talknet', 'talknet'), ('light_asd', 'light-asd'))}
    # Check both destinations before creating either record. Equivalent JSON is
    # idempotent even if its original whitespace differs; preserve its bytes.
    for name, path in paths.items():
        if any(path.resolve().is_relative_to(repo) for repo in (tr, lr)):
            raise ValueError('Receipt destination must not modify an official source checkout')
        if path.exists() and json.loads(path.read_bytes()) != receipts[name]:
            raise ValueError(f'Different existing upstream receipt must not be overwritten: {path}')
    for name, path in paths.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as stream:
                json.dump(receipts[name], stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write('\n')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path, help='Published VISUAL_FEATURE_MANIFEST.json')
    parser.add_argument('--talknet-repo', required=True, type=Path)
    parser.add_argument('--talknet-weights', required=True, type=Path)
    parser.add_argument('--light-asd-repo', required=True, type=Path)
    parser.add_argument('--light-asd-weights', required=True, type=Path)
    parser.add_argument('--dest', required=True, type=Path, help='Private run root used by run/finalize --private')
    args = parser.parse_args()
    paths = prepare(args.manifest, args.talknet_repo, args.talknet_weights,
                    args.light_asd_repo, args.light_asd_weights, args.dest)
    for name, path in paths.items():
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
