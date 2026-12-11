"""Local toy-asset tests; no network, pretrained tensors or model initialization."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import light_asd, talknet
from .prepare_upstream import prepare


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args = []
        models = {}
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(self.temp.cleanup)
        for name, module, weight_constant, commit, repository in (
            ('talknet', talknet, 'WEIGHTS_SHA256', talknet.COMMIT, 'https://github.com/TaoRuijie/TalkNet-ASD'),
            ('light_asd', light_asd, 'WEIGHT_SHA256', light_asd.UPSTREAM_COMMIT, light_asd.UPSTREAM_URL)):
            repo = self.root / name
            repo.mkdir()
            (repo / 'core.py').write_bytes((name + ' source').encode())
            (repo / 'LICENSE').write_bytes(b'MIT toy notice')
            weight = self.root / (name + '.model')
            weight.write_bytes((name + ' official fixture weight').encode())
            source_sha = {'core.py': sha256((repo / 'core.py').read_bytes()).hexdigest()}
            expected = sha256(weight.read_bytes()).hexdigest()
            self.stack.enter_context(patch.object(module, 'SOURCE_SHA256', source_sha))
            self.stack.enter_context(patch.object(module, weight_constant, expected))
            models[name] = {'repository': repository, 'commit': commit, 'checkpoint_name': name + '.model',
                'checkpoint_sha256': expected, 'checkpoint_bytes': weight.stat().st_size,
                'download_url': 'https://example.invalid/not-downloaded',
                'source_sha256': {**source_sha, 'LICENSE': sha256((repo / 'LICENSE').read_bytes()).hexdigest()},
                'license': {'code': 'MIT'}, 'runtime': {'published_host': 'old-reference-host'},
                'input_protocol': {'fps': 25}, 'training_overlap_risk': {'exact_video_overlap_not_certified': True}}
            self.args.extend((repo, weight))
        self.manifest = self.root / 'VISUAL_FEATURE_MANIFEST.json'
        self.manifest.write_text(json.dumps({'upstream_models': models}))
        self.dest = self.root / 'private'
        self.talk_verify = self.stack.enter_context(patch.object(talknet, 'verify_sources', return_value={}))
        self.light_verify = self.stack.enter_context(patch.object(light_asd, '_verify_sources'))

    def invoke(self):
        return prepare(self.manifest, *self.args, self.dest)

    def test_schema_is_compatible_with_run_and_finalization_without_claiming_inference(self):
        paths = self.invoke()
        t = json.loads(paths['talknet'].read_text())
        l = json.loads(paths['light_asd'].read_text())
        self.assertEqual(t['repo_path'], str(self.args[0]))
        self.assertEqual(t['checkpoint_path'], str(self.args[1]))
        self.assertEqual(l['upstream']['repo_path'], str(self.args[2]))
        self.assertEqual(l['weights']['local_path'], str(self.args[3]))
        self.assertEqual(t['source_file_sha256']['LICENSE'], l['upstream']['source_sha256']['LICENSE'])
        for record in (t, l):
            self.assertFalse(record['verification']['models_loaded'])
            self.assertEqual(record['verification']['network_calls'], 0)
            self.assertEqual(record['published_reference_runtime']['published_host'], 'old-reference-host')
        self.assertTrue(t['runtime']['preparation_only'])
        self.assertTrue(l['environment']['preparation_only'])
        self.talk_verify.assert_called_once_with(self.args[0], self.args[1])
        self.light_verify.assert_called_once_with(self.args[2])

    def test_wrong_weight_or_changed_source_is_rejected_without_receipts(self):
        self.args[3].write_bytes(b'not the recorded checkpoint')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            self.invoke()
        self.assertFalse(self.dest.exists())

    def test_manifest_cannot_replace_the_pinned_commit_or_omit_core_hashes(self):
        value = json.loads(self.manifest.read_text())
        value['upstream_models']['talknet']['commit'] = 'wrong-commit'
        self.manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'pinned'):
            self.invoke()

    def test_changed_documented_source_is_rejected(self):
        (self.args[2] / 'LICENSE').write_bytes(b'changed after publication')
        with self.assertRaisesRegex(ValueError, 'source'):
            self.invoke()
        self.assertFalse(self.dest.exists())

    def test_missing_pinned_core_hash_is_rejected(self):
        value = json.loads(self.manifest.read_text())
        del value['upstream_models']['talknet']['source_sha256']['core.py']
        self.manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'core source'):
            self.invoke()

    def test_receipts_cannot_be_written_inside_an_official_checkout(self):
        self.dest = self.args[0] / 'private-output'
        with self.assertRaisesRegex(ValueError, 'official source checkout'):
            self.invoke()
        self.assertFalse(self.dest.exists())

    def test_identical_existing_receipts_are_not_rewritten(self):
        paths = self.invoke()
        before = {name: (p.read_bytes(), p.stat().st_mtime_ns) for name, p in paths.items()}
        self.invoke()
        self.assertEqual(before, {name: (p.read_bytes(), p.stat().st_mtime_ns) for name, p in paths.items()})

    def test_different_existing_receipt_blocks_both_writes(self):
        path = self.dest / 'upstream/light-asd/upstream_receipt.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"private_record":"keep unchanged"}\n')
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'existing'):
            self.invoke()
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse((self.dest / 'upstream/talknet/upstream_receipt.json').exists())

    def test_source_paths_cannot_escape_the_official_checkout(self):
        value = json.loads(self.manifest.read_text())
        value['upstream_models']['talknet']['source_sha256']['../private-secret'] = '0' * 64
        self.manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'source path'):
            self.invoke()


if __name__ == '__main__':
    unittest.main()
