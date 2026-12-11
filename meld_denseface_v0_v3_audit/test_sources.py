"""Synthetic signed-asset tests: exact joins, visual-only members and scoped labels."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .sources import ALIGNED, CLASSES, ROSTER, load_labels, load_official, load_sources


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class SourcesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows, self.official, self.raw = {}, {}, []
        for split, dialogue in (('train', 10), ('validation', 20)):
            self.rows[split] = [dict(dataset='MELD', split=split, dialogue_id=dialogue, utterance_id=i,
                source_utterance_index=i, speaker='ToyRole') for i in (0, 1)]
            source = self.root / ('train_sent_emo.csv' if split == 'train' else 'dev_sent_emo.csv')
            with source.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['Dialogue_ID', 'Utterance_ID', 'Emotion', 'Speaker', 'Utterance'])
                writer.writeheader()
                writer.writerows(dict(Dialogue_ID=0, Utterance_ID=i, Emotion=CLASSES[i], Speaker='ToyRole',
                                      Utterance='unused synthetic text') for i in (1, 0))
            for i, row in enumerate(self.rows[split]):
                self.raw.append({**row, 'raw_dialogue_id': 0, 'label': i, 'source_emotion': CLASSES[i],
                                 'label_source': str(source), 'label_source_sha256': digest(source)})
            path = self.root / ALIGNED / 'MELD' / f'{split}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            # Reversed source order forces actual identity-based alignment.
            visual = np.stack([np.full(342, 2., dtype=np.float64), np.zeros(342, dtype=np.float64)])
            np.savez(path, visual=visual, visual_valid=[True, False], dialogue_id=[dialogue, dialogue],
                utterance_id=[1, 0], source_utterance_index=[1, 0],
                audio=np.array([object()], dtype=object), official_text=np.array([object()], dtype=object),
                lyx_text=np.array([object()], dtype=object))
            self.official[split] = path
        self.roster = self.root / ROSTER
        self.roster.parent.mkdir(parents=True)
        self.write_roster()

    def write_roster(self):
        self.roster.write_text(''.join(json.dumps(row) + '\n' for row in reversed(self.raw)))

    def test_visual_reindex_preserves_dtype_and_never_decodes_object_audio_text(self):
        record, proof = load_official(self.official['train'], self.rows['train'], digest(self.official['train']), 'train')
        self.assertEqual(record['features'].dtype, np.float64)
        np.testing.assert_array_equal(record['features'][:, 0], [0., 2.])
        np.testing.assert_array_equal(record['valid'], [False, True])
        self.assertEqual(proof['row_order_reindex_count'], 2)
        self.assertNotIn('audio', proof['array_fields_read'])
        self.assertFalse(proof['non_visual_arrays_decompressed'])

    def test_sha_mismatch_duplicate_keys_and_bad_mask_are_rejected(self):
        path = self.official['train']
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            load_official(path, self.rows['train'], '0' * 64, 'train')
        np.savez(path, visual=np.zeros((2, 342)), visual_valid=[True, False], dialogue_id=[10, 10],
                 utterance_id=[0, 1], source_utterance_index=[0, 1])
        with self.assertRaisesRegex(ValueError, 'validity'):
            load_official(path, self.rows['train'], digest(path), 'train')
        np.savez(path, visual=np.zeros((2, 342)), visual_valid=[False, False], dialogue_id=[10, 10],
                 utterance_id=[0, 0], source_utterance_index=[0, 0])
        with self.assertRaisesRegex(ValueError, 'row keys'):
            load_official(path, self.rows['train'], digest(path), 'train')

    def test_forbidden_role_fails_before_opening_an_archive(self):
        with patch('meld_denseface_v0_v3_audit.sources.np.load') as opened:
            with self.assertRaisesRegex(ValueError, 'Train/Validation'):
                load_official(self.root / 'not-opened.npz', self.rows['validation'], '0' * 64, 'test')
            opened.assert_not_called()

    def test_labels_join_raw_csv_dialogues_but_return_canonical_order(self):
        labels, proof = load_labels(self.roster, digest(self.roster), self.rows)
        for split in ('train', 'validation'):
            np.testing.assert_array_equal(labels[split], [0, 1])
            self.assertEqual(labels[split].dtype, np.int64)
            self.assertEqual(proof['splits'][split]['csv_label_and_speaker_checks'], 2)
        self.assertEqual(proof['classes_in_integer_order'], list(CLASSES))

    def test_changed_original_csv_unknown_labels_and_forbidden_roster_role_fail(self):
        source = self.root / 'dev_sent_emo.csv'
        source.write_text(source.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'CSV SHA-256'):
            load_labels(self.roster, digest(self.roster), self.rows)
        self.raw[0]['label'] = None
        self.write_roster()
        with self.assertRaisesRegex(ValueError, 'known original emotion'):
            load_labels(self.roster, digest(self.roster), self.rows)
        self.raw[0]['split'] = 'test'
        self.write_roster()
        with self.assertRaisesRegex(ValueError, 'Forbidden split'):
            load_labels(self.roster, digest(self.roster), self.rows)

    def test_signed_integer_and_original_emotion_must_agree(self):
        self.raw[0]['label'] = 5
        self.write_roster()
        with self.assertRaisesRegex(ValueError, 'emotion/speaker'):
            load_labels(self.roster, digest(self.roster), self.rows)

    def test_bundle_retains_base_assets_and_adds_only_explicit_visual_labels(self):
        base = {'rows': self.rows, 'manifest': {'source_sha256': {
            str(self.roster): digest(self.roster), 'git:legacy:canonical_split/canonical_split_manifest.json': 'canonical'}}}
        hybrid = {'canonical_sha256': 'canonical', 'datasets': {'MELD': {'roles': {
            split: {'path': f'MELD/{split}.npz', 'sha256': digest(path)} for split, path in self.official.items()}}}}
        with patch('meld_denseface_v0_v3_audit.sources.load_assets', return_value=base):
            with patch('meld_denseface_v0_v3_audit.sources.subprocess.check_output', return_value=json.dumps(hybrid).encode()):
                result = load_sources(self.root, self.root)
        self.assertIs(result['assets'], base)
        self.assertEqual(set(result['official']), {'train', 'validation'})
        self.assertFalse(result['manifest']['official_mixed_split_pickle_opened'])
        self.assertFalse(result['manifest']['audio_or_text_arrays_decompressed'])
        self.assertTrue(result['manifest']['label_arrays_returned_by_this_authorized_audit'])


if __name__ == '__main__':
    unittest.main()
