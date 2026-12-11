"""Synthetic tests of independent confirmation sampling and blank human forms."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .assets import dialogue_group
from .review import ANSWER_FIELDS, REGION_ANSWER_FIELDS, prepare_review, read_gray_sample, sample_cases, wilson95


def protocol():
    return {'group_seed': 'LYX-MELD-visual-v3-dialogue-split-v1', 'fps': 25, 'decode_size': [40, 30],
            'blind_review': {'seed': 'synthetic-review-v1', 'split': 'confirmation_dialogues_only',
                'strata': ['newly_accepted', 'originally_accepted', 'still_rejected'],
                'target_per_split_per_stratum': 2, 'maximum_one_case_per_dialogue_per_stratum': True,
                'reviewers_required': 2, 'labels': ['correct_target_and_speaking', 'wrong_identity',
                'target_not_visible', 'non_speaking_reaction', 'track_switch', 'ambiguous', 'unscorable']}}


def toy():
    assets = {'rows': {}, 'baseline': {}, 'crops': {}, 'paths': {}}
    records = {}
    for split in ('train', 'validation'):
        ds = [d for d in range(100) if dialogue_group(split, d) == 'confirmation'][:6]
        dev = next(d for d in range(100) if dialogue_group(split, d) == 'development')
        rows, cases, mask = [], [], []
        for j, d in enumerate([*ds, dev]):
            for u in range(2):
                old, accepted = j % 3 == 1, j % 3 != 2
                row = dict(dataset='MELD', split=split, dialogue_id=d, utterance_id=u,
                           source_utterance_index=u, speaker='TargetRole', video_path='', video_sha256='',
                           media_start_seconds=None, media_end_seconds=None)
                rows.append(row)
                mask.append(old)
                cases.append({**{k: row[k] for k in ('split', 'dialogue_id', 'utterance_id', 'source_utterance_index', 'video_sha256')},
                    'group': dialogue_group(split, d), 'original_valid': old,
                    'methods': {'combined': {'accepted': accepted}}, 'selected': {'combined': []}, 'tracks': []})
        assets['rows'][split], records[split] = rows, cases
        assets['baseline'][split] = {'v0_valid': np.array(mask, dtype=bool)}
        assets['crops'][split] = {'v0': {}}
    return assets, records


class ReviewTests(unittest.TestCase):
    def test_wilson_requires_an_actual_nonzero_denominator(self):
        self.assertIsNone(wilson95(0, 0))
        lo, hi = wilson95(9, 10)
        self.assertAlmostEqual(lo, .5958499732)
        self.assertAlmostEqual(hi, .9821237869)
        for s, n in [(1, 0), (-1, 10), (11, 10), (1.2, 10)]:
            with self.assertRaises(ValueError):
                wilson95(s, n)

    def test_sampling_is_hash_determined_confirmation_only_and_dialogue_unique(self):
        assets, records = toy()
        chosen, counts = sample_cases(assets, records, protocol())
        shuffled = {s: list(reversed(block)) for s, block in records.items()}
        other, _ = sample_cases(assets, shuffled, protocol())
        key = lambda r: (r['split'], r['stratum'], r['key'])
        self.assertEqual(sorted(map(key, chosen)), sorted(map(key, other)))
        for split in ('train', 'validation'):
            block = [r for r in chosen if r['split'] == split]
            self.assertEqual(len(block), 6)
            self.assertEqual(len({r['key'][0] for r in block}), 6)
            self.assertTrue(all(dialogue_group(split, r['key'][0]) == 'confirmation' for r in block))
            self.assertTrue(all(r['selected_cases'] == 2 for r in counts[split].values()))

    def test_shortfalls_are_not_filled_by_reusing_a_dialogue_or_development(self):
        assets, records = toy()
        p = protocol()
        p['blind_review']['target_per_split_per_stratum'] = 30
        chosen, counts = sample_cases(assets, records, p)
        self.assertEqual(len(chosen), 12)
        self.assertTrue(all(r['shortfall'] == 28 for block in counts.values() for r in block.values()))

    def test_a_dialogue_shared_by_strata_is_never_selected_twice(self):
        assets, records = toy()
        for split in ('train', 'validation'):
            rows = assets['rows'][split]
            # Give all three strata a case in every confirmation Dialogue.
            additions = []
            for i in range(0, len(rows), 2):
                dialogue_rows = rows[i:i + 2]
                for u, row in enumerate(dialogue_rows):
                    case = records[split][i + u]
                    case['original_valid'] = bool(u)
                    case['methods']['combined']['accepted'] = True
                    assets['baseline'][split]['v0_valid'][i + u] = bool(u)
                added = {**dialogue_rows[0], 'utterance_id': 2, 'source_utterance_index': 2}
                additions.append((added, {**records[split][i], 'utterance_id': 2, 'source_utterance_index': 2,
                                         'original_valid': False, 'methods': {'combined': {'accepted': False}}}))
            for row, case in additions:
                rows.append(row)
                records[split].append(case)
            assets['baseline'][split]['v0_valid'] = np.r_[assets['baseline'][split]['v0_valid'], np.zeros(len(additions), dtype=bool)]
        chosen, _ = sample_cases(assets, records, protocol())
        for split in ('train', 'validation'):
            selected = [r for r in chosen if r['split'] == split]
            self.assertEqual(len(selected), len({r['key'][0] for r in selected}))

    def test_test_records_and_mismatched_identity_or_original_mask_fail_closed(self):
        assets, records = toy()
        with self.assertRaises(ValueError):
            sample_cases(assets, {**records, 'test': []}, protocol())
        records['train'][0]['original_valid'] = not records['train'][0]['original_valid']
        with self.assertRaises(ValueError):
            sample_cases(assets, records, protocol())

    def test_blank_packets_do_not_expose_methods_scores_strata_or_source_keys(self):
        assets, records = toy()
        with tempfile.TemporaryDirectory() as folder:
            quality = prepare_review(assets, records, protocol(), Path(folder))
            root = Path(folder) / 'blind_review'
            packet = root / 'reviewer_packet'
            self.assertTrue((root / 'private_mapping.json').is_file())
            self.assertFalse((packet / 'private_mapping.json').exists())
            for name in ('reviewer1.csv', 'reviewer2.csv'):
                with (packet / name).open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 12)
                self.assertTrue(all(r[field] == '' for r in rows for field in ANSWER_FIELDS))
            text = '\n'.join(p.read_text() for p in packet.rglob('*') if p.is_file() and p.suffix in ('.csv', '.md', '.html', '.json'))
            for forbidden in ('newly_accepted', 'originally_accepted', 'still_rejected', 'talknet', 'light_asd', 'combined', 'dialogue_id', 'utterance_id', 'score'):
                self.assertNotIn(forbidden, text.lower())
            self.assertEqual(quality['annotations_received'], 0)
            self.assertEqual(quality['reviewers_completed'], 0)
            self.assertIsNone(quality['manual_estimate']['confidence_interval'])
            self.assertEqual(quality['manual_status'], 'not_estimable')
            with self.assertRaises(ValueError):
                prepare_review(assets, records, protocol(), Path(folder))

    def test_lazy_gray_reader_returns_only_selected_rows_and_validates_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic.npz'
            gray = np.arange(20 * 64 * 64, dtype=np.uint8).reshape(20, 64, 64)
            np.savez_compressed(path, gray=gray)
            frames = read_gray_sample({'path': str(path), 'start': 4, 'stop': 15}, maximum=3)
            self.assertEqual(frames.shape, (3, 64, 64))
            np.testing.assert_array_equal(frames, gray[[4, 9, 14]])
            with self.assertRaises(ValueError):
                read_gray_sample({'path': str(path), 'start': 4, 'stop': 21})

    def test_private_selected_indices_keep_their_method_track_namespace(self):
        assets, records = toy()
        for cases in records.values():
            for case in cases:
                case['selected'] = {'talknet': [0], 'light_asd': [0], 'combined': [0]}
                case['standard_tracks'] = [{'marker': 'standard-track-zero'}]
                case['improved_tracks'] = [{'marker': 'improved-track-zero'}]
                case['tracks'] = case['improved_tracks']
        with tempfile.TemporaryDirectory() as folder:
            quality = prepare_review(assets, records, protocol(), Path(folder))
            value = json.loads((Path(folder) / 'blind_review/private_mapping.json').read_text())
            for case in value['cases'].values():
                self.assertEqual(case['selected_track_namespaces']['talknet'], 'standard_tracks')
                self.assertEqual(case['selected_track_namespaces']['light_asd'], 'standard_tracks')
                self.assertEqual(case['selected_track_namespaces']['combined'], 'tracks')
                self.assertEqual(case['standard_tracks'][0]['marker'], 'standard-track-zero')
                self.assertEqual(case['tracks'][0]['marker'], 'improved-track-zero')
            self.assertIn('standalone', value['packet_scope'])
            self.assertIn('No accuracy estimate', quality['packet_accuracy_scope'])

    def test_each_neutral_reference_has_two_independent_empty_judgment_forms(self):
        assets, records = toy()
        for cases in records.values():
            for case in cases:
                case['tracks'] = [{'start': 0, 'stop': 10, 'frame_boxes': [[0, 1, 1, 2, 2]]}]
        evidence = {'media_status': 'prepared', 'anchors': [], 'roi_alias_mapping': {'ROI A': 0},
                    'crop_panel_mapping': [{'alias': 'View A', 'private_source': 'frozen_v0'}]}
        with tempfile.TemporaryDirectory() as folder:
            with patch('meld_visual_reconstruction_v3.review._materialize', return_value=evidence):
                quality = prepare_review(assets, records, protocol(), Path(folder))
            for reviewer in (1, 2):
                path = Path(folder) / 'blind_review/reviewer_packet' / f'reviewer{reviewer}_regions.csv'
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 24)
                self.assertTrue(all(r[k] == '' for r in rows for k in REGION_ANSWER_FIELDS))
                self.assertEqual({r['reference_alias'] for r in rows}, {'ROI A', 'View A'})
                self.assertNotIn('frozen_v0', path.read_text())
            self.assertEqual(quality['annotations_received'], 0)
            self.assertEqual(quality['neutral_reference_rows_per_reviewer'], 24)

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'Requires the existing visual runtime OpenCV')
    def test_toy_anchor_and_roi_materialization_uses_no_real_media(self):
        assets, records = toy()
        row, case = assets['rows']['train'][0], records['train'][0]
        row.update(video_path='toy-only.mp4', video_sha256='toy')
        case['video_sha256'] = 'toy'
        case['tracks'] = [{'frame_boxes': [[0, 5, 5, 10, 10], [9, 7, 5, 10, 10]]}]
        frames = np.zeros((10, 30, 40, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            with patch('meld_visual_reconstruction_v3.review._decode_frames', return_value=frames):
                with patch('meld_visual_reconstruction_v3.review.file_sha', return_value='toy'):
                    from .review import _materialize
                    output = Path(folder) / 'case'
                    output.mkdir()
                    evidence = _materialize(assets, row, case, protocol(), Path(folder), output, 'R-opaque')
            self.assertEqual(evidence['media_status'], 'prepared')
            self.assertEqual(len(evidence['anchors']), 3)
            self.assertTrue((output / 'source.mp4').is_symlink())
            self.assertTrue((output / 'roi_contact.png').is_file())
            self.assertEqual(evidence['anchors'][0]['frame'], 0)


if __name__ == '__main__':
    unittest.main()
