"""Synthetic source/lineage and tie-aware curriculum tests; no dataset access."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location('phase2_3_source_curriculum_audit', Path(__file__).with_name('audit.py'))
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def difficulty_fixture():
    groups = [('private_a', 3, 2), ('private_b', 2, 2), ('private_c', 1, 1)]
    teacher = {'checkpoint_sha256': 'teacher', 'selection_sha256': 'selection'}
    record = {'role': 'train', 'dataset': 'IEMOCAP', 'objective': 'weighted_nll',
              'model': 'm3net', 'seed': 1475, 'test_labels_read': False,
              'source_lock_sha256': 'lock', 'input_sha256': 'input',
              'm3net_checkpoint_sha256': 'teacher', 'm3net_selection_sha256': 'selection',
              'unknown_supervised_rows': 0, 'context_rows': 6, 'known_supervised_rows': 5,
              'dialogues': [{'id': d, 'utterances': n, 'known': k, 'difficulty': s,
                             'modality_rank': .2, 'context_rank': .3}
                            for (d,n,k),s in zip(groups, [0.2,0.2,0.8])]}
    child = {'difficulty': {'sha256': 'difficulty', 'teacher_checkpoint_sha256': 'teacher'}}
    return record, groups, teacher, child


class AuditTests(unittest.TestCase):
    def test_average_tie_spearman_and_tau_b_do_not_tie_break_for_statistics(self):
        out = audit.rank_similarity([1,1,3,4], [1,2,2,4])
        self.assertAlmostEqual(out['spearman'], 5/6)
        self.assertAlmostEqual(out['kendall_tau_b'], .8)
        self.assertEqual(out['ties_a'], 1)
        self.assertEqual(out['ties_b'], 1)

    def test_rank_reversal_and_constant_unestimable(self):
        self.assertAlmostEqual(audit.rank_similarity([1,2,3],[3,2,1])['spearman'], -1)
        out = audit.rank_similarity([1,1,1],[1,2,3])
        self.assertEqual(out['status'], 'NOT_ESTIMABLE_CONSTANT_DIFFICULTY')
        self.assertIsNone(out['spearman'])
        self.assertIsNone(out['kendall_tau_b'])

    def test_rank_inputs_fail_closed(self):
        for a,b in [([1,2],[1]), ([1,float('nan')],[1,2]), ([1],[1])]:
            with self.assertRaises(ValueError): audit.rank_similarity(a,b)

    def test_actual_stable_sort_and_restored_order_are_distinct(self):
        ranked, selected, ratio = audit.curriculum_order([.8,.2,.2,.1], 1, .5)
        self.assertEqual(ranked, [3,1,2,0])
        self.assertEqual(selected, [1,3])
        self.assertEqual(ratio, .5)

    def test_iemocap_requested_epochs_use_original_floor_and_cap(self):
        scores = list(range(108))
        for epoch,n in [(1,16),(20,108),(40,108),(80,108)]:
            _, selected, _ = audit.curriculum_order(scores,epoch,.15)
            self.assertEqual(len(selected),n)
        self.assertEqual(len(audit.curriculum_order(scores,7,.15)[1]),108)

    def test_prefix_metrics_compare_same_size_sets_and_runtime_order(self):
        out = audit.prefix_similarity([.1,.2,.3,.4],[.3,.2,.1,.4],1,.5)
        self.assertEqual(out['selected_a'],2)
        self.assertEqual(out['intersection'],1)
        self.assertAlmostEqual(out['jaccard'],1/3)
        self.assertEqual(out['same_size_overlap_rate'],.5)
        self.assertFalse(out['restored_order_equal'])
        full = audit.prefix_similarity([.1,.2,.3,.4],[.3,.2,.1,.4],20,.15)
        self.assertTrue(full['restored_order_equal'])
        self.assertFalse(full['rank_prefix_order_equal'])

    def test_empty_prefix_is_explicitly_unestimable(self):
        out = audit.prefix_similarity([1,2,3],[3,2,1],1,.15)
        self.assertEqual(out['selected_a'],0)
        self.assertIsNone(out['jaccard'])
        self.assertEqual(out['status'],'NOT_ESTIMABLE_EMPTY_PREFIX')

    def test_train_only_lineage_and_complete_context_are_required(self):
        args = difficulty_fixture()
        result = audit.validate_difficulty(*args, seed=1475, source_lock='lock', input_sha='input', difficulty_sha='difficulty')
        np.testing.assert_array_equal(result,[.2,.2,.8])
        for key,value in [('role','test'),('seed',20261203),('unknown_supervised_rows',1),
                          ('m3net_checkpoint_sha256','wrong'),('context_rows',5)]:
            changed=copy.deepcopy(args);changed[0][key]=value
            with self.assertRaises(ValueError):
                audit.validate_difficulty(*changed,seed=1475,source_lock='lock',input_sha='input',difficulty_sha='difficulty')

    def test_dialogue_bijection_order_knownness_and_nonfinite_rejected(self):
        args=difficulty_fixture()
        for mutate in ('order','duplicate','known','nan'):
            changed=copy.deepcopy(args);rows=changed[0]['dialogues']
            if mutate=='order': rows.reverse()
            if mutate=='duplicate': rows[1]['id']=rows[0]['id']
            if mutate=='known': rows[0]['known']+=1
            if mutate=='nan': rows[0]['difficulty']=float('nan')
            with self.assertRaises(ValueError):
                audit.validate_difficulty(*changed,seed=1475,source_lock='lock',input_sha='input',difficulty_sha='difficulty')

    def test_six_seed_pairs_are_complete_and_public_rows_have_no_ids(self):
        values={s:np.arange(108,dtype=float)+(i/100) for i,s in enumerate(audit.SEEDS)}
        result=audit.curriculum_rows(values)
        self.assertEqual(len(result),75)
        self.assertEqual(sum(r['analysis']=='FULL_DIFFICULTY_RANKING' for r in result),15)
        self.assertEqual({r['epoch'] for r in result if r['analysis']=='CURRICULUM_PREFIX'},{1,20,40,80})
        self.assertTrue(all(not set(r)&{'id','dialogue_id','utterance_id','labels'} for r in result))

    def test_diff_rows_distinguish_missing_and_changed(self):
        rows=audit.diff_rows('source',{1475:{'a':'same','b':'first'},20261203:{'a':'same','b':'second','c':'new'}})
        by={r['field']:r for r in rows}
        self.assertEqual(by['a']['comparison'],'ALL_PRESENT_EQUAL')
        self.assertEqual(by['b']['comparison'],'ALL_PRESENT_DIFFERENT')
        self.assertEqual(by['c']['comparison'],'NOT_PRESENT_IN_ALL_SOURCES')


if __name__=='__main__': unittest.main()
