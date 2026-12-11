import unittest
from pathlib import Path
from .protocol import configuration, jobs, choose_meld
from .launch import tasks_for_stage, dependencies, receipt_path

class ProtocolTests(unittest.TestCase):
    def test_scope_and_budgets(self):
        self.assertEqual(len(jobs()), 8)
        for d,o,m in jobs():
            c=configuration(d,m,o)
            self.assertEqual((c['lr'],c['weight_decay'],c['batch_size'],c['seed']), (1e-4,3e-5,16,20261203))
            self.assertEqual(c['epochs'],80 if d=='IEMOCAP' else 40)
            self.assertFalse(c['test_labels_read'])
        with self.assertRaises(ValueError):configuration('Test','m3net','ce')
    def test_dependency_dag_matches_teacher(self):
        tasks=tasks_for_stage('pilot'); self.assertEqual(len(tasks),12)
        finished=set()
        for task in tasks:
            self.assertTrue(set(dependencies(task)) <= finished)
            finished.add(task)
        self.assertEqual(len(tasks_for_stage('smoke')),8)
        self.assertEqual(receipt_path(Path('/private'),'difficulty','MELD','ce','m3net'),Path('/private/cases/MELD/ce/difficulty.json'))
    def test_shared_loss_selection_requires_all_and_only_wf1(self):
        rows=[dict(dataset='MELD',objective=o,model=m,weighted_f1=.5,nll=999) for o in ('legacy','ce','focal') for m in ('m3net','cmerc')]
        self.assertEqual(choose_meld(rows)['objective'],'ce')
        rows[-1]['weighted_f1']=.6
        self.assertEqual(choose_meld(rows)['objective'],'focal')
        with self.assertRaises(ValueError):choose_meld(rows[:-1])

if __name__=='__main__':unittest.main()
