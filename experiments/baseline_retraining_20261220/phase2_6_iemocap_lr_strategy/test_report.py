import json
import tempfile
import unittest
from pathlib import Path

from experiments.baseline_retraining_20261220.phase2_6_iemocap_lr_strategy import report


class ReportTests(unittest.TestCase):
    def test_schedule_boundaries(self):
        self.assertEqual(report.lr_at('fixed_1e4',0),1e-4)
        self.assertEqual(report.lr_at('fixed_2e4',80),2e-4)
        self.assertEqual(report.lr_at('cosine',0),2e-4)
        self.assertEqual(report.lr_at('cosine',80),1e-6)
        self.assertAlmostEqual(report.lr_at('cosine',40),(2e-4+1e-6)/2)
        self.assertGreater(report.lr_at('cosine',79),1e-6)

    def test_schedule_receipt_detects_off_by_one(self):
        rows=[{'epoch':e,'lr':report.lr_at('cosine',e-1),
               'next_lr':report.lr_at('cosine',e)} for e in range(1,81)]
        report.verify_lr(rows,'cosine')
        rows[0]['lr']=rows[0]['next_lr']
        with self.assertRaisesRegex(ValueError,'Actual LR'):
            report.verify_lr(rows,'cosine')

    def test_schedule_rejects_incomplete_curve(self):
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            report.verify_lr([{'epoch':1,'lr':2e-4,'next_lr':2e-4}],'fixed_2e4')

    def test_configuration_rejects_other_factor_changes(self):
        old={'dataset':'IEMOCAP','lr':1e-4,'dropout':.5,'status':'old','model':'cmerc','epochs':80}
        new={**old,'lr':2e-4,'status':'VALIDATION_ONLY_LR_STRATEGY','lr_strategy':'cosine',
             'eta_min':1e-6,'T_max':80}
        report.compare_new_config(new,old,'cmerc','cosine')
        with self.assertRaisesRegex(ValueError,'outside LR'):
            report.compare_new_config({**new,'dropout':.2},old,'cmerc','cosine')

    def test_historical_missing_brier_preserved_in_epoch_curve(self):
        epoch={'epoch':1,'train':{'loss':1.,'classification':1.},
               'validation':{'classification_batch_mean':.9},
               **{k:1 for k in ('train_dialogues','train_utterances','train_supervised','course_ratio',
                                 'optimizer_updates','epoch_seconds','peak_gpu_bytes','peak_gpu_reserved_bytes')}}
        metrics={k:.5 for k in report.METRICS}
        row=report.epoch_row(20261203,'m3net_control',epoch,{**metrics,'brier_multiclass':''},False,True)
        self.assertEqual(row['brier_multiclass'],'')
        self.assertEqual(row['brier_evidence'],'unavailable_historical_epoch')
        self.assertEqual(row['lr'],1e-4)
        self.assertEqual(row['next_lr'],1e-4)
        self.assertEqual(row['validation_classification_batch_mean'],.9)
        self.assertEqual(row['nll'],.5)
        row=report.epoch_row(20261203,'m3net_control',epoch,metrics,True,True)
        self.assertEqual(row['brier_evidence'],'historical_checkpoint_only')

    def test_order_signature_mismatch_rejected(self):
        expected=report.digest(list(range(108)))
        epochs=[{'epoch':e,'train_dialogues':108,'course_ratio':1.} for e in range(1,81)]
        rows=[{**e,'seed':20261203,'candidate':'m3net_cosine','shared_curriculum':False,
               'train_order_sha256':expected} for e in epochs]
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'orders.jsonl'
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            reference={'m3net_expected_order_sha256_by_epoch':[expected]*80}
            report.verify_orders(p,20261203,'m3net_cosine',epochs,reference)
            rows[34]['train_order_sha256']='bad'
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'order differs'):
                report.verify_orders(p,20261203,'m3net_cosine',epochs,reference)

    def test_comparison_uses_same_seed_and_signed_direction(self):
        rows=[]
        for seed in report.SEEDS:
            for i,candidate in enumerate(report.PROFILES):
                value=.4+i*.05
                row={'seed':seed,'candidate':candidate,'epochs_completed':80,
                     'selected_epoch':50,'input_sha256':'same','late_wf1_minus_best':-.01}
                row.update({k:value for k in report.METRICS})
                row.update({k:value for k in report.LATE_METRICS})
                if candidate=='m3net_control':row['late_epochs_71_80_brier_multiclass_mean']=''
                rows.append(row)
        pairs,summaries=report.comparisons(rows)
        self.assertEqual(len(pairs),30)
        self.assertEqual(len(summaries),10)
        first=summaries[0]
        self.assertGreater(first['weighted_f1_delta_mean'],0)
        self.assertEqual(first['weighted_f1_improved_seeds'],3)
        self.assertEqual(first['ece_worse_seeds'],3)
        self.assertEqual(first['late_epochs_71_80_brier_multiclass_mean_measured_seeds'],0)
        self.assertEqual(first['late_epochs_71_80_brier_multiclass_mean_delta_mean'],'')
        rows[0]['input_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'cohort'):
            report.comparisons(rows)

    def test_delta_does_not_impute_missing(self):
        self.assertEqual(report.delta(.25,''),'')
        self.assertEqual(report.delta('',.25),'')
        self.assertAlmostEqual(report.delta(.5,.3),.2)


if __name__=='__main__':unittest.main()
