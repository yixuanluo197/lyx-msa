"""Synthetic-only tests; no real dataset, checkpoint, model or Test access."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from baseline_protocol_repair import report as previous
from baseline_protocol_repair import protocol as phase2
from baseline_seed_visual_extension import report
from downstream_v2.metrics import evaluate


def fixture_predictions():
    y = np.asarray([0, -1, 1, 2], dtype=np.int64)
    p = np.asarray([[.7,.1,.05,.05,.05,.05], [.1,.2,.3,.1,.2,.1],
                    [.05,.6,.1,.1,.1,.05], [.15,.1,.5,.1,.1,.05]], dtype=np.float64)
    lp = np.log(p)
    keys = [('d','u0'),('d','u1'),('e','u0'),('e','u1')]
    canonical = {'keys': keys, 'labels': y, 'known': y >= 0}
    result = evaluate(y,p,dataset='IEMOCAP',label_mask=y>=0,log_probabilities=lp)
    c,cal = result['classification'],result['calibration']
    selected = {'weighted_f1':c['weighted_f1']/100,'macro_f1':c['macro_f1']/100,
                'accuracy':c['accuracy']/100,'ece':cal['ece']/100,'nll':cal['nll'],
                'confusion':c['confusion_matrix'],'known':c['labeled_rows']}
    return lp, y>=0, keys, canonical, selected


def rows():
    result=[]
    for index,seed in enumerate(report.SEEDS):
        for model in ('m3net','cmerc'):
            value=.5+.01*index+(.01 if model=='cmerc' else 0)
            result.append({'seed':seed,'model':model,
                **{m:value for m in report.METRICS}})
    return result


class ReportTests(unittest.TestCase):
    def test_multiclass_brier_is_sum_not_class_mean_or_binary(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        out=report.audit_prediction_arrays(lp,known,keys,canonical,selected)
        expected=np.square(np.exp(lp[known])-np.eye(6)[canonical['labels'][known]]).sum(1).mean()
        self.assertAlmostEqual(out['brier_multiclass'],expected,places=14)
        self.assertNotAlmostEqual(out['brier_multiclass'],expected/6,places=8)
        self.assertEqual(out['known_rows'],3)

    def test_unknown_context_retained_but_excluded_from_brier(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        a=report.audit_prediction_arrays(lp,known,keys,canonical,selected)
        lp[1]=np.log(np.asarray([.00001,.99995,.00001,.00001,.00001,.00001]))
        b=report.audit_prediction_arrays(lp,known,keys,canonical,selected)
        self.assertEqual(a,b)
        self.assertEqual(a['canonical_rows'],4)

    def test_duplicate_missing_and_wrong_order_prediction_keys_rejected(self):
        args=fixture_predictions()
        for keys in ([('d','u0')]*4,list(reversed(args[2])),args[2][:-1]+[('other','u')]):
            with self.assertRaisesRegex(ValueError,'key|traversal'):
                report.audit_prediction_arrays(args[0],args[1],keys,*args[3:])

    def test_unknown_mask_cannot_be_promoted(self):
        lp,known,keys,canonical,selected=fixture_predictions();known[1]=True
        with self.assertRaisesRegex(ValueError,'mask'):
            report.audit_prediction_arrays(lp,known,keys,canonical,selected)

    def test_classification_replay_is_exact(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        for name in ('weighted_f1','macro_f1','accuracy'):
            changed={**selected,name:selected[name]+1e-14}
            with self.assertRaisesRegex(ValueError,'exact classification'):
                report.audit_prediction_arrays(lp,known,keys,canonical,changed)

    def test_only_continuous_replay_has_fixed_absolute_tolerance(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        report.audit_prediction_arrays(lp,known,keys,canonical,{**selected,'nll':selected['nll']+5e-7})
        with self.assertRaisesRegex(ValueError,'continuous'):
            report.audit_prediction_arrays(lp,known,keys,canonical,{**selected,'ece':selected['ece']+2e-6})

    def test_confusion_and_known_counts_are_exact(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        with self.assertRaisesRegex(ValueError,'confusion/count'):
            report.audit_prediction_arrays(lp,known,keys,canonical,{**selected,'known':4})

    def test_invalid_probabilities_are_rejected(self):
        args=fixture_predictions();bad=args[0].copy();bad[0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'log probabilities'):
            report.audit_prediction_arrays(bad,*args[1:])
        bad=args[0].copy();bad[0]-=1
        with self.assertRaisesRegex(ValueError,'normalized'):
            report.audit_prediction_arrays(bad,*args[1:])

    def test_signed_canonical_role_rejects_test_before_io(self):
        with self.assertRaisesRegex(ValueError,'not addressable'):
            report.canonical_metadata('/nonexistent','test')

    def test_existing_validation_cache_read_and_hash_no_label_export(self):
        lp,known,keys,canonical,selected=fixture_predictions()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'validation_predictions.npz'
            np.savez(p,log_probabilities=lp,known=known,dialogue_id=np.asarray([x[0] for x in keys]),utterance_id=np.asarray([x[1] for x in keys]))
            value,proof=report.audit_prediction_cache(p,canonical,selected)
            self.assertEqual(len(proof['sha256']),64)
            self.assertNotIn('labels',proof)
            self.assertFalse(proof['historically_separately_signed'])
            self.assertEqual(proof['new_forward_runs'],0)
            with self.assertRaisesRegex(ValueError,'Only saved Validation'):
                report.audit_prediction_cache(Path(tmp)/'test_predictions.npz',canonical,selected)

    def test_mean_sample_sd_and_median_use_all_six(self):
        data=rows();summary,paired,loso=report.summarize(data)
        a=summary[0]
        self.assertEqual(a['seed_count'],6)
        self.assertAlmostEqual(a['weighted_f1_mean'],.525)
        self.assertAlmostEqual(a['weighted_f1_median'],.525)
        self.assertAlmostEqual(a['weighted_f1_sd_ddof1'],np.std([.5,.51,.52,.53,.54,.55],ddof=1))
        self.assertEqual((len(summary),len(paired),len(loso)),(2,6,42))

    def test_incomplete_or_duplicate_seed_cannot_be_dropped_silently(self):
        data=rows()
        for bad in (data[:-1],data[:-1]+[data[0]]):
            with self.assertRaisesRegex(ValueError,'twelve'):
                report.summarize(bad)

    def test_metric_direction_in_paired_comparison(self):
        _,paired,_=report.summarize(rows())
        self.assertTrue(paired[0]['weighted_f1_CMERC_better'])
        self.assertFalse(paired[0]['ece_CMERC_better'])
        self.assertFalse(paired[0]['brier_multiclass_CMERC_better'])

    def test_loso_is_sensitivity_and_primary_retains_20261203(self):
        data=rows();original=copy.deepcopy(data)
        next(x for x in data if x['seed']==20261203 and x['model']=='cmerc')['ece']=.9
        _,_,lo=report.summarize(data)
        full=next(x for x in lo if x['metric']=='ece' and x['analysis_role']=='PRIMARY')
        omitted=next(x for x in lo if x['metric']=='ece' and x['omitted_seed']==20261203)
        self.assertEqual(full['seed_count'],6);self.assertEqual(omitted['seed_count'],5)
        self.assertEqual(omitted['analysis_role'],'SENSITIVITY_ONLY_NOT_EXCLUSION')
        self.assertEqual(len(data),len(original))
        self.assertTrue(all(not x['statistical_significance_claim'] for x in lo))

    def test_reused_publication_binds_original_metrics_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=[]
            for model in ('m3net','cmerc'):
                data.append({'dataset':'IEMOCAP','seed':20261203,'model':model,
                    **{n:.5 for n in ('weighted_f1','macro_f1','accuracy','ece','nll')},
                    **{n:1 for n in ('selected_epoch','epochs_completed','optimizer_updates','canonical_rows','known_rows','unknown_context_rows')},
                    **{n:'signed' for n in ('source_commit','source_lock_sha256','input_sha256','config_sha256','selection_sha256','checkpoint_sha256')}})
            with (root/'PILOT_RESULTS.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
            manifest={'public_files_sha256':{'PILOT_RESULTS.csv':report.sha256(root/'PILOT_RESULTS.csv')},
                'publication_code_sha256':{},'source_lock_sha256':'signed',
                'private_receipts_sha256':{'selection.json':'original'}}
            (root/'SOURCE_HASH_MANIFEST.json').write_text(json.dumps(manifest))
            audit={'source_lock_sha256':'signed','private_receipts_sha256':{'selection.json':'original'},'results':data}
            proof=report.verify_reused_publication(20261203,audit,root,root)
            self.assertTrue(proof['all_original_metrics_identical'])
            changed=copy.deepcopy(audit);changed['results'][0]['weighted_f1']+=1e-14
            with self.assertRaisesRegex(ValueError,'metric changed'):
                report.verify_reused_publication(20261203,changed,root,root)
            changed=copy.deepcopy(audit);changed['private_receipts_sha256']['selection.json']='mutated'
            with self.assertRaisesRegex(ValueError,'receipt differs'):
                report.verify_reused_publication(20261203,changed,root,root)
            (root/'PILOT_RESULTS.csv').write_text('mutated')
            with self.assertRaisesRegex(ValueError,'Published history changed'):
                report.verify_reused_publication(20261203,audit,root,root)

    def test_scoped_validator_restores_all_globals_after_failure(self):
        names=('SEED','STATUS','configuration','jobs','choose_meld')
        saved={k:getattr(previous,k) for k in names}
        with self.assertRaises(RuntimeError):
            with report.scoped_validator(20261205,'synthetic',phase2.configuration):
                self.assertEqual(previous.SEED,20261205)
                self.assertEqual(len(previous.jobs()),2)
                raise RuntimeError('synthetic')
        self.assertTrue(all(getattr(previous,k) is v for k,v in saved.items()))

if __name__=='__main__':unittest.main()
