"""Synthetic aggregate-only tests; no model, data archive or GPU is loaded."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('phase2_5_report_for_tests',Path(__file__).with_name('report.py'))
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def validation():
    matrix=[[0]*6 for _ in range(6)]
    for i,n in enumerate((52,68,103,102,149,172)):matrix[i][i]=n
    return {'weighted_f1':1.,'macro_f1':1.,'accuracy':1.,'ece':.05,'nll':.1,'brier':.1,
            'known':646,'canonical_rows':647,'unknown_context_rows':1,'confusion':matrix,'classification_batch_mean':.11,'batches':1}


def diagnostic_records(profile):
    rows=[]
    components=('classification','rank','modal_contrast','context_contrast','loss')
    for epoch in range(1,report.EPOCHS+1):
        for component in components:
            names=() if component in ('classification','loss') else (
                ('text','audio','visual','intra','inter') if component=='rank' else ('text','audio','visual') if component=='modal_contrast' else ('intra','inter'))
            views={n:{'eligible':2,'positive':1,'negative':1,'canonical_unknown_eligible':0} for n in names}
            n=2*len(views) if views else 2
            pairs=10
            multiplier=1/pairs if profile=='rank_mean' else 1.
            rank=component=='rank';scale={'rank':.005,'modal_contrast':.05,'context_contrast':.05}.get(component,1.)
            raw=10*multiplier if rank else 1.;grad=20*multiplier if rank else 2.
            row={'dataset':'IEMOCAP','model':'cmerc','objective':'weighted_nll','seed':20261203,'phase':'train','status':report.STATUS,
                'epoch':epoch,'batch':1,'component':component,'loss_finite':True,'gradient_finite':True,'gradient_domain':'all_trainable_model_parameters',
                'raw_loss':raw,'scale':scale,'scaled_loss':raw*scale,'raw_gradient_l2':grad,'scaled_gradient_l2':grad*scale,
                'eligible_samples':n,'positive_support':n//2,'negative_support':n//2,'real_utterances':3,'supervised_utterances':2,
                'canonical_unknown_real_utterances':1,'trainable_parameter_tensors':3,'gradient_parameter_tensors':2,
                'unused_parameter_tensors':1,'gradient_parameter_values':30,'view_support':views,'rank_eligible_pairs':pairs,
                'rank_multiplier':multiplier,'original_raw_rank_loss':10.,'original_raw_rank_gradient_l2':20. if rank else None,
                'rng_unchanged_by_gradient_queries':True,'eligibility_unit':'utterance_view' if names else 'utterance',
                'support_definition':'synthetic'}
            if component=='loss':row.update(total_gradient_l2_float64=2.,cosine_classification__rank=.8,rank_signed_total_projection_share=.5)
            rows.append(row)
    return rows


class ValidationTests(unittest.TestCase):
    def test_brier_and_classification_confusion_units(self):
        v=validation();m=report.normalize_validation(v)
        self.assertEqual(m['weighted_f1'],1.);self.assertEqual(m['brier_multiclass'],.1)
        v['brier_multiclass']=.2
        with self.assertRaisesRegex(ValueError,'Conflicting'):report.normalize_validation(v)
        v=validation();v['weighted_f1']=.99
        with self.assertRaisesRegex(ValueError,'confusion'):report.normalize_validation(v)
        v=validation();v['known']=647
        with self.assertRaisesRegex(ValueError,'denominator'):report.normalize_validation(v)

    def test_nonfinite_or_scaled_calibration_metric_rejected(self):
        for name,bad in (('ece',13.),('brier',2.1),('nll',float('nan'))):
            v=validation();v[name]=bad
            with self.assertRaises(ValueError):report.normalize_validation(v)

    def test_brier_replay_certificate_matches_epoch(self):
        v=validation();after={**v,'brier':v['brier']+1e-8}
        approximate={'ece','nll','classification_batch_mean'}
        certificate={'absolute_tolerance':1e-6,'relative_tolerance':0,'metric_absolute_deltas':{k:0. for k in approximate},
                     'max_absolute_metric_delta':0.,'exact_fields':sorted(set(v)-approximate-{'brier'}),'brier_absolute_delta':abs(v['brier']-after['brier'])}
        receipt={'selected_validation':after,'validation_replay_verified':True,'validation_replay':certificate}
        report.check_replay(receipt,v)
        certificate['brier_absolute_delta']=0.
        with self.assertRaisesRegex(ValueError,'Brier replay'):report.check_replay(receipt,v)


class DiagnosticTests(unittest.TestCase):
    def audit(self,records,profile):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'diag.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in records))
            return report.audit_diagnostics(p,20261203,'cmerc_'+profile,[{'optimizer_updates':1}]*report.EPOCHS,{})

    def test_rank_three_scales_original_sum_and_geometry(self):
        for profile in ('control','rank_mean'):
            rows=self.audit(diagnostic_records(profile),profile)
            self.assertEqual(len(rows),400)
            rank=next(x for x in rows if x['component']=='rank')
            self.assertEqual(rank['derived_original_sum_rank_gradient_per_eligible_pair_mean'],2.)
            total=next(x for x in rows if x['component']=='loss')
            self.assertEqual(total['cosine_classification__rank_mean'],.8)
            self.assertTrue(total['rng_unchanged_by_gradient_queries'])
            for name in ('cosine_classification__rank','cosine_classification__modal_contrast',
                         'cosine_classification__context_contrast','cosine_rank__modal_contrast',
                         'cosine_rank__context_contrast','cosine_modal_contrast__context_contrast',
                         'classification_signed_total_projection_share','rank_signed_total_projection_share',
                         'modal_contrast_signed_total_projection_share','context_contrast_signed_total_projection_share'):
                self.assertIn(name+'_mean',total)
                self.assertIn(name+'_defined_batch_components',total)
            self.assertEqual(total['cosine_classification__modal_contrast_defined_batch_components'],0)
            self.assertEqual(total['cosine_classification__modal_contrast_mean'],'')

    def test_unknown_supervision_wrong_denominator_and_rng_change_rejected(self):
        for mutate in ('unknown','denominator','rng','coefficient','duplicate'):
            rows=diagnostic_records('rank_mean')
            rank=next(x for x in rows if x['component']=='rank')
            if mutate=='unknown':rank['view_support']['text']['canonical_unknown_eligible']=1
            elif mutate=='denominator':rank['rank_eligible_pairs']=9
            elif mutate=='rng':rank['rng_unchanged_by_gradient_queries']=False
            elif mutate=='coefficient':rank['scale']=.006
            else:rows.append(rows[0])
            with self.assertRaises(ValueError):self.audit(rows,'rank_mean')




def results():
    rows=[]
    for seed in report.SEEDS:
        for candidate in report.PROFILES:
            metric={'weighted_f1':.7,'macro_f1':.69,'accuracy':.72,'ece':.12,'nll':1.,'brier_multiclass':.5}
            if candidate=='cmerc_rank_mean':
                metric.update(weighted_f1=.71,ece=.1,nll=.95)
            rows.append({'seed':seed,'candidate':candidate,'epochs_completed':80,'selected_epoch':50,
                         'input_sha256':f'input-{seed}',**metric})
    return rows


class ComparisonTests(unittest.TestCase):
    def test_same_budget_and_stable_calibration(self):
        pairs,summaries=report.comparisons(results())
        self.assertEqual(len(pairs),9)
        self.assertEqual(len(summaries),3)
        self.assertTrue(all(report.gates(summaries).values()))
        self.assertAlmostEqual(summaries[0]['weighted_f1_paired_delta_mean'],.01)
        self.assertAlmostEqual(summaries[0]['weighted_f1_paired_delta_sd_ddof1'],0.)
        self.assertEqual(summaries[0]['ece_improved_seeds'],3)

    def test_mean_alone_does_not_pass_seed_gate(self):
        rows=results()
        altered=[r for r in rows if r['candidate']=='cmerc_rank_mean']
        altered[0]['ece']=.01
        altered[1]['ece']=.13
        altered[2]['ece']=.13
        criteria=report.gates(report.comparisons(rows)[1])
        self.assertTrue(criteria['ECE15 均值低于原始 CMERC'])
        self.assertFalse(criteria['至少 2/3 Seed 的 ECE15 低于原始 CMERC'])

    def test_m3net_nll_and_f1_controls(self):
        rows=results()
        for row in rows:
            if row['candidate']=='m3net_frozen':row['nll']=.9
            if row['candidate']=='cmerc_rank_mean':row['weighted_f1']=.69
        criteria=report.gates(report.comparisons(rows)[1])
        self.assertFalse(criteria['W-F1 均值不低于原始 CMERC'])
        self.assertFalse(criteria['NLL 均值不高于同 Seed M³Net'])
        self.assertTrue(criteria['NLL 均值不高于原始 CMERC'])

    def test_mismatched_budget_data_or_seed_grid_rejected(self):
        rows=results();rows[0]['epochs_completed']=10
        with self.assertRaisesRegex(ValueError,'budget'):report.comparisons(rows)
        rows=results();rows[0]['input_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'cohort'):report.comparisons(rows)
        with self.assertRaisesRegex(ValueError,'nine-case'):report.comparisons(results()[:-1])

    def test_historical_missing_brier_not_filled_with_zero(self):
        v=validation();del v['brier']
        self.assertEqual(report.normalize_historical(v)['brier_multiclass'],'')
        self.assertEqual(report.normalize_historical(v)['weighted_f1'],1.)

    def test_earliest_maximum_and_complete_epoch_grid(self):
        epochs=[{'epoch':e,'validation':validation()} for e in range(1,81)]
        values=report.epoch_values(epochs)
        self.assertEqual(max(range(80),key=lambda i:values[i]['weighted_f1']),0)
        with self.assertRaisesRegex(ValueError,'80-epoch'):report.epoch_values(epochs[:-1])


class OutputTests(unittest.TestCase):
    def test_csv_lf_and_publication_refuses_history_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'csv.csv';report.csv_write(p,[{'a':1}]);self.assertNotIn(b'\r',p.read_bytes())
            root=Path(td);(root/'PER_SEED_METRICS.csv').write_text('old')
            with self.assertRaisesRegex(ValueError,'Preserve existing'):report.publish('/fake',root)


if __name__=='__main__':unittest.main()
