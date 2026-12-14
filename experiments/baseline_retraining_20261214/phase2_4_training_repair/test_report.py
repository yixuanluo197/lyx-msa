"""Synthetic aggregate-only tests; no model, data archive or GPU is loaded."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('phase2_4_report_for_tests',Path(__file__).with_name('report.py'))
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def metric(value=.7):
    return {'weighted_f1':value,'macro_f1':value-.03,'accuracy':value+.01,'ece':.12,'nll':1.,'brier_multiclass':.5}


def results():
    rows=[]
    for seed_index,seed in enumerate(report.SEEDS):
        for candidate,(model,profile) in report.CANDIDATES.items():
            r={'dataset':'IEMOCAP','seed':seed,'candidate':candidate,'model':model,'profile':profile,
               'epochs_completed':10,'input_sha256':f'input-{seed}',**metric(.7+.01*seed_index)}
            if model=='cmerc':r['weighted_f1']+=.01
            if profile=='gru_native':
                r['weighted_f1']+=[-.01,.02,.01][seed_index];r['ece']-=.01;r['nll']-=.05
            rows.append(r)
    return rows


def validation():
    matrix=[[0]*6 for _ in range(6)]
    for i,n in enumerate((52,68,103,102,149,172)):matrix[i][i]=n
    return {'weighted_f1':1.,'macro_f1':1.,'accuracy':1.,'ece':.05,'nll':.1,'brier':.1,
            'known':646,'canonical_rows':647,'unknown_context_rows':1,'confusion':matrix,'classification_batch_mean':.11,'batches':1}


def rng_rows():
    rows=[]
    for profile in ('control','gru_native'):
        for condition in ('eval_no_grad','eval_with_grad','train_reset_rng','train_continuous_rng'):
            unsupported=profile=='control' and condition=='eval_with_grad'
            rows.append({'dataset':'IEMOCAP','model':'cmerc','seed':20261203,'profile':profile,'condition':condition,
                'status':'unsupported_backend_path' if unsupported else 'measured',
                'max_logit_difference':None if unsupported else 1e-6,'max_loss_difference':None if unsupported else 2e-7,
                'max_gradient_difference':None if unsupported or condition=='eval_no_grad' else 1e-7,
                'max_gru_output_difference':None if unsupported else 0.,'parameters_unchanged':None if unsupported else True,
                'teacher_unchanged':None if unsupported else True})
    return rows


def diagnostic_records(profile):
    rows=[]
    components=('classification','rank','modal_contrast','context_contrast','loss')
    for epoch in range(1,11):
        for component in components:
            names=() if component in ('classification','loss') else (
                ('text','audio','visual','intra','inter') if component=='rank' else ('text','audio','visual') if component=='modal_contrast' else ('intra','inter'))
            views={n:{'eligible':2,'positive':1,'negative':1,'canonical_unknown_eligible':0} for n in names}
            n=2*len(views) if views else 2
            pairs=10
            multiplier=(1 if profile=='rank_mean' else report.REFERENCE_PAIRS)/pairs if profile in ('rank_mean','rank_matched') else 1.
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


class PairedTests(unittest.TestCase):
    def test_same_budget_three_seed_sample_sd_and_signs(self):
        r=results();a=report.paired_summary(r,'cmerc_gru_native','cmerc_control','factor')
        self.assertAlmostEqual(a['weighted_f1_paired_delta_mean'],(.02+.01-.01)/3)
        self.assertAlmostEqual(a['weighted_f1_paired_delta_sd_ddof1'],statistics.stdev([-.01,.02,.01]))
        self.assertEqual(a['weighted_f1_improved_seeds'],2);self.assertEqual(json.loads(a['weighted_f1_dropped_seeds_json']),[20261203])
        self.assertTrue(a['mean_gate_pass']);self.assertFalse(a['all_three_seed_joint_gate_pass'])
        self.assertFalse(a['statistical_significance_claim'])

    def test_wf1_mean_drop_blocks_gate_even_if_calibration_improves(self):
        r=results()
        for row in r:
            if row['candidate']=='cmerc_gru_native':row['weighted_f1']-=.1
        self.assertFalse(report.paired_summary(r,'cmerc_gru_native','cmerc_control','factor')['mean_gate_pass'])

    def test_historical_80_epoch_control_or_different_cohort_rejected(self):
        r=results();next(x for x in r if x['candidate']=='cmerc_control')['epochs_completed']=80
        with self.assertRaisesRegex(ValueError,'budget'):report.paired_summary(r,'cmerc_gru_native','cmerc_control','factor')
        r=results();next(x for x in r if x['candidate']=='cmerc_control')['input_sha256']='different'
        with self.assertRaisesRegex(ValueError,'cohort'):report.paired_summary(r,'cmerc_gru_native','cmerc_control','factor')
        with self.assertRaisesRegex(ValueError,'21 cases'):report.paired_summary(r[:-1],'cmerc_gru_native','cmerc_control','factor')

    def test_tables_keep_rng_probe_single_checkpoint_and_model_pairs(self):
        probe={'sha256':'p','rows':rng_rows()}
        t=report.tables({'results':results()},probe)
        self.assertEqual({k:len(v) for k,v in t.items()},{'RNG_GRU_COMPARISON.csv':4,'RANKING_ABLATION.csv':3,'CURRICULUM_ABLATION.csv':2,'MODEL_PAIRED_COMPARISON.csv':6})
        m3=next(x for x in t['RNG_GRU_COMPARISON.csv'] if x['model']=='m3net')
        self.assertEqual(m3['fixed_checkpoint_probe_scope'],'NOT_PROBED');self.assertEqual(m3['fixed_checkpoint_probe_seed'],'')
        cm=next(x for x in t['RNG_GRU_COMPARISON.csv'] if x['candidate']=='cmerc_control')
        self.assertEqual(cm['fixed_checkpoint_probe_seed'],20261203);self.assertEqual(len(json.loads(cm['fixed_checkpoint_replay_rows_json'])),4)


class CurriculumTests(unittest.TestCase):
    def test_average_tie_ranks_and_saturated_order(self):
        self.assertEqual(report.average_ranks([2.,1.,2.]),[2.5,1.,2.5])
        own=list(reversed(range(108)));common=list(range(108));rows=[];epochs=[]
        for epoch in range(1,11):
            ratio=min(1.,round(.15*epoch,2));order=sorted(common[:int(ratio*108)])
            rows.append(dict(seed=20261203,candidate='cmerc_curriculum_shared',epoch=epoch,train_order_sha256=report.digest(order),train_dialogues=len(order),course_ratio=ratio,shared_curriculum=True))
            epochs.append(dict(epoch=epoch,train_dialogues=len(order),course_ratio=ratio))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'orders.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            self.assertEqual(report.verify_training_orders(p,20261203,'cmerc_curriculum_shared',epochs,own,common),report.sha(p))
            rows[0]['train_order_sha256']=report.digest(list(range(15)))
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'prefix/order'):report.verify_training_orders(p,20261203,'cmerc_curriculum_shared',epochs,own,common)


class DiagnosticTests(unittest.TestCase):
    def audit(self,records,profile):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'diag.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in records))
            return report.audit_diagnostics(p,20261203,'cmerc_'+profile,[{'optimizer_updates':1}]*10,{})

    def test_rank_three_scales_original_sum_and_geometry(self):
        for profile in ('control','rank_mean','rank_matched'):
            rows=self.audit(diagnostic_records(profile),profile)
            self.assertEqual(len(rows),50)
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


class OutputTests(unittest.TestCase):
    def test_rng_unsupported_gradient_is_not_measured_zero(self):
        evidence={'rows':rng_rows(),'test_labels_read':False,'test_forward_runs':0,'per_sample_values_exported':False,'optimizer_steps':0,'all_flags_restored':True}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'rng.json';p.write_text(json.dumps(evidence));self.assertEqual(len(report.read_rng_evidence(p)['rows']),8)
            evidence['rows'][1]['max_gradient_difference']=0.;p.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError,'measured zero'):report.read_rng_evidence(p)

    def test_csv_lf_and_publication_refuses_history_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'csv.csv';report.csv_write(p,[{'a':1}]);self.assertNotIn(b'\r',p.read_bytes())
            root=Path(td);(root/'PER_SEED_METRICS.csv').write_text('old')
            with patch.object(report,'collect',return_value={'results':results()}):
                with self.assertRaisesRegex(ValueError,'Preserve existing'):report.publish('/fake',root)


if __name__=='__main__':unittest.main()
