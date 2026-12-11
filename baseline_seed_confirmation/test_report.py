"""Synthetic CPU checks for paired three-Seed reporting and scoped reuse."""
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from baseline_protocol_repair import report as previous
from baseline_protocol_repair.protocol import jobs

if __package__:
    from . import report
else:
    spec=importlib.util.spec_from_file_location('seed_confirmation_report_under_test',Path(__file__).with_name('report.py'))
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def rows():
    result=[]
    for dataset,objective,model in jobs():
        for index,seed in enumerate(report.SEEDS[dataset]):
            delta = {'legacy':(0.,0.,0.),'weighted_nll':(0.,0.,0.),'ce':(.01,-.005,.015),'focal':(.001,.002,.003)}[objective][index]
            base=.6+.01*index
            result.append(dict(dataset=dataset,objective=objective,model=model,seed=seed,
                status='synthetic',split='validation',weighted_f1=base+delta,macro_f1=.5,accuracy=.65,
                ece=.1-delta,nll=1.-delta,test_labels_read=False,selected_epoch=1,
                epochs_completed=80 if dataset=='IEMOCAP' else 40,optimizer_updates=7,
                canonical_rows=647 if dataset=='IEMOCAP' else 1109,known_rows=646 if dataset=='IEMOCAP' else 1109,
                unknown_context_rows=1 if dataset=='IEMOCAP' else 0,elapsed_seconds=2.,
                source_commit='commit',source_lock_sha256='lock',input_sha256='input',config_sha256='config',
                selection_sha256='selection',checkpoint_sha256='checkpoint'))
    return result


def diagnostics(results):
    result=[]
    for row in results:
        components=('classification','loss') if row['model']=='m3net' else ('classification','loss','rank','modal_contrast','context_contrast')
        for component in components:
            for epoch in range(1,row['epochs_completed']+1):
                batch=1 if epoch%2 else 2
                value=float(epoch)
                d={k:row[k] for k in ('dataset','objective','model','seed')}
                d.update(component=component,epoch=epoch,batches=batch,canonical_unknown_eligible=0,
                    zero_raw_gradient_batches=0,support_definition='synthetic supports',eligibility_unit='utterance',view_support_sums_json='{}')
                for name in ('scale','raw_loss','scaled_loss','raw_gradient_l2','scaled_gradient_l2'):
                    d.update({name+'_mean':value,name+'_min':value-.1,name+'_max':value+.1})
                for name in ('eligible_samples','positive_support','negative_support','real_utterances','supervised_utterances','canonical_unknown_real_utterances'):
                    d[name+'_sum']=batch
                result.append(d)
    return result


class StatisticsTests(unittest.TestCase):
    def test_complete_authorized_grid_and_sample_sd(self):
        r=rows();comparison,stability=report.statistics_tables(r)
        self.assertEqual((len(r),len(comparison),len(stability)),(24,8,8))
        legacy=next(x for x in comparison if (x['dataset'],x['objective'],x['model'])==('MELD','legacy','m3net'))
        self.assertAlmostEqual(legacy['weighted_f1_mean'],.61)
        self.assertAlmostEqual(legacy['weighted_f1_sd_ddof1'],statistics.stdev([.6,.61,.62]))
        self.assertNotEqual(legacy['weighted_f1_sd_ddof1'],statistics.pstdev([.6,.61,.62]))

    def test_majority_is_not_directional_stability(self):
        _,s=report.statistics_tables(rows())
        ce=next(x for x in s if x['dataset']=='MELD' and x['objective']=='ce' and x['model']=='m3net')
        self.assertEqual(ce['weighted_f1_improved_seeds'],2)
        self.assertTrue(ce['weighted_f1_majority_gain_2_of_3'])
        self.assertFalse(ce['weighted_f1_direction_consistent_3_of_3'])
        self.assertEqual(ce['descriptive_conclusion'],'MAJORITY_GAIN_ONLY_NOT_STABLE')
        self.assertFalse(ce['statistical_significance_claim'])
        focal=next(x for x in s if x['dataset']=='MELD' and x['objective']=='focal' and x['model']=='cmerc')
        self.assertTrue(focal['weighted_f1_direction_consistent_3_of_3'])

    def test_paired_metric_directions_and_no_unrepaired_iemocap_claim(self):
        _,s=report.statistics_tables(rows())
        ce=next(x for x in s if x['dataset']=='MELD' and x['objective']=='ce' and x['model']=='m3net')
        self.assertEqual(ce['ece_improved_seeds'],2)
        self.assertEqual(ce['nll_improved_seeds'],2)
        self.assertEqual(ce['ece_improvement_direction'],'lower')
        iem=next(x for x in s if x['dataset']=='IEMOCAP')
        self.assertEqual(iem['reference'],'NO_UNREPAIRED_MATCHED_CONTROL')
        self.assertEqual(iem['weighted_f1_paired_delta_mean'],'')
        self.assertFalse(iem['weighted_f1_direction_consistent_3_of_3'])

    def test_missing_duplicate_wrong_seed_and_test_rejected(self):
        r=rows()
        for changed in (r[:-1],r+[r[0]], [{**x,'seed':999} if i==0 else x for i,x in enumerate(r)],
                        [{**x,'split':'test'} if i==0 else x for i,x in enumerate(r)]):
            with self.assertRaises(ValueError):report.statistics_tables(changed)

    def test_nan_metric_rejected(self):
        r=rows();r[0]['nll']=float('nan')
        with self.assertRaises(ValueError):report.statistics_tables(r)


class ScopedValidationTests(unittest.TestCase):
    def test_scoped_seed_jobs_config_and_restoration(self):
        saved={k:getattr(previous,k) for k in ('SEED','STATUS','configuration','jobs','choose_meld')}
        config=lambda *a:{'seed':1475}
        with report.scoped_previous('IEMOCAP',1475,'new-status',config):
            self.assertEqual(previous.SEED,1475)
            self.assertEqual(previous.STATUS,'new-status')
            self.assertEqual(len(previous.jobs()),2)
            self.assertTrue(all(d=='IEMOCAP' for d,_,_ in previous.jobs()))
            self.assertEqual(previous.configuration('IEMOCAP','m3net','weighted_nll'),{'seed':1475})
            self.assertIn('not_applicable',previous.choose_meld([]))
        self.assertTrue(all(getattr(previous,k) is v for k,v in saved.items()))
        with self.assertRaises(RuntimeError):
            with report.scoped_previous('MELD',67137,'new-status',config):
                self.assertEqual(len(previous.jobs()),6)
                raise RuntimeError('probe')
        self.assertTrue(all(getattr(previous,k) is v for k,v in saved.items()))

    def test_reuses_real_validator_and_enforces_new_seeds(self):
        seen=[]
        def fake(*args,**kwargs):
            seen.append((previous.SEED,previous.STATUS,list(previous.jobs()),kwargs));return {'verified':True}
        with patch.object(previous,'collect',side_effect=fake):
            result=report.collect_dataset('/private','/snapshot','MELD',67137,'new',lambda *a:{})
        self.assertTrue(result['verified']);self.assertEqual(seen[0][0],67137)
        self.assertEqual(len(seen[0][2]),6);self.assertEqual(seen[0][3],{'verify_checkpoints':True})
        with self.assertRaises(ValueError):report.collect_dataset('/p','/s','MELD',1475,'new',lambda *a:{})
        with self.assertRaises(ValueError):report.collect_dataset('/p','/s','IEMOCAP',20261203,'new',lambda *a:{})


class ProvenanceAndOutputTests(unittest.TestCase):
    def reused_fixture(self,root):
        r=[x for x in rows() if x['seed']==20261203]
        p=root/'PILOT_RESULTS.csv';report.csv_write(p,r)
        manifest={'seed':20261203,'test_labels_read':False,'source_lock_sha256':'lock',
                  'private_receipts_sha256':{'cases/fake/selection.json':'receipt'},
                  'public_files_sha256':{'PILOT_RESULTS.csv':report.sha256(p)},
                  'publication_code_sha256':{n:report.sha256(Path(previous.__file__).parent/n) for n in ('report.py','test_report.py')}}
        (root/'SOURCE_HASH_MANIFEST.json').write_text(json.dumps(manifest))
        return {'results':r,'source_lock_sha256':'lock','private_receipts_sha256':manifest['private_receipts_sha256']}

    def test_reused_metrics_and_signed_publication_are_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=self.reused_fixture(p)
            self.assertTrue(report.verify_reused(a,p)['all_reused_metrics_identical'])
            a['results'][0]['weighted_f1']+=.001
            with self.assertRaises(ValueError):report.verify_reused(a,p)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=self.reused_fixture(p)
            with (p/'PILOT_RESULTS.csv').open('a') as f:f.write('\n')
            with self.assertRaisesRegex(ValueError,'Changed Phase 2'):report.verify_reused(a,p)

    def test_reused_source_and_private_receipt_rejected_if_changed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=self.reused_fixture(p);a['source_lock_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'source lock'):report.verify_reused(a,p)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=self.reused_fixture(p);a['private_receipts_sha256']['cases/fake/selection.json']='changed'
            with self.assertRaisesRegex(ValueError,'private receipt'):report.verify_reused(a,p)

    def test_csv_lf_and_no_overlapping_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'out.csv';report.csv_write(p,[{'a':1,'b':'x'}])
            self.assertNotIn(b'\r',p.read_bytes())
            with self.assertRaises(ValueError):report.csv_write(p,[{'a':1},{'b':2}])

    def test_gradient_summaries_are_batch_weighted_and_complete(self):
        r=rows();d=diagnostics(r);s=report.summarize_gradients(d,r)
        self.assertEqual(len(s),84)
        x=next(v for v in s if v['dataset']=='IEMOCAP' and v['model']=='m3net' and v['component']=='classification')
        expected=sum(e*(1 if e%2 else 2) for e in range(1,81))/120
        self.assertAlmostEqual(x['raw_gradient_l2_batch_weighted_mean'],expected)
        self.assertEqual(x['raw_gradient_l2_selected_epoch_batch_mean'],1.)
        self.assertEqual(x['canonical_unknown_eligible'],0)
        with self.assertRaisesRegex(ValueError,'Missing gradient epochs'):report.summarize_gradients(d[1:],r)
        d[0]['canonical_unknown_eligible']=1
        with self.assertRaisesRegex(ValueError,'eligibility'):report.summarize_gradients(d,r)

    def test_publication_manifest_and_no_overwrite(self):
        r=rows();c,s=report.statistics_tables(r)
        value={'results':r,'comparisons':c,'stability':s,'gradients':report.summarize_gradients(diagnostics(r),r),
               'audits':{'fake':{'source_lock_sha256':'lock','source_lock':{'git_commit':'commit','files_sha256':{}},
                       'private_receipts_sha256':{},'difficulty_aggregates':{},'runtime_verification':{}}},
               'reused':{'reused_model_runs':8},'input_manifests':{},'external_module_files_sha256':{}}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(report,'collect_all',return_value=value):
                report.publish('/new','/snapshot','/old','/old-source','/old-reports',root)
                self.assertTrue(all((root/n).exists() for n in report.OUTPUTS))
                checksum=report.read(root/'SHA256_MANIFEST.json')
                self.assertNotIn('SHA256_MANIFEST.json',checksum['public_files_sha256'])
                for name,digest in checksum['public_files_sha256'].items():
                    self.assertEqual(report.sha256(root/name),digest)
                with (root/'PER_SEED_RESULTS.csv').open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),24)
                with self.assertRaisesRegex(ValueError,'Preserve existing'):
                    report.publish('/new','/snapshot','/old','/old-source','/old-reports',root)

    def test_report_exposes_seed_and_test_limits(self):
        r=rows();c,s=report.statistics_tables(r)
        text=report.report_text({'comparisons':c,'stability':s,'gradients':[1]*84})
        self.assertIn('新增16项训练',text)
        self.assertIn('不能估计修复的独立净收益',text)
        self.assertIn('CE未在两个模型上同时满足',text)
        self.assertIn('没有读取Test标签',text)
        self.assertIn('ddof=1',text)
        self.assertIn('2/3仅可称多数',text)


if __name__=='__main__':unittest.main()
