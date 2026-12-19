"""CPU tests for pilot routing, metrics and nonintrusive geometry hooks."""
import importlib.util
from pathlib import Path
import random
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch

spec = importlib.util.spec_from_file_location('phase2_5_pilot',Path(__file__).with_name('pilot.py'))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class PilotTests(unittest.TestCase):
    def test_exact_job_matrix(self):
        self.assertEqual(len(pilot.CANDIDATES)*len(pilot.SEEDS),6)
        self.assertEqual(sum(v[0]=='m3net' for v in pilot.CANDIDATES.values()),0)
        self.assertEqual(sum(v[0]=='cmerc' for v in pilot.CANDIDATES.values()),2)
        self.assertEqual(pilot.EPOCHS,80)
        with self.assertRaises(ValueError):
            pilot.paths(20261204)
        with self.assertRaises(ValueError):
            pilot.case_path('/tmp',20261203,'MELD')

    def test_multiclass_brier_keeps_unknown_context_out(self):
        probabilities = np.array([[.8,.2],[.99,.01],[.25,.75]])
        labels = np.array([0,-1,1])
        self.assertAlmostEqual(pilot.brier(np.log(probabilities),labels,labels>=0),(.08+.125)/2)
        with self.assertRaises(ValueError):
            pilot.brier(np.log(probabilities),labels,np.ones(3,dtype=bool))

    def test_source_paths_distinguish_original_snapshots(self):
        self.assertIn('r2/execution_source',str(pilot.paths(20261203)[0]))
        self.assertIn('iemocap/execution_source',str(pilot.paths(20261205)[0]))

    def test_single_gradient_query_per_term_and_effective_rank(self):
        import baseline_protocol_repair.objectives as objectives
        model = torch.nn.Linear(2,1,bias=False)
        value = model.weight.square().sum()
        raw = {'classification':value,'rank':value*2,'modal_contrast':value*3,'context_contrast':value*4}
        weights = {'classification':1.,'rank':.005,'modal_contrast':.05,'context_contrast':.05,'loss':1.}
        raw['loss'] = sum(raw[n]*weights[n] for n in raw)
        supports = {'weights':weights,'views':{'t':{'eligible':4}}}
        def rng():
            return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':None}
        def diag(terms, model, supports):
            return [{'component':name,'raw_loss':float(v.detach()),'raw_gradient_l2':objectives._gradient_norm(v,tuple(model.parameters()))[0]} for name,v in terms.items()]
        class Adapter:
            def build_model(self,*args):return model
        names=('SEED','STATUS','configuration','validate','validation_replay','ranked_train','require_all_smokes','order_for_training')
        r=types.SimpleNamespace(**{name:None for name in names},
            training_terms=lambda *a,**k:(raw,supports), gradient_diagnostics=diag,
            rng_state=rng, MatchedAvailabilityAdapter=Adapter)
        before_build=Adapter.build_model
        before_norm=objectives._gradient_norm
        original_grad=torch.autograd.grad
        calls=[]
        def observed(*args,**kwargs):
            calls.append(1)
            return original_grad(*args,**kwargs)
        with patch.object(torch.autograd,'grad',observed):
            with pilot.execution(r,20261203,'cmerc_rank_mean',{},pilot.load_factors(),Path('/tmp'),{},Path('/tmp')):
                terms,supports=r.training_terms()
                rows=r.gradient_diagnostics(terms,model,supports)
                self.assertEqual(len(calls),5)
                self.assertAlmostEqual(float(terms['rank']),float(raw['rank'])/4)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                total=next(x for x in rows if x['component']=='loss')
                self.assertLess(total['total_vector_decomposition_relative_residual'],1e-6)
                terms['loss'].backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertIs(objectives._gradient_norm,before_norm)
        self.assertIs(Adapter.build_model,before_build)


if __name__=='__main__':unittest.main()
