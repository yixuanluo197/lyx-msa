"""CPU regression tests for the prescribed LR grid, scheduling and restoration."""
import importlib.util
from pathlib import Path
import unittest
import torch

spec = importlib.util.spec_from_file_location('phase26_pilot', Path(__file__).with_name('pilot.py'))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class LRTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(pilot.CANDIDATES)*len(pilot.SEEDS),12)
        self.assertEqual(pilot.EPOCHS,80)
        self.assertEqual(set(pilot.GPU_BY_SEED),set(pilot.SEEDS))
        self.assertEqual(len(set(pilot.GPU_BY_SEED.values())),3)
        with self.assertRaises(ValueError):
            pilot.case_path('/tmp',20261203,'cmerc_control')
        with self.assertRaises(ValueError):
            pilot.case_path('/tmp',20261204,'cmerc_cosine')

    def optimizer(self,strategy):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p],lr=pilot.INITIAL_LR,weight_decay=3e-5)
        cfg = {'lr_strategy':strategy,'T_max':80 if strategy=='cosine' else None,
               'eta_min':1e-6 if strategy=='cosine' else None}
        return p,opt,pilot.make_scheduler(opt,cfg),cfg

    @staticmethod
    def step(p,opt,scheduler):
        opt.zero_grad()
        p.square().sum().backward()
        opt.step()
        if scheduler is not None:
            scheduler.step()

    def test_all_80_cosine_optimizers(self):
        for strategy in ('fixed_2e4','cosine'):
            p,opt,sched,cfg=self.optimizer(strategy)
            for completed in range(80):
                self.assertAlmostEqual(pilot.check_lr(opt,sched,cfg,completed),pilot.expected_lr(strategy,completed),15)
                self.step(p,opt,sched)
            self.assertAlmostEqual(pilot.check_lr(opt,sched,cfg,80),1e-6 if strategy=='cosine' else 2e-4,15)

    def test_exact_scheduler_restore_trajectory(self):
        p,opt,sched,cfg=self.optimizer('cosine')
        for _ in range(37):
            self.step(p,opt,sched)
        import copy
        opt_state = copy.deepcopy(opt.state_dict())
        sch_state = copy.deepcopy(pilot.scheduler_state(sched))
        pp,oo,ss,_=self.optimizer('cosine')
        pp.data.copy_(p.data)
        oo.load_state_dict(opt_state)
        pilot.restore_scheduler(ss,sch_state)
        self.assertEqual(pilot.check_lr(opt,sched,cfg,37),pilot.check_lr(oo,ss,cfg,37))
        for completed in range(37,80):
            self.step(p,opt,sched)
            self.step(pp,oo,ss)
            self.assertEqual(pilot.check_lr(opt,sched,cfg,completed+1),pilot.check_lr(oo,ss,cfg,completed+1))
            self.assertTrue(torch.equal(p,pp))

    def test_wrong_scheduler_epoch_detected(self):
        _,opt,sched,cfg=self.optimizer('cosine')
        with self.assertRaises(ValueError):pilot.check_lr(opt,sched,cfg,1)
        with self.assertRaises(ValueError):pilot.restore_scheduler(sched,None)
