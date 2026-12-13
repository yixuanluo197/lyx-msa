"""CPU proofs for full-coordinate geometry and nonintrusive autograd queries."""
import importlib.util
from pathlib import Path
import unittest
import torch

spec = importlib.util.spec_from_file_location('gradient_geometry', Path(__file__).with_name('geometry.py'))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class GeometryTests(unittest.TestCase):
    def test_decomposition_and_cancellation(self):
        raw = {n: torch.tensor([1., 0.], dtype=torch.float64) for n in g.COMPONENTS}
        raw['rank'] = torch.tensor([-1., 0.], dtype=torch.float64)
        raw['loss'] = sum(raw.values())
        weights = {n: 1. for n in g.COMPONENTS}
        result = g.geometry(raw, weights, 4)
        self.assertEqual(result['cosine_classification__rank'], -1.)
        self.assertEqual(result['total_vector_decomposition_residual_l2'], 0.)
        self.assertEqual(result['squared_norm_decomposition_absolute_residual'], 0.)
        self.assertEqual(result['rank_raw_gradient_l2_per_eligible_pair'], .25)
        self.assertAlmostEqual(sum(result[n+'_signed_total_projection_share'] for n in g.COMPONENTS), 1.)

    def test_zero_has_no_fabricated_cosine_or_normalization(self):
        raw = {n: torch.zeros(2, dtype=torch.float64) for n in (*g.COMPONENTS, 'loss')}
        result = g.geometry(raw, {n: 1. for n in g.COMPONENTS}, 0)
        self.assertIsNone(result['cosine_classification__rank'])
        self.assertIsNone(result['rank_raw_gradient_l2_per_eligible_pair'])
        self.assertIsNone(result['classification_signed_total_projection_share'])
        self.assertEqual(result['rank_normalization_status'], 'undefined_zero_eligible_pairs')

    def test_unused_coordinates_and_queries_do_not_change_backward(self):
        a = torch.nn.Parameter(torch.tensor([2., 3.]))
        unused = torch.nn.Parameter(torch.ones(3))
        terms = {'classification': a.square().sum(), 'rank': a.sum(),
                 'modal_contrast': a.sum() * 0, 'context_contrast': a.sum() * 0}
        terms['loss'] = sum(terms.values())
        rng = torch.get_rng_state().clone()
        vectors = g.vectors(terms, (a, unused))
        self.assertEqual(vectors['loss'].numel(), 5)
        self.assertTrue(torch.equal(vectors['loss'][-3:], torch.zeros(3, dtype=torch.float64)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIsNone(a.grad)
        self.assertIsNone(unused.grad)
        terms['loss'].backward()
        self.assertTrue(torch.equal(a.grad, torch.tensor([5., 7.])))
        self.assertIsNone(unused.grad)

    def test_seed_allowlist(self):
        with self.assertRaises(ValueError):
            g.source_paths(20261204)
        self.assertIn('r2/execution_source', str(g.source_paths(20261203)[0]))


if __name__ == '__main__':
    unittest.main()
