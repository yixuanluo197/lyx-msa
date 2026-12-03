import math
import unittest

import numpy as np

from downstream_v2.metrics import VIEWS, evaluate


class DownstreamMetricsTest(unittest.TestCase):
    def fixture(self):
        labels = np.array([0, 1, -1])
        full = np.array([[.7, .1, .05, .05, .05, .05], [.8, .1, .025, .025, .025, .025],
                         [np.nan] * 6])
        removed = {view: full.copy() for view in VIEWS}
        removed["text"][0] = [.9, .02, .02, .02, .02, .02]
        removed["text"][1] = [.65, .25, .025, .025, .025, .025]
        return labels, full, removed

    def test_probability_and_log_cel_and_binary_semantics(self):
        labels, full, removed = self.fixture()
        metrics = evaluate(labels, full, dataset="IEMOCAP", n_bins=10,
                           label_mask=np.array([True, True, False]), removed_probabilities=removed)
        summary, cal = metrics["classification"], metrics["calibration"]
        self.assertEqual(summary["labeled_rows"], 2)
        self.assertEqual(summary["excluded_rows"], 1)
        self.assertEqual(summary["accuracy"], 50)
        self.assertEqual(summary["confusion_matrix"][1][0], 1)
        self.assertAlmostEqual(summary["classwise"][0]["precision"], 50)
        self.assertAlmostEqual(cal["cel"]["total"], .35)
        self.assertEqual(cal["cel"]["by_removal"]["visual"], 0.)
        self.assertAlmostEqual(cal["cel_reference_logp"]["total"], math.log(.9/.7) + math.log(.25/.1))
        self.assertAlmostEqual(cal["ece"], 55)
        self.assertAlmostEqual(cal["mce"], 80)
        self.assertAlmostEqual(cal["rmse_correctness"], 100 * math.sqrt(.365))
        self.assertAlmostEqual(cal["auroc_correctness"], 0)
        self.assertAlmostEqual(cal["auprc_correctness"], 50)
        self.assertAlmostEqual(cal["nll"], -math.log(.07)/2)
        self.assertAlmostEqual(cal["brier_multiclass"], .78125)
        self.assertAlmostEqual(cal["brier_correctness"], .365)

    def test_known_mask_and_fixed_removal_contract(self):
        labels, full, removed = self.fixture()
        del removed["inter_context"]
        with self.assertRaisesRegex(ValueError, "five|requires"):
            evaluate(labels, full, dataset="IEMOCAP", removed_probabilities=removed)
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluate(labels, full, dataset="IEMOCAP", label_mask=np.ones(3, dtype=bool))

    def test_auc_without_negative_and_log_loss_underflow(self):
        p = [[1., 0., 0., 0., 0., 0.]]
        cal = evaluate([0], p, dataset="IEMOCAP")["calibration"]
        self.assertIsNone(cal["auroc_correctness"])
        self.assertIsNone(cal["auprc_correctness"])
        recorded = evaluate([1], p, dataset="IEMOCAP",
                            log_probabilities=[[0., -900., -900., -900., -900., -900.]])
        self.assertEqual(recorded["calibration"]["nll"], 900)
        self.assertFalse(recorded["calibration"]["nll_infinite"])


if __name__ == "__main__":
    unittest.main()
