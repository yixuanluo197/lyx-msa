"""Optional real-checkpoint equivalence checks; inputs are synthetic, never MELD."""

import os
import sys
import types
import unittest

import numpy as np


@unittest.skipUnless(os.environ.get("LIGHT_ASD_REPO") and os.environ.get("LIGHT_ASD_WEIGHTS"),
                     "Set official Light-ASD source/checkpoint paths")
class OfficialLightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .light_asd import Runner
        torch.set_num_threads(1)
        cls.torch = torch
        cls.runner = Runner(os.environ["LIGHT_ASD_REPO"], os.environ["LIGHT_ASD_WEIGHTS"])
        rng = np.random.default_rng(618033)
        cls.audio = rng.integers(-2000, 2000, 65 * 640, dtype=np.int16)
        cls.faces = rng.integers(0, 256, (65, 112, 112), dtype=np.uint8)

    def test_chunked_logits_equal_unchunked_official_pipeline(self):
        from .light_asd import prepare_inputs
        r, t = self.runner, self.torch
        actual = r.score(self.audio, self.faces)
        audio, faces = prepare_inputs(self.audio, self.faces)
        with t.inference_mode():
            ae = r.network.model.forward_audio_frontend(t.from_numpy(audio)[None])
            ve = r.network.model.forward_visual_frontend(t.from_numpy(faces)[None])
            out = r.network.model.forward_audio_visual_backend(ae, ve)
            expected = r.network.lossAV.FC(out)[:, 1].numpy()
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
        self.assertEqual(actual.shape, (65,))

    def test_short_track_frozen_and_repeatable(self):
        r, t = self.runner, self.torch
        before = {name: value.clone() for name, value in r.network.state_dict().items()}
        first = r.score(self.audio[:640], self.faces[:1])
        np.testing.assert_array_equal(first, r.score(self.audio[:640], self.faces[:1]))
        self.assertEqual(first.shape, (1,))
        self.assertTrue(np.isfinite(first).all())
        self.assertFalse(r.network.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in r.network.parameters()))
        self.assertTrue(all(t.equal(before[k], value) for k, value in r.network.state_dict().items()))

    def test_dual_model_namespace_does_not_mutate_light_network(self):
        if not (os.environ.get("TALKNET_REPO") and os.environ.get("TALKNET_WEIGHTS")):
            self.skipTest("Set official TalkNet source/checkpoint paths too")
        from .talknet import Runner
        missing = object()
        saved = sys.modules.get("model", missing)
        sentinel = types.ModuleType("existing_cmerc_model")
        before = self.runner.score(self.audio[:7 * 640], self.faces[:7])
        try:
            sys.modules["model"] = sentinel
            talk = Runner(os.environ["TALKNET_REPO"], os.environ["TALKNET_WEIGHTS"])
            self.assertIs(sys.modules["model"], sentinel)
            talk.score(self.audio[:7 * 640], self.faces[:7])
            np.testing.assert_array_equal(before, self.runner.score(self.audio[:7 * 640], self.faces[:7]))
            self.assertIs(sys.modules["model"], sentinel)
        finally:
            if saved is missing:
                sys.modules.pop("model", None)
            else:
                sys.modules["model"] = saved


if __name__ == "__main__":
    unittest.main()
