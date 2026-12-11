"""TalkNet contracts; real official-weight tests are explicit, offline opt-ins."""

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock

import numpy as np

from .talknet import Runner, audio_features, pcm16, validate_inputs, verify_sources


class InputTests(unittest.TestCase):
    def test_pcm_int16_unchanged_and_normalized_float_has_explicit_scale(self):
        raw = np.array([-32768, -1, 0, 32767], dtype=np.int16)
        np.testing.assert_array_equal(pcm16(raw), raw)
        np.testing.assert_array_equal(pcm16(np.array([-1., 0., 1.])), [-32768, 0, 32767])
        for invalid in (np.empty(0), np.zeros((2, 2)), np.array([np.nan]), np.array([2.]), np.array([1], dtype=np.int32)):
            with self.assertRaises(ValueError):
                pcm16(invalid)

    def test_pixel_and_timebase_contract_fails_before_inference(self):
        faces = np.zeros((25, 112, 112), dtype=np.uint8)
        validate_inputs(np.zeros(16000, dtype=np.int16), faces)
        for invalid in (faces.astype(np.float32), faces[:, :100], np.empty((0, 112, 112), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                validate_inputs(np.zeros(16000, dtype=np.int16), invalid)
        with self.assertRaisesRegex(ValueError, "25 FPS"):
            validate_inputs(np.zeros(1000, dtype=np.int16), faces)

    def test_mfcc_defaults_and_official_wrap_padding_to_four_frames_per_face(self):
        raw = np.arange(16000, dtype=np.int16)
        mfcc = Mock(return_value=np.arange(99 * 13).reshape(99, 13))
        values = audio_features(raw, 25, mfcc=mfcc)
        self.assertEqual(values.shape, (100, 13))
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(values[-1], values[0])
        args, kwargs = mfcc.call_args
        np.testing.assert_array_equal(args[0], raw)
        self.assertEqual(kwargs, dict(samplerate=16000, numcep=13, winlen=.025, winstep=.010))

    def test_mfcc_cropping_is_exact_and_does_not_resample_or_change_scale(self):
        mfcc = Mock(return_value=np.arange(105 * 13).reshape(105, 13))
        values = audio_features(np.zeros(16000, dtype=np.int16), 25, mfcc=mfcc)
        self.assertEqual(values.shape, (100, 13))
        self.assertEqual(values[-1, -1], 100 * 13 - 1)

    def test_missing_or_modified_official_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises((OSError, ValueError)):
                verify_sources(Path(folder), Path(folder) / 'missing.model')


@unittest.skipUnless(os.environ.get('TALKNET_REPO') and os.environ.get('TALKNET_WEIGHTS'),
                     'Set local official TalkNet source/weight paths to run real inference')
class OfficialWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.runner = Runner(os.environ['TALKNET_REPO'], os.environ['TALKNET_WEIGHTS'], device='cpu')
        rng = np.random.default_rng(104729)
        cls.audio = rng.integers(-1200, 1200, 37 * 640, dtype=np.int16)
        cls.faces = rng.integers(0, 256, (37, 112, 112), dtype=np.uint8)

    def test_score_matches_official_full_track_pipeline_without_softmax(self):
        t, r = self.torch, self.runner
        actual = r.score(self.audio, self.faces)
        with t.inference_mode():
            a = t.from_numpy(audio_features(self.audio, 37)).unsqueeze(0)
            v = t.from_numpy(self.faces.astype(np.float32)).unsqueeze(0)
            ae = r.model.forward_audio_frontend(a)
            ve = r.model.forward_visual_frontend(v)
            ae, ve = r.model.forward_cross_attention(ae, ve)
            result = r.model.forward_audio_visual_backend(ae, ve)
            expected = r.head(result)[:, 1].numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
        self.assertEqual(actual.shape, (37,))
        self.assertTrue(np.isfinite(actual).all())

    def test_eval_is_deterministic_frozen_and_handles_short_tracks(self):
        r = self.runner
        before = {name: value.clone() for name, value in r.model.state_dict().items()}
        first = r.score(self.audio, self.faces)
        np.testing.assert_array_equal(first, r.score(self.audio, self.faces))
        self.assertFalse(r.model.training)
        self.assertTrue(all(not p.requires_grad for p in r.model.parameters()))
        self.assertTrue(all(self.torch.equal(before[k], v) for k, v in r.model.state_dict().items()))
        one = r.score(self.audio[:640], self.faces[:1])
        self.assertEqual(one.shape, (1,))
        self.assertTrue(np.isfinite(one).all())

    def test_source_import_restores_existing_model_namespace(self):
        from .talknet import _official_model_class
        missing = object()
        saved = sys.modules.get('model', missing)
        sentinel = types.ModuleType('model')
        try:
            sys.modules['model'] = sentinel
            model_type = _official_model_class(Path(os.environ['TALKNET_REPO']))
            self.assertIs(sys.modules['model'], sentinel)
            self.assertEqual(model_type.__name__, 'talkNetModel')
        finally:
            if saved is missing:
                sys.modules.pop('model', None)
            else:
                sys.modules['model'] = saved


if __name__ == '__main__':
    unittest.main()
