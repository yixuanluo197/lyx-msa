"""Synthetic checks for the independent official Light-ASD adapter."""

from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from . import light_asd


def test_mfcc_matches_official_ava_wrap_and_preserves_gray_pixels():
    speech = pytest.importorskip("python_speech_features")
    audio = (np.sin(np.arange(16000) * 0.04) * 7000).astype(np.int16)
    faces = np.random.default_rng(2).integers(0, 256, (25, 112, 112), dtype=np.uint8)
    original_audio, original_faces = audio.copy(), faces.copy()
    actual, gray = light_asd.prepare_inputs(audio, faces)
    expected = speech.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
    expected = np.pad(expected, ((0, 100 - len(expected)), (0, 0)), mode="wrap")[:100]
    np.testing.assert_array_equal(actual, expected.astype(np.float32))
    np.testing.assert_array_equal(gray, faces.astype(np.float32))
    np.testing.assert_array_equal(audio, original_audio)
    np.testing.assert_array_equal(faces, original_faces)


@pytest.mark.parametrize("audio,faces", [
    (np.zeros(16000, np.float32), np.zeros((25, 112, 112), np.uint8)),
    (np.zeros((16000, 2), np.int16), np.zeros((25, 112, 112), np.uint8)),
    (np.zeros(16000, np.int16), np.zeros((25, 112, 112), np.float32)),
    (np.zeros(16000, np.int16), np.zeros((25, 224, 224), np.uint8)),
    (np.zeros(16000, np.int16), np.zeros((26, 112, 112, 3), np.uint8)),
    (np.zeros(8000, np.int16), np.zeros((25, 112, 112), np.uint8)),
    (np.zeros(0, np.int16), np.zeros((0, 112, 112), np.uint8)),
])
def test_unsupported_amplitude_units_or_misalignment_is_rejected(audio, faces):
    pytest.importorskip("python_speech_features")
    with pytest.raises(ValueError):
        light_asd.prepare_inputs(audio, faces)


def test_generic_model_imports_are_restored_even_on_failure(tmp_path, monkeypatch):
    sentinel = ModuleType("original_cmerc_model")
    monkeypatch.setitem(sys.modules, "model", sentinel)
    with pytest.raises(FileNotFoundError):
        light_asd._load_official_classes(tmp_path)
    assert sys.modules["model"] is sentinel


def test_score_returns_raw_positive_class_logits_and_keeps_eval(monkeypatch):
    torch = pytest.importorskip("torch")

    class Architecture(torch.nn.Module):
        def forward_audio_frontend(self, x):
            assert not torch.is_grad_enabled() and not self.training
            return x

        def forward_visual_frontend(self, x):
            return x

        def forward_audio_visual_backend(self, a, v):
            assert a.shape == (1, 12, 13) and v.shape == (1, 3, 112, 112)
            return torch.ones((3, 128))

    network = torch.nn.Module()
    network.model = Architecture()
    network.lossAV = torch.nn.Module()
    network.lossAV.FC = torch.nn.Linear(128, 2)
    with torch.no_grad():
        network.lossAV.FC.weight.zero_()
        network.lossAV.FC.bias.copy_(torch.tensor([-8., 2.345678]))
    runner = object.__new__(light_asd.Runner)
    runner.network, runner.device = network, torch.device("cpu")
    monkeypatch.setattr(light_asd, "prepare_inputs", lambda *_: (
        np.zeros((12, 13), np.float32), np.zeros((3, 112, 112), np.float32),
    ))
    result = runner.score(None, None)
    np.testing.assert_array_equal(result, np.full(3, np.float32(2.345678)))
    assert not runner.network.training
    assert all(p.grad is None for p in network.parameters())


def test_wrong_official_revision_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(light_asd.subprocess, "check_output", lambda *_args, **_kw: "different\n")
    with pytest.raises(ValueError, match="pinned official commit"):
        light_asd._verify_sources(Path(tmp_path))


def test_visual_chunk_halo_six_preserves_full_context_and_halo_five_fails(monkeypatch):
    torch = pytest.importorskip("torch")

    class RadiusSixVisual(torch.nn.Module):
        """Three temporal kernel-five layers match upstream's maximum radius."""

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([
                torch.nn.Conv1d(1, 1, 5, padding=2, bias=False) for _ in range(3)
            ])
            self.received_lengths = []
            with torch.no_grad():
                for layer in self.layers:
                    layer.weight.fill_(1.)

        def forward_visual_frontend(self, x):
            self.received_lengths.append(x.shape[1])
            # Integer-valued inputs/weights keep this boundary test exact.
            signal = x[:, :, 0, 0].unsqueeze(1)
            for layer in self.layers:
                signal = layer(signal)
            return signal.transpose(1, 2)

    runner = object.__new__(light_asd.Runner)
    runner.device = torch.device("cpu")
    runner.network = torch.nn.Module()
    runner.network.model = RadiusSixVisual()
    runner.network.eval().requires_grad_(False)
    faces = np.random.default_rng(14).integers(0, 8, (103, 112, 112)).astype(np.float32)
    with torch.inference_mode():
        full = runner.network.model.forward_visual_frontend(torch.from_numpy(faces)[None])
        runner.network.model.received_lengths.clear()
        exact = runner._visual(faces)
        assert max(runner.network.model.received_lengths) <= 32 + 2 * 6
        torch.testing.assert_close(exact, full, rtol=0., atol=0.)
        monkeypatch.setattr(light_asd, "VISUAL_HALO_FRAMES", 5)
        insufficient = runner._visual(faces)
    assert torch.max(torch.abs(insufficient - full)).item() > 0.
