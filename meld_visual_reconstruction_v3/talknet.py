"""Frozen official AVA TalkNet inference on already aligned 25-FPS face tracks.

Upstream: TaoRuijie/TalkNet-ASD, MIT, commit 6d6821479af485e251c4991487e40573b42181b4.
The upstream files remain unmodified in a private checkout. This adapter loads
only inference modules, never the training wrapper or the TalkSet demo runner.
"""

from hashlib import sha256
import importlib.util
from pathlib import Path
import subprocess
import sys
import threading
import types

import numpy as np


COMMIT = '6d6821479af485e251c4991487e40573b42181b4'
WEIGHTS_SHA256 = 'a83d7e88c46633ebd06025337512a7d78edd8ebb8981b148b702c02de767a4e0'
SOURCE_SHA256 = {
    'model/talkNetModel.py': 'df788d96833f67178821f31abdb789fd3aa2a5144fd258d5437c7fbc43a69611',
    'model/audioEncoder.py': 'd4334100ba4e3921dc2011eb56e4d0eb1fd8b69cce16235cb14c47a05d89c6c3',
    'model/visualEncoder.py': '5a33ee41194666eeccb48590f72ea1e59b52f40e19dca31390dd7b67d9f22d15',
    'model/attentionLayer.py': '5c0451f2dfd5a52c086ba3e5957d57987962ea979ccfae42360be2b2668aeaa7',
    'loss.py': '9824ebff5c9b318de2ac73164e2ead78bb858408113a5b1ae2a923416af278b0',
}
_IMPORT_LOCK = threading.RLock()


def _digest(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify_sources(repo_path, weights_path):
    """Reject changed inference sources or any checkpoint except the official AVA file."""
    repo_path, weights_path = Path(repo_path).resolve(), Path(weights_path).resolve()
    try:
        revision = subprocess.check_output(['git', '-C', str(repo_path), 'rev-parse', 'HEAD'],
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError('Expected the pinned official TalkNet Git checkout') from exc
    if revision != COMMIT:
        raise ValueError('TalkNet source commit differs from the pinned official version')
    for name, expected in SOURCE_SHA256.items():
        if _digest(repo_path / name) != expected:
            raise ValueError(f'TalkNet inference source SHA-256 differs: {name}')
    if _digest(weights_path) != WEIGHTS_SHA256:
        raise ValueError('Expected the pinned official AVA checkpoint, not TalkSet or other weights')
    return {'repository': 'https://github.com/TaoRuijie/TalkNet-ASD', 'commit': revision,
            'source_sha256': dict(SOURCE_SHA256), 'weights_sha256': WEIGHTS_SHA256,
            'weights_training_source': 'AVA training set, as stated by the official FAQ'}


def _official_model_class(repo_path):
    """Temporarily resolve upstream's absolute `model.*` imports, then restore callers.

    CMERC also has a top-level `model` module. No sys.path change or permanently
    installed alias is needed, and no upstream file is rewritten.
    """
    with _IMPORT_LOCK:
        saved = {name: module for name, module in list(sys.modules.items())
                 if name == 'model' or name.startswith('model.')}
        for name in saved:
            del sys.modules[name]
        package = types.ModuleType('model')
        package.__path__ = [str(Path(repo_path) / 'model')]
        package.__package__ = 'model'
        sys.modules['model'] = package
        try:
            spec = importlib.util.spec_from_file_location('model.talkNetModel', Path(repo_path) / 'model/talkNetModel.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module.talkNetModel
        finally:
            for name in list(sys.modules):
                if name == 'model' or name.startswith('model.'):
                    del sys.modules[name]
            sys.modules.update(saved)


def pcm16(audio):
    """Accept mono PCM16, or normalized floating PCM explicitly converted to PCM16.

    The official loader reads int16 WAV samples; MFCC's energy coefficient must
    retain that amplitude convention. Floating arrays must be in [-1,1].
    """
    audio = np.asarray(audio)
    if audio.ndim != 1 or not audio.size:
        raise ValueError('Expected nonempty mono 16-kHz audio')
    if audio.dtype == np.int16:
        return np.ascontiguousarray(audio)
    if audio.dtype.kind == 'f' and np.isfinite(audio).all() and np.max(np.abs(audio)) <= 1.:
        return np.ascontiguousarray(np.clip(np.rint(audio * 32768.), -32768, 32767).astype(np.int16))
    raise ValueError('Audio must be PCM int16 or finite normalized floating samples in [-1,1]')


def validate_inputs(audio, faces):
    audio, faces = pcm16(audio), np.asarray(faces)
    if faces.dtype != np.uint8 or faces.ndim != 3 or faces.shape[1:] != (112, 112) or not len(faces):
        raise ValueError('Expected a nonempty 25-FPS uint8 grayscale track [T,112,112] in pixel range 0..255')
    if abs(len(audio) - len(faces) * 640) > 640:
        raise ValueError('16-kHz audio and 25 FPS video durations differ by more than one video frame')
    return audio, np.ascontiguousarray(faces)


def audio_features(audio, frames, *, mfcc=None):
    """Use official AVA loader MFCC and its wrap/crop alignment to exactly 4T steps."""
    if mfcc is None:
        from python_speech_features import mfcc
    values = np.asarray(mfcc(pcm16(audio), samplerate=16000, numcep=13, winlen=.025, winstep=.010))
    if values.ndim != 2 or values.shape[1] != 13 or not len(values) or not np.isfinite(values).all():
        raise ValueError('MFCC extraction did not produce finite 13-dimensional frames')
    wanted = int(frames) * 4
    if len(values) < wanted:
        values = np.pad(values, ((0, wanted - len(values)), (0, 0)), mode='wrap')
    return np.ascontiguousarray(values[:wanted], dtype=np.float32)


class Runner:
    """Inference-only AVA TalkNet. Inputs must already share start time and 25-FPS clock.

    Faces are already cropped and resized grayscale 112x112, without external
    pixel normalization. The caller must freeze and record its crop geometry
    separately (the AVA loader and raw-video demo have different crop paths).
    score() returns raw speaking-class FC logits, rather than probabilities,
    log-odds, the TalkSet demo's duration ensemble, rounding or smoothing.
    """
    def __init__(self, repo_path, weights_path, device='cpu'):
        self.provenance = verify_sources(repo_path, weights_path)
        import torch
        self.torch, self.device = torch, torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('TalkNet supports the verified CPU/CUDA inference paths only')
        model_type = _official_model_class(Path(repo_path).resolve())
        self.model = model_type()
        state = torch.load(str(weights_path), map_location='cpu', weights_only=True)
        wanted = {'model.' + name for name in self.model.state_dict()}
        expected_heads = {f'loss{branch}.FC.{kind}' for branch in ('AV', 'A', 'V') for kind in ('weight', 'bias')}
        if set(state) != wanted | expected_heads:
            raise ValueError('Official AVA checkpoint has unexpected or missing state keys')
        self.model.load_state_dict({name[6:]: value for name, value in state.items() if name.startswith('model.')}, strict=True)
        self.head = torch.nn.Linear(256, 2)
        self.head.load_state_dict({name: state['lossAV.FC.' + name] for name in ('weight', 'bias')}, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.head.to(self.device).eval().requires_grad_(False)
        # Only the frontend has a temporal radius of two. The TCN, global layer
        # normalization and attention always retain the complete track context.
        self.frontend_batch_frames = 32
        self.provenance.update(device=str(self.device), output='lossAV.FC(features)[:,1], raw speaking logit',
                               frontend_chunk_frames=self.frontend_batch_frames, frontend_halo_frames=2,
                               temporal_backend='full track, no temporal chunking', training=False)

    def _visual(self, faces):
        torch, model = self.torch, self.model
        count = len(faces)
        values = []
        for begin in range(0, count, self.frontend_batch_frames):
            end = min(begin + self.frontend_batch_frames, count)
            left, right = max(0, begin - 2), min(count, end + 2)
            x = torch.from_numpy(faces[left:right].astype(np.float32)).to(self.device)
            x = (x.reshape(-1, 1, 1, 112, 112) / 255 - .4161) / .1688
            features = model.visualFrontend(x).reshape(right - left, 512)
            values.append(features[begin - left:end - left])
        x = torch.cat(values, dim=0).reshape(1, count, 512).transpose(1, 2)
        x = model.visualTCN(x)
        return model.visualConv1D(x).transpose(1, 2)

    def score(self, audio_pcm16k, faces_gray112):
        audio, faces = validate_inputs(audio_pcm16k, faces_gray112)
        torch = self.torch
        with torch.inference_mode():
            audio_tensor = torch.from_numpy(audio_features(audio, len(faces))).unsqueeze(0).to(self.device)
            ae = self.model.forward_audio_frontend(audio_tensor)
            ve = self._visual(faces)
            ae, ve = self.model.forward_cross_attention(ae, ve)
            features = self.model.forward_audio_visual_backend(ae, ve)
            logits = self.head(features)[:, 1].detach().cpu().numpy().copy()
        if logits.shape != (len(faces),) or not np.isfinite(logits).all():
            raise ValueError('TalkNet produced missing or nonfinite frame logits')
        return logits
