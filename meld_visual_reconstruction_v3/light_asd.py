"""Inference adapter for the pinned, AVA-trained official Light-ASD checkpoint.

Callers supply a synchronized 25 FPS face track: mono signed PCM16 at 16 kHz
and already cropped/resized grayscale uint8 faces of shape (T, 112, 112).
The official model performs pixel normalization internally. Scores are the
speaking-class logits used by upstream ``lossAV(..., labels=None)``. They are
neither probabilities nor log-odds differences and have no demo-time rounding.
"""

from hashlib import sha256
import importlib.util
from pathlib import Path
import subprocess
import sys
from threading import RLock
from types import ModuleType

import numpy as np


UPSTREAM_URL = "https://github.com/Junhua-Liao/Light-ASD"
UPSTREAM_COMMIT = "ed38c232de5efe0261dbd68627c0ade7cdfe14eb"
WEIGHT_SHA256 = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
SOURCE_SHA256 = {
    "model/Model.py": "6094bfaab7d5a701e1580ee6ec89c7cfea2baacf62b3ceafff5558f31dd3fc8d",
    "model/Encoder.py": "c4a85b8aa5eaab428f79836c5d9511a01ac45bfeb6dccc75e06c1e9eff25520c",
    "model/Classifier.py": "21fdebc3c08ee3a386111719035f06461b29548b9b900eff3e17e4083f4377f8",
    "loss.py": "155200fa5b19dc2405ff5f46c2028db6d3f111e8a3b04d5161af961ec80599aa",
}
_IMPORT_LOCK = RLock()
VISUAL_CHUNK_FRAMES = 32
VISUAL_HALO_FRAMES = 6


def _verify_sources(repo):
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError("Light-ASD repository is not at the pinned official commit")
    for name, expected in SOURCE_SHA256.items():
        if sha256((repo / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Light-ASD official source SHA-256 mismatch: {name}")


def _load_official_classes(repo):
    """Resolve upstream absolute imports without replacing CMERC's model module."""
    names = ("model", "model.Classifier", "model.Encoder", "model.Model")
    absent = object()

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    # Upstream Model.py imports from the generic package name `model`. Restore
    # every existing binding even if an upstream import fails.
    with _IMPORT_LOCK:
        previous = {name: sys.modules.get(name, absent) for name in names}
        loss_name = "_cmerc_v3_light_asd_loss"
        old_loss = sys.modules.get(loss_name, absent)
        try:
            package = ModuleType("model")
            package.__path__ = [str(repo / "model")]
            sys.modules["model"] = package
            load("model.Classifier", repo / "model/Classifier.py")
            load("model.Encoder", repo / "model/Encoder.py")
            architecture = load("model.Model", repo / "model/Model.py")
            losses = load(loss_name, repo / "loss.py")
            return architecture.ASD_Model, losses.lossAV, losses.lossV
        finally:
            for name, value in (*previous.items(), (loss_name, old_loss)):
                if value is absent:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def prepare_inputs(audio_pcm16k, faces_gray112):
    """Apply official AVA inference MFCC/wrap rules, preserving input pixels."""
    import python_speech_features

    audio, faces = np.asarray(audio_pcm16k), np.asarray(faces_gray112)
    if audio.ndim != 1 or audio.dtype != np.int16 or not len(audio):
        raise ValueError("Expected nonempty mono signed PCM16 sampled at 16000 Hz")
    if (faces.ndim != 3 or faces.shape[1:] != (112, 112)
            or faces.dtype != np.uint8 or not len(faces)):
        raise ValueError("Expected nonempty uint8 grayscale faces [T,112,112] at 25 FPS")
    if abs(len(audio) - len(faces) * 640) > 640:
        raise ValueError("Audio and 25 FPS face track durations differ by more than one frame")
    mfcc = python_speech_features.mfcc(
        audio, 16000, numcep=13, winlen=0.025, winstep=0.010,
    )
    required = len(faces) * 4
    if len(mfcc) < required:
        # This is upstream dataLoader.load_audio(..., audioAug=False), including
        # its wrap padding after MFCC extraction, rather than waveform padding.
        mfcc = np.pad(mfcc, ((0, required - len(mfcc)), (0, 0)), mode="wrap")
    mfcc = np.ascontiguousarray(mfcc[:required], dtype=np.float32)
    if mfcc.shape != (required, 13) or not np.isfinite(mfcc).all():
        raise ValueError("Official Light-ASD MFCC extraction produced invalid features")
    return mfcc, np.ascontiguousarray(faces, dtype=np.float32)


class Runner:
    """Frozen AVA model; bounded visual memory and complete audio/GRU context."""

    def __init__(self, repo_path, weights_path, device="cpu"):
        import torch

        repo, weights = Path(repo_path).resolve(), Path(weights_path).resolve()
        _verify_sources(repo)
        if sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA256:
            raise ValueError("Expected the pinned official AVA checkpoint, not TalkSet weights")
        architecture, av_head, visual_head = _load_official_classes(repo)
        network = torch.nn.Module()
        network.model = architecture()
        network.lossAV = av_head()
        network.lossV = visual_head()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or any(not torch.isfinite(v).all() for v in state.values()):
            raise ValueError("Invalid or nonfinite official Light-ASD state dictionary")
        network.load_state_dict(state, strict=True)
        self.device = torch.device(device)
        self.network = network.to(self.device).eval().requires_grad_(False)

    def _visual(self, faces):
        """Preserve the official visual function with six frames of context.

        Each of the three upstream Visual_Block modules has temporal stride one
        and maximum kernel five, so their combined temporal radius is 2+2+2=6.
        Spatial pooling does not mix frames, BatchNorm uses frozen eval running
        statistics, and the final adaptive max pool reduces only space. A block
        therefore needs six original neighbor frames on either side; trim these
        embeddings before concatenation. Only the actual track ends see padding.

        Official-weight GPU checks at T=250/750/1500/3000 reproduced full-track
        embeddings and final logits bit for bit. Five halo frames failed the
        negative control. The audio encoder and bidirectional GRU remain whole.
        """
        import torch

        total = len(faces)
        blocks = []
        for begin in range(0, total, VISUAL_CHUNK_FRAMES):
            end = min(total, begin + VISUAL_CHUNK_FRAMES)
            left = max(0, begin - VISUAL_HALO_FRAMES)
            right = min(total, end + VISUAL_HALO_FRAMES)
            pixels = torch.from_numpy(faces[left:right]).unsqueeze(0).to(self.device)
            embedding = self.network.model.forward_visual_frontend(pixels)
            # A clone prevents the retained central slice from holding the halo
            # activation storage for every block until the final concatenation.
            blocks.append(embedding[:, begin - left:end - left].clone())
            del pixels, embedding
        return torch.cat(blocks, dim=1)

    def score(self, audio_pcm16k: np.ndarray, faces_gray112: np.ndarray) -> np.ndarray:
        import torch

        audio, visual = prepare_inputs(audio_pcm16k, faces_gray112)
        self.network.eval()
        with torch.inference_mode():
            audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
            audio_embedding = self.network.model.forward_audio_frontend(audio_tensor)
            visual_embedding = self._visual(visual)
            features = self.network.model.forward_audio_visual_backend(audio_embedding, visual_embedding)
            # Exactly the unnormalized positive-class output from official lossAV.
            logits = self.network.lossAV.FC(features)[:, 1].cpu().numpy().copy()
        if logits.shape != (len(visual),) or not np.isfinite(logits).all():
            raise ValueError("Light-ASD returned missing or nonfinite frame scores")
        return logits
