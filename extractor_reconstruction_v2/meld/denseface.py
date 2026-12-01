"""MELD DenseFace candidate following the public MMIN inference graph."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PreActivationConv(nn.Module):
    def __init__(self, input_channels, output_channels, kernel):
        super().__init__()
        self.norm = nn.BatchNorm2d(input_channels, eps=1e-3, momentum=0.001)
        self.conv = nn.Conv2d(input_channels, output_channels, kernel, padding=kernel // 2, bias=False)

    def forward(self, value):
        return self.conv(F.relu(self.norm(value)))


class DenseLayer(nn.Module):
    def __init__(self, input_channels, growth_rate):
        super().__init__()
        self.bottleneck = PreActivationConv(input_channels, 4 * growth_rate, 1)
        self.composite = PreActivationConv(4 * growth_rate, growth_rate, 3)

    def forward(self, value):
        return torch.cat((value, self.composite(self.bottleneck(value))), dim=1)


class DenseFace(nn.Module):
    """BC100, k=12, 3×16 bottlenecks, with a native 342-dimensional embedding."""

    growth_rate = 12
    depth = 100
    block_count = 3
    block_size = 16
    output_dim = 342
    class_count = 8

    def __init__(self):
        super().__init__()
        channels = 2 * self.growth_rate
        self.stem = nn.Conv2d(1, channels, 3, stride=2, padding=0, bias=False)
        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for block_index in range(self.block_count):
            layers = []
            for _ in range(self.block_size):
                layers.append(DenseLayer(channels, self.growth_rate))
                channels += self.growth_rate
            self.blocks.append(nn.Sequential(*layers))
            if block_index < self.block_count - 1:
                self.transitions.append(PreActivationConv(channels, channels // 2, 1))
                channels //= 2
        assert channels == self.output_dim
        self.final_norm = nn.BatchNorm2d(channels, eps=1e-3, momentum=0.001)
        self.head = nn.Linear(channels, self.class_count)

    def embedding(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 64, 64):
            raise ValueError("DenseFace expects N×1×64×64 grayscale inputs")
        # TensorFlow SAME uses one total pad pixel for 64 → 32, on the bottom/right.
        value = self.stem(F.pad(images, (0, 1, 0, 1)))
        for block_index, block in enumerate(self.blocks):
            value = block(value)
            if block_index < len(self.transitions):
                value = F.avg_pool2d(self.transitions[block_index](value), 2, stride=2)
        return F.relu(self.final_norm(value)).mean(dim=(2, 3))

    def forward(self, images):
        return self.head(self.embedding(images))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npz_state(model, path):
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    with Path(path).open("xb") as stream:
        np.savez(stream, **arrays)


def load_npz_state(model, path, expected_sha256):
    if sha256_file(path) != expected_sha256:
        raise ValueError("DenseFace checkpoint SHA-256 differs from the declared checksum")
    template = model.state_dict()
    loaded = {}
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(template):
            raise ValueError("DenseFace checkpoint tensor names do not match the model")
        for name, tensor in template.items():
            data = arrays[name]
            if data.shape != tuple(tensor.shape) or data.dtype != tensor.numpy().dtype:
                raise ValueError(f"Incompatible shape or dtype for {name}")
            if not np.isfinite(data).all():
                raise ValueError(f"Non-finite checkpoint tensor {name}")
            if name.endswith("running_var") and np.any(data < 0):
                raise ValueError(f"Negative BN variance in checkpoint tensor {name}")
            loaded[name] = torch.from_numpy(data.copy())
    model.load_state_dict(loaded, strict=True)
    return model.eval().requires_grad_(False)
