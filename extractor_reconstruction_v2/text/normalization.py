"""Reference implementation of the downstream four-layer text fusion."""

import torch
from torch import nn
from torch.nn import functional as F


class FourLayerFusion(nn.Module):
    def __init__(self, strategy):
        super().__init__()
        self.strategy = strategy
        if strategy == "LN":
            self.norms = nn.ModuleList(nn.LayerNorm(1024) for _ in range(4))
        elif strategy == "BN":
            self.norms = nn.ModuleList(nn.BatchNorm1d(1024) for _ in range(4))
        elif strategy not in {"LN2", "none"}:
            raise ValueError(f"Unsupported downstream normalization {strategy!r}")

    def forward(self, layers):
        if len(layers) != 4 or layers[0].ndim != 3 or layers[0].shape[-1] != 1024:
            raise ValueError("Expected four matching [time,batch,1024] BOS tensors")
        steps, batch, width = layers[0].shape
        if any(layer.shape != layers[0].shape for layer in layers):
            raise ValueError("Text layer shapes differ")

        if self.strategy in {"LN", "BN"}:
            layers = [
                norm(layer.transpose(0, 1).reshape(-1, width)).reshape(batch, steps, width).transpose(0, 1)
                for layer, norm in zip(layers, self.norms)
            ]
        elif self.strategy == "LN2":
            layers = [F.layer_norm(layer.transpose(0, 1), (steps, width)).transpose(0, 1) for layer in layers]
        last, penultimate, third, fourth = layers
        return (last + penultimate + third + fourth) / 4
