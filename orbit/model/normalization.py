"""Normalization layers (LayerNorm and RMSNorm) implemented with PyTorch tensor ops."""

from __future__ import annotations

import torch
import torch.nn as nn


class ORBITLayerNorm(nn.Module):
    """Layer Normalization implemented directly over the last hidden dimension."""

    def __init__(self, d_model: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        mean = x_f32.mean(dim=-1, keepdim=True)
        var = ((x_f32 - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (x_f32 - mean) * torch.rsqrt(var + self.eps)
        out = normed.to(x.dtype) * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms_inv = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms_inv).to(x.dtype) * self.weight


def build_norm(kind: str, d_model: int, eps: float = 1e-5, bias: bool = True) -> nn.Module:
    kind_norm = kind.lower()
    if kind_norm == "layernorm":
        return ORBITLayerNorm(d_model=d_model, eps=eps, bias=bias)
    if kind_norm == "rmsnorm":
        return RMSNorm(d_model=d_model, eps=eps)
    raise ValueError(f"Unsupported normalization kind: {kind!r}")
