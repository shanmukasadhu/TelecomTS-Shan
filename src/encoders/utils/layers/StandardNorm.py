"""
StandardNorm module for TimeFilter encoder
Provides a simple Normalize class using RevIN (Reversible Instance Normalization)
"""
import torch
import torch.nn as nn


class Normalize(nn.Module):
    """
    Normalization wrapper for TimeFilter using RevIN
    """
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        super(Normalize, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        self.mean = None
        self.stdev = None

    def forward(self, x, mode: str):
        """
        Args:
            x: Input tensor [B, T, C]
            mode: 'norm' for normalization, 'denorm' for denormalization
        Returns:
            Normalized or denormalized tensor
        """
        if mode == 'norm':
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'norm' or 'denorm'")

    def _normalize(self, x):
        # Compute statistics over time dimension
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

        x = (x - self.mean) / self.stdev

        if self.affine:
            x = x * self.affine_weight.view(1, 1, -1)
            x = x + self.affine_bias.view(1, 1, -1)

        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias.view(1, 1, -1)
            x = x / (self.affine_weight.view(1, 1, -1) + self.eps * self.eps)

        x = x * self.stdev
        x = x + self.mean

        return x
