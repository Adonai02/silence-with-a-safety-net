"""M1: FCN (Wang et al. 2017, as benchmarked on VTaC).  M2: FCN embedding + SQI vector (hybrid)."""
from __future__ import annotations

import torch
from torch import nn


class FCN(nn.Module):
    def __init__(self, in_ch: int = 8, dropout: float = 0.3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(in_ch, 128, 8, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 5, padding="same"), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 128, 3, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, 1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).mean(dim=-1)

    def forward(self, x: torch.Tensor, sqi: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.drop(self.embed(x))).squeeze(-1)


class FCNSQI(nn.Module):
    def __init__(self, n_sqi: int, in_ch: int = 8, dropout: float = 0.3):
        super().__init__()
        self.fcn = FCN(in_ch, dropout)
        self.head = nn.Sequential(
            nn.Linear(128 + n_sqi, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, sqi: torch.Tensor | None = None) -> torch.Tensor:
        z = self.fcn.embed(x)
        return self.head(torch.cat([z, sqi], dim=1)).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
