"""Custom from-scratch CNN for 6-dot Braille cell recognition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class BrailleCNNConfig:
    """Configurable hyperparameters for BrailleCellCNN."""

    in_channels: int = 1
    channels: tuple[int, ...] = (32, 64, 128, 128)
    pool_flags: tuple[bool, ...] = (True, True, True, False)
    spatial_pool_grid: tuple[int, int] = (3, 2)  # Aligns with 3 dot rows x 2 dot cols
    hidden_dim: int = 128
    dropout: float = 0.25
    num_dots: int = 6

    def __post_init__(self) -> None:
        if self.in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if not self.channels or any(c <= 0 for c in self.channels):
            raise ValueError("channels must be non-empty positive integers.")
        if len(self.pool_flags) != len(self.channels):
            raise ValueError("pool_flags length must match channels length.")
        gh, gw = self.spatial_pool_grid
        if gh <= 0 or gw <= 0:
            raise ValueError("spatial_pool_grid must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.num_dots != 6:
            raise ValueError("num_dots must be 6 for standard 6-dot Braille cells.")


class BrailleCellCNN(nn.Module):
    """Lightweight custom CNN trained from random initialization for 6-dot Braille."""

    def __init__(self, config: BrailleCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or BrailleCNNConfig()

        layers: list[nn.Module] = []
        in_ch = self.config.in_channels
        for out_ch, do_pool in zip(self.config.channels, self.config.pool_flags):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            if do_pool:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.spatial_pool = nn.AdaptiveAvgPool2d(self.config.spatial_pool_grid)

        flat_dim = in_ch * self.config.spatial_pool_grid[0] * self.config.spatial_pool_grid[1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, self.config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.hidden_dim, self.config.num_dots),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B, 6) for BCEWithLogitsLoss."""
        feat = self.features(x)
        pooled = self.spatial_pool(feat)
        return self.classifier(pooled)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return six independent sigmoid probabilities of shape (B, 6)."""
        return torch.sigmoid(self.forward(x))
