"""1D Convolutional Neural Network (PyTorch) for multi-label 12-lead ECG classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class ResidualConvBlock1D(nn.Module):
    """1D residual block with two convolutions, batch normalization, and optional downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class ECG1DCNN(nn.Module):
    """Multi-label 1D ResNet-style CNN for 12-lead ECG waveforms (default 500 Hz, 5000 samples)."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_channels: int = 32,
        dropout: float = 0.30,
        use_reliability: bool = False,
        reliability_dim: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.dropout_rate = dropout
        self.use_reliability = use_reliability
        self.reliability_dim = reliability_dim

        # Stem reduces 5000-sample 500 Hz waveforms cleanly before residual stages
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = ResidualConvBlock1D(
            base_channels, base_channels, kernel_size=9, stride=1, dropout=dropout * 0.5
        )
        self.stage2 = ResidualConvBlock1D(
            base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=dropout * 0.5
        )
        self.stage3 = ResidualConvBlock1D(
            base_channels * 2, base_channels * 4, kernel_size=5, stride=2, dropout=dropout * 0.5
        )
        self.stage4 = ResidualConvBlock1D(
            base_channels * 4, base_channels * 4, kernel_size=3, stride=2, dropout=dropout * 0.5
        )

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        pooled_dim = base_channels * 4 * 2
        classifier_in_dim = pooled_dim + (reliability_dim if use_reliability else 0)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, base_channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(base_channels * 4, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for ``x`` of shape ``(B, 12, T)`` returning multi-label logits ``(B, C)``."""
        feat = self.stem(x)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)

        pooled_avg = self.avg_pool(feat).squeeze(-1)
        pooled_max = self.max_pool(feat).squeeze(-1)
        embedding = torch.cat([pooled_avg, pooled_max], dim=1)

        if self.use_reliability:
            if reliability is None:
                raise ValueError(
                    "ECG1DCNN was initialized with use_reliability=True, but no real "
                    "reliability tensor was provided to forward()."
                )
            rel_tensor = reliability.view(x.size(0), self.reliability_dim).to(
                dtype=x.dtype, device=x.device
            )
            embedding = torch.cat([embedding, rel_tensor], dim=1)

        return self.classifier(embedding)


def build_cnn_model(**kwargs: Any) -> ECG1DCNN:
    """Factory helper to construct ``ECG1DCNN``."""
    return ECG1DCNN(**kwargs)


def save_cnn_checkpoint(
    model: ECG1DCNN,
    path: Path | str,
    class_names: Sequence[str],
    sampling_rate: float,
    num_samples: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save 1D CNN weights, architecture config, and signal metadata."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_channels": model.in_channels,
            "num_classes": model.num_classes,
            "base_channels": model.base_channels,
            "dropout": model.dropout_rate,
            "use_reliability": model.use_reliability,
            "reliability_dim": model.reliability_dim,
        },
        "class_names": list(class_names),
        "sampling_rate": float(sampling_rate),
        "num_samples": int(num_samples),
        "metadata": metadata or {},
    }
    torch.save(checkpoint, dest)
    return dest


def load_cnn_checkpoint(
    path: Path | str,
    device: Optional[torch.device | str] = None,
) -> Tuple[ECG1DCNN, Dict[str, Any]]:
    """Restore ``ECG1DCNN`` and checkpoint metadata from disk."""
    map_location = device if device is not None else "cpu"
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = ECG1DCNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model.to(device)
    model.eval()
    info = {
        "class_names": checkpoint.get("class_names", []),
        "sampling_rate": checkpoint.get("sampling_rate"),
        "num_samples": checkpoint.get("num_samples"),
        "metadata": checkpoint.get("metadata", {}),
    }
    return model, info
