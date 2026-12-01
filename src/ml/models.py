import torch
import torch.nn as nn


class DilatedResBlock1D(nn.Module):
    """Остаточный блок 1D-свёртки с расширением (dilated convolution) для большого поля восприятия."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class RoadDilatedCNN(nn.Module):
    """
    Одномерная свёрточная сеть с расширяющимися свёртками.
    Вход: (B, 2, L) -> каналы [ускорение a(x), нормированная скорость V].
    Выходы:
      - zr_pred: (B, L) восстановленный профиль дороги, м
      - cls_logit: (B,) логит наличия ямы глубже 3 см
      - mask_logit: (B, L) пространственные логиты расположения глубокой ямы
    """

    def __init__(self, in_channels: int = 2, hidden_channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock1D(hidden_channels, dilation=1),
            DilatedResBlock1D(hidden_channels, dilation=2),
            DilatedResBlock1D(hidden_channels, dilation=4),
            DilatedResBlock1D(hidden_channels, dilation=8),
            DilatedResBlock1D(hidden_channels, dilation=16),
        )
        self.reg_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.mask_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.blocks(self.stem(x))
        zr_pred = self.reg_head(feat).squeeze(1)
        mask_logit = self.mask_head(feat).squeeze(1)

        # Глобальный пулинг (среднее + максимум по длине участка) для классификации наличия ямы
        feat_mean = feat.mean(dim=-1)
        feat_max = feat.max(dim=-1).values
        cls_logit = self.cls_head(torch.cat([feat_mean, feat_max], dim=-1)).squeeze(-1)
        return zr_pred, cls_logit, mask_logit


class RoadGRU(nn.Module):
    """
    Двунаправленная рекуррентная сеть (BiGRU) для восстановления профиля и детекции ям.
    """

    def __init__(self, in_channels: int = 2, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        out_dim = hidden_size * 2
        self.reg_head = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.mask_head = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(out_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, C, L) -> (B, L, C)
        seq = x.transpose(1, 2)
        out, _ = self.gru(seq)  # (B, L, 2*H)

        zr_pred = self.reg_head(out).squeeze(-1)
        mask_logit = self.mask_head(out).squeeze(-1)

        out_mean = out.mean(dim=1)
        out_max = out.max(dim=1).values
        cls_logit = self.cls_head(torch.cat([out_mean, out_max], dim=-1)).squeeze(-1)
        return zr_pred, cls_logit, mask_logit