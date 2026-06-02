from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TCNConfig:
    input_dim: int
    target_dim: int = 148
    channels: int = 192
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    dropout: float = 0.1


class GatedResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        if kernel_size != 3:
            raise ValueError("Streaming rollout currently supports kernel_size=3.")
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size, dilation=dilation)
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(F.pad(x, (self.left_padding, 0)))
        value, gate = y.chunk(2, dim=1)
        y = torch.tanh(value) * torch.sigmoid(gate)
        y = self.out_proj(self.dropout(y))
        return x + y

    def init_stream_buffer(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.zeros(batch_size, self.left_padding, self.channels, device=device)

    def step(self, x: Tensor, buffer: Tensor) -> tuple[Tensor, Tensor]:
        weight = self.conv.weight
        bias = self.conv.bias
        d = self.dilation
        x_d = buffer[:, -d, :]
        x_2d = buffer[:, -2 * d, :]
        y = (
            F.linear(x_2d, weight[:, :, 0])
            + F.linear(x_d, weight[:, :, 1])
            + F.linear(x, weight[:, :, 2], bias)
        )
        value, gate = y.chunk(2, dim=1)
        y = torch.tanh(value) * torch.sigmoid(gate)
        y = F.linear(y, self.out_proj.weight[:, :, 0], self.out_proj.bias)
        next_buffer = torch.cat([buffer[:, 1:, :], x[:, None, :]], dim=1)
        return x + y, next_buffer


class GatedTCN(nn.Module):
    def __init__(self, config: TCNConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Conv1d(config.input_dim, config.channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            GatedResidualBlock(config.channels, config.kernel_size, dilation, config.dropout)
            for dilation in config.dilations
        )
        self.readout = nn.Sequential(
            nn.Linear(config.channels, config.channels),
            nn.SiLU(),
            nn.Linear(config.channels, config.target_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.input_proj(x.transpose(1, 2))
        for block in self.blocks:
            h = block(h)
        return self.readout(h[:, :, -1])

    def init_stream(self, batch_size: int, device: torch.device) -> list[Tensor]:
        return [block.init_stream_buffer(batch_size, device) for block in self.blocks]

    def step(self, x: Tensor, buffers: list[Tensor]) -> tuple[Tensor, list[Tensor]]:
        h = F.linear(x, self.input_proj.weight[:, :, 0], self.input_proj.bias)
        next_buffers: list[Tensor] = []
        for block, buffer in zip(self.blocks, buffers):
            h, next_buffer = block.step(h, buffer)
            next_buffers.append(next_buffer)
        return self.readout(h), next_buffers
