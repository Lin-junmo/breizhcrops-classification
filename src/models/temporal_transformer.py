"""带可选位置编码的轻量时序 Transformer。

官方 ``BreizhCrops.models.TransformerModel`` 接受 45×10 输入，但不加法线位置编码。本模型保留较小的 encoder 设计，并可选择加入固定正弦顺序编码。45 步表示观测的时间先后，不是 45 个等间距日期。

``use_positional_encoding`` 只控制是否加入正弦向量；PE 和 NoPE 两条路径
使用相同的 dropout。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 45, dropout: float = 0.1,
                 use_positional_encoding: bool = True) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.use_positional_encoding = bool(use_positional_encoding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]；NoPE 保留相同 dropout，但省略加性位置编码。
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}")
        if self.use_positional_encoding:
            x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 10,
        num_classes: int = 9,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 45,
        norm_first: bool = True,
        activation: str = "gelu",
        use_positional_encoding: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.max_len = max_len
        self.use_positional_encoding = bool(use_positional_encoding)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.position = SinusoidalPositionalEncoding(
            d_model, max_len=max_len, dropout=dropout,
            use_positional_encoding=self.use_positional_encoding,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, input_dim]；mask: [B, T]，1/True 表示有效观测。
        if x.dim() != 3:
            raise ValueError(f"expected [B,T,D], got {tuple(x.shape)}")
        h = self.input_proj(x)
        h = self.position(h)
        if mask is None:
            key_padding_mask = None
            pooled = h.mean(dim=1)
        else:
            valid = mask.to(dtype=torch.bool)
            key_padding_mask = ~valid
            h = self.encoder(h, src_key_padding_mask=key_padding_mask)
            weights = valid.unsqueeze(-1).to(dtype=h.dtype)
            pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            return self.head(self.norm(pooled))
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        pooled = h.mean(dim=1)
        return self.head(self.norm(pooled))
