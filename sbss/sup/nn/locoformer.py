# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# Copyright (C) 2024 Mitsubishi Electric Research Laboratories (MERL)
#
# SPDX-License-Identifier: MIT AND Apache-2.0
# Independently implemented with reference to https://github.com/merlresearch/tf-locoformer

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as fn

from einops.layers.torch import Rearrange

from rotary_embedding_torch import RotaryEmbedding


class RMSGroupNorm(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, eps: float = 1e-5):
        super().__init__()

        self.rms_norm = nn.Sequential(
            Rearrange("... (h d) -> ... h d", h=nhead),
            nn.RMSNorm(d_model // nhead, elementwise_affine=False, eps=eps),
            Rearrange("... h d -> ... (h d)", h=nhead),
        )

        self.weight = nn.Parameter(torch.ones(d_model))
        # self.bias = nn.Parameter(torch.zeros(d_model))

    @torch.autocast("cuda", enabled=False)
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.weight * self.rms_norm(input)  # + self.bias


class ConvSwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        ffn_padding: Literal["half", "full"] = "half",
    ):
        super().__init__()

        if ffn_padding == "half":
            padding = kernel_size // 2
        elif ffn_padding == "full":
            padding = kernel_size - 1
        else:
            raise ValueError(f"Unknown ffn_padding: {ffn_padding}")

        self.norm = nn.Sequential(
            RMSGroupNorm(d_model, nhead),
            Rearrange("b i d -> b d i"),
        )

        self.conv1 = nn.Sequential(
            nn.Conv1d(d_model, dim_feedforward, kernel_size, padding=padding),
            nn.SiLU(),
        )
        self.conv2 = nn.Conv1d(d_model, dim_feedforward, kernel_size, padding=padding)

        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(dim_feedforward, d_model, kernel_size, padding=padding),
            Rearrange("b d i -> b i d"),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        h = self.norm(input).contiguous()
        return self.deconv(self.conv1(h) * self.conv2(h)).contiguous()


class LocoformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        rope_prealloc_seq_len: int | None = 8192,
        ffn_padding: Literal["half", "full"] = "half",
    ):
        super().__init__()

        self.conv1 = ConvSwiGLU(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)

        self.rope = RotaryEmbedding(dim=d_model // nhead)
        if rope_prealloc_seq_len is not None:
            self.rope.rotate_queries_or_keys(torch.empty([1, nhead, rope_prealloc_seq_len, d_model // nhead]))

        self.attn_prelin = nn.Sequential(
            RMSGroupNorm(d_model, nhead),
            nn.Linear(d_model, 3 * d_model, bias=False),
            Rearrange("b i (three h d) -> three b h i d", three=3, h=nhead, d=d_model // nhead),
        )
        self.attn_postlin = nn.Sequential(Rearrange("b h i d -> b i (h d)"), nn.Linear(d_model, d_model, bias=False))

        self.conv2 = ConvSwiGLU(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        h = input

        h = h + 0.5 * self.conv1(h)

        q, k, v = self.attn_prelin(h).contiguous()

        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        h = h + self.attn_postlin(fn.scaled_dot_product_attention(q, k, v, dropout_p=0.0))

        h = h + 0.5 * self.conv2(h)

        return h
