# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

import logging

from einops import rearrange, repeat

import torch  # noqa  # noqa
from torch import nn

from einops.layers.torch import Rearrange

from sbss.sup.nn.locoformer import LocoformerBlock
from sbss.sup.tasks.sup_task import Result

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class TFLocoformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        ffn_padding: Literal["half", "full"] = "half",
    ):
        super().__init__()

        self.f_locoformer = LocoformerBlock(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)
        self.t_locoformer = LocoformerBlock(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)

    # @torch.compile
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        _, B, *_ = input.shape

        h = input

        # F-locoformer
        h = self.f_locoformer(rearrange(h, "t b f d -> (t b) f d").contiguous())
        h = rearrange(h, "(t b) f d -> f b t d", b=B).contiguous()

        # T-locoformer
        h = self.t_locoformer(rearrange(h, "f b t d -> (f b) t d").contiguous())
        h = rearrange(h, "(f b) t d -> t b f d", b=B).contiguous()

        return h


class TFLocoformer(nn.Module):
    def __init__(
        self,
        n_src: int,
        n_mic: int,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        n_blocks: int = 6,
        n_mic_out: int | None = None,
        output_layers: list[int] | None = None,
        masking: bool = False,
        ffn_padding: Literal["half", "full"] = "half",
    ):
        super().__init__()

        self.n_src = n_src
        self.n_mic = n_mic
        self.n_mic_out = n_mic if n_mic_out is None else n_mic_out
        self.masking = masking
        self.output_layers = [n_blocks - 1] if output_layers is None else output_layers

        self.encoder = nn.Sequential(
            Rearrange("b m f t d -> b (m d) f t"),
            nn.Conv2d(n_mic * 2, d_model, (3, 3), padding=(1, 1)),
            nn.GroupNorm(1, d_model),
            Rearrange("b d f t -> t b f d"),
        )

        self.tfl_blocks = nn.ModuleList(
            [
                TFLocoformerBlock(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)
                for _ in range(n_blocks)
            ]
        )

        for tfl in self.tfl_blocks:
            tfl.compile()

        self.decoder = nn.ConvTranspose2d(d_model, n_src * self.n_mic_out * 2, (3, 3), padding=(1, 1))

    def forward(self, x: torch.Tensor) -> list[Result]:
        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        # encode
        with torch.autocast(x.device.type, enabled=False):
            h = self.encoder(torch.view_as_real(x))  # [T, B, F, D]

        if torch.is_autocast_enabled(x.device.type):
            h = h.to(torch.get_autocast_dtype(x.device.type))

        results = []
        for lidx, tfl in enumerate(self.tfl_blocks):
            h = tfl(h)

            if lidx in self.output_layers:
                with torch.autocast(x.device.type, enabled=False):
                    results.append(self.head(h.to(torch.float32), x, lidx))

        return results

    def head(self, h: torch.Tensor, x: torch.Tensor, layer_index: int) -> Result:
        T, B, F, D = h.shape

        h = self.decoder(rearrange(h, "t b f d -> b d f t"), [B, self.n_src * self.n_mic_out * 2, F, T])
        h = rearrange(h, "b (n m d) f t -> b n m f t d", n=self.n_src, m=self.n_mic_out, d=2)
        y = torch.view_as_complex(h.to(torch.float32).contiguous())

        if self.masking:
            x_ = repeat(x[:, : self.n_mic_out], "b m f t -> b n m f t", n=self.n_src)
            s = y * x_
        else:
            s = y

        return Result(s=s.contiguous(), layer_name=f"layer{layer_index}")
