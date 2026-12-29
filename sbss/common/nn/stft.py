# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

from einops import reduce

import torch
from torch import nn
from torch.nn import functional as fn  # noqa

from torchaudio.transforms import InverseSpectrogram, Spectrogram


class ScaledSTFT(nn.Module):
    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        norm_type: Literal["wav", "stft"] | None = "stft",
    ):
        super().__init__()

        self.stft = Spectrogram(n_fft=n_fft, hop_length=hop_length, power=None)
        self.istft = InverseSpectrogram(n_fft=n_fft, hop_length=hop_length)

        self.norm_type = norm_type

    def forward(self, wav: torch.Tensor, scale: torch.Tensor | None = None):
        B, *_ = wav.shape

        with torch.autocast(wav.device.type, enabled=False):
            x = self.stft(wav)  # [B, M, F, T]

            if scale is None:
                match self.norm_type:
                    case "wav":
                        scale = reduce(wav.square(), "b ... -> b", "mean").clip(1e-6).sqrt()  # [B]
                    case "stft":
                        scale = reduce(x.abs().square(), "b ... -> b", "mean").clip(1e-6).sqrt()
                    case None:
                        scale = torch.ones(B, device=wav.device)
                    case _:
                        raise ValueError()

            assert scale is not None

            x = torch.einsum("b...,b->b...", x, scale.reciprocal())

            return x, scale

    def inv(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        length: int | None = None,
    ) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = torch.einsum("b...,b->b...", x, scale)

            wav = self.istft(x, length=length)

        return wav
