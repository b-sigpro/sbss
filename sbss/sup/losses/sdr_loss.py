# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Protocol

import torch
from torch import nn

from sbss.common.functional.sdr import scale_invariant_signal_to_distortion_ratio, signal_to_noise_ratio


class ResultLike(Protocol):
    wav_est: torch.Tensor | None


class BatchLike(Protocol):
    wav_tgt: torch.Tensor


class SNRLoss(nn.Module):
    def __init__(
        self,
        max_sdr: float | None = 30,
        zero_mean: bool = False,
        eps: float = 1e-8,
        n_mic_out: int | None = None,
    ):
        super().__init__()

        self.max_sdr = max_sdr
        self.zero_mean = zero_mean
        self.eps = eps
        self.n_mic_out = n_mic_out

    def forward(self, result: ResultLike, batch: BatchLike) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert result.wav_est is not None

        wav_tgt = batch.wav_tgt

        if self.n_mic_out is not None:
            wav_tgt = wav_tgt[..., : self.n_mic_out, :]

            assert wav_tgt.shape[-2] == result.wav_est.shape[-2], (
                f"The number of output microphones in the model ({result.wav_est.shape[-2]})"
                f" does not match the number of microphones in the source ({wav_tgt.shape[-2]})."
            )

        snr_loss = -signal_to_noise_ratio(
            result.wav_est,
            wav_tgt,
            self.max_sdr,
            self.zero_mean,
            self.eps,
        ).mean()

        return snr_loss, {"/snr_loss": snr_loss}

    def pairwise_cost(self, result: ResultLike, batch: BatchLike) -> torch.Tensor:
        assert result.wav_est is not None

        wav_tgt = batch.wav_tgt

        if self.n_mic_out is not None:
            wav_tgt = wav_tgt[..., : self.n_mic_out, :]

            assert wav_tgt.shape[-2] == result.wav_est.shape[-2], (
                f"The number of output microphones in the model ({result.wav_est.shape[-2]})"
                f" does not match the number of microphones in the source ({wav_tgt.shape[-2]})."
            )

        pairwise_cost = -signal_to_noise_ratio(
            result.wav_est[:, None, :],
            wav_tgt[:, :, None],
            self.max_sdr,
            self.zero_mean,
            self.eps,
        )  # [B, Ntgt, Nest, M]

        return pairwise_cost.mean(dim=-1)


class SISDRLoss(nn.Module):
    def __init__(
        self,
        max_sdr: float | None = 30,
        zero_mean: bool = False,
        eps: float = 1e-8,
        n_mic_out: int | None = None,
    ):
        super().__init__()

        self.max_sdr = max_sdr
        self.zero_mean = zero_mean
        self.eps = eps
        self.n_mic_out = n_mic_out

    def forward(self, result: ResultLike, batch: BatchLike) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert result.wav_est is not None

        wav_tgt = batch.wav_tgt

        if self.n_mic_out is not None:
            wav_tgt = wav_tgt[..., : self.n_mic_out, :]

        assert wav_tgt.shape[-2] == result.wav_est.shape[-2], (
            f"The number of output microphones in the model ({result.wav_est.shape[-2]})"
            f" does not match the number of microphones in the source ({wav_tgt.shape[-2]})."
        )

        sisdr_loss = -scale_invariant_signal_to_distortion_ratio(
            result.wav_est,
            wav_tgt,
            self.max_sdr,
            self.zero_mean,
            self.eps,
        ).mean()

        return sisdr_loss, {"/sisdr_loss": sisdr_loss}

    def pairwise_cost(self, result: ResultLike, batch: BatchLike) -> torch.Tensor:
        assert result.wav_est is not None

        wav_tgt = batch.wav_tgt

        if self.n_mic_out is not None:
            wav_tgt = wav_tgt[..., : self.n_mic_out, :]

        assert wav_tgt.shape[-2] == result.wav_est.shape[-2], (
            f"The number of output microphones in the model ({result.wav_est.shape[-2]})"
            f" does not match the number of microphones in the source ({wav_tgt.shape[-2]})."
        )

        pairwise_cost = -scale_invariant_signal_to_distortion_ratio(
            result.wav_est[:, None, :],
            wav_tgt[:, :, None],
            self.max_sdr,
            self.zero_mean,
            self.eps,
        )  # [B, Ntgt, Nest, M]

        return pairwise_cost.mean(dim=-1)
