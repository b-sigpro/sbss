# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

from dataclasses import dataclass

from einops import repeat

import torch
from torch import nn
from torch.nn import functional as fn  # noqa

from aiaccel.torch.lightning import OptimizerConfig

from sbss.common.functional.sdr import scale_invariant_signal_to_distortion_ratio, signal_to_noise_ratio
from sbss.common.nn.stft import ScaledSTFT
from sbss.common.tasks.base_separation_task import BaseSeparationTask


@dataclass
class Batch:
    x: torch.Tensor
    wav_mix: torch.Tensor
    wav_tgt: torch.Tensor
    scale_mix: torch.Tensor

    def detach(self) -> "Batch":
        return Batch(
            self.x.detach(),
            self.wav_mix.detach(),
            self.wav_tgt.detach(),
            self.scale_mix.detach(),
        )

    @property
    def batch_size(self) -> int:
        return self.x.shape[0]

    @property
    def device(self) -> torch.device:
        return self.x.device


@dataclass
class Result:
    s: torch.Tensor
    wav_est: torch.Tensor | None = None
    layer_name: str = ""

    def detach(self):
        return Result(
            self.s.detach(),
            self.wav_est.detach() if self.wav_est is not None else None,
            self.layer_name,
        )

    def permute(self, order: torch.Tensor):
        _, _, M, F, T = self.s.shape

        s_ = self.s.gather(dim=1, index=repeat(order, "b n -> b n m f t", m=M, f=F, t=T))

        if self.wav_est is not None:
            T_wav = self.wav_est.shape[-1]
            wav_est_ = self.wav_est.gather(dim=1, index=repeat(order, "b n -> b n m t", m=M, t=T_wav))
        else:
            wav_est_ = None

        return Result(s_, wav_est_, self.layer_name)


class SupervisedTask(BaseSeparationTask[Batch, Result]):
    def __init__(
        self,
        separator: nn.Module,
        criterion: nn.Module,
        n_fft: int,
        hop_length: int,
        optimizer_config: OptimizerConfig,
        norm_type: Literal["wav", "stft"] | None = "stft",
        n_frames: int | None = None,
        log_sisdr: bool = True,
        log_snr: bool = False,
    ):
        super().__init__(optimizer_config)

        self.stft = ScaledSTFT(n_fft, hop_length, norm_type)
        self.separator = separator
        self.criterion = criterion

        self.n_frames = n_frames
        self.log_sisdr = log_sisdr
        self.log_snr = log_snr

    def forward(self, wav: torch.Tensor) -> Result:
        x, scale = self.stft(wav)  # [B, M, F, T]

        *_, result = self.separator(x)  # [B, N, M, F, T]

        result.wav_est = self.stft.inv(result.s, scale=scale, length=wav.shape[-1])

        return result

    def on_after_batch_transfer(self, batch: dict[str, torch.Tensor], dataloader_idx: int) -> Batch:
        x, scale_mix = self.stft(batch["wav_mix"])  # [B, M, F, T]

        if self.n_frames is not None:
            x = x[..., : self.n_frames]

        return Batch(
            x=x,
            wav_mix=batch["wav_mix"],
            wav_tgt=batch["wav_tgt"],
            scale_mix=scale_mix,
        )

    def _process_batch(self, batch: Batch) -> list[Result]:
        results: list[Result] = self.separator(batch.x)

        for result in results:
            result.wav_est = self.stft.inv(result.s, scale=batch.scale_mix, length=batch.wav_mix.shape[-1])

        return results

    def _calculate_loss(self, result: Result, batch: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.criterion(result, batch)

    def _calculate_metrics(self, results: list[Result], batch: Batch, split: str) -> dict[str, torch.Tensor]:
        log_dict = {}

        assert results[-1].wav_est is not None

        wav_est_0ch = results[-1].wav_est[..., 0, :]
        wav_tgt_0ch = batch.wav_tgt[..., 0, :]
        wav_mix_0ch = batch.wav_mix[..., 0, :]

        if self.log_snr:
            log_dict |= self._calculate_snr(wav_est_0ch, wav_tgt_0ch, wav_mix_0ch)

        if self.log_sisdr:
            log_dict |= self._calculate_sisdr(wav_est_0ch, wav_tgt_0ch, wav_mix_0ch)

        return {f"{split}{k}": v for k, v in log_dict.items()}

    def _calculate_snr(
        self, wav_est: torch.Tensor, wav_tgt: torch.Tensor, wav_mix: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        snr = signal_to_noise_ratio(wav_est, wav_tgt).mean()
        snri = snr - signal_to_noise_ratio(wav_mix[..., None, :], wav_tgt).mean()

        return {"/snr": snr, "/snri": snri}

    def _calculate_sisdr(
        self, wav_est: torch.Tensor, wav_tgt: torch.Tensor, wav_mix: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        sisdr = scale_invariant_signal_to_distortion_ratio(wav_est, wav_tgt).mean()
        sisdri = sisdr - scale_invariant_signal_to_distortion_ratio(wav_mix[..., None, :], wav_tgt).mean()

        return {"/si-sdr": sisdr, "/si-sdri": sisdri}
