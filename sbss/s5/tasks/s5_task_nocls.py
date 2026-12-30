# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import TypedDict

from dataclasses import dataclass
import logging

from einops import repeat

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as fn  # noqa  # noqa

from torchaudio.transforms import InverseSpectrogram, Spectrogram

from aiaccel.torch.functional import linear_sum_assignment
from aiaccel.torch.lightning import OptimizerConfig, OptimizerLightningModule
from torchmetrics import Metric
from torchmetrics.classification import MultilabelF1Score

from sbss.common.utils.setup_dist_groups import setup_dist_groups

logger = logging.getLogger(__name__)


class SNRLoss(nn.Module):
    def __init__(
        self,
        max_sdr: float | None = 30,
        zero_mean: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.tau = 0.0 if max_sdr is None else 10 ** (-max_sdr / 10)
        self.zero_mean = zero_mean
        self.eps = eps

    def forward(self, wav_est: torch.Tensor, wav_src: torch.Tensor):
        if self.zero_mean:
            wav_est = wav_est - wav_est.mean(dim=-1, keepdim=True)
            wav_src = wav_src - wav_src.mean(dim=-1, keepdim=True)

        e_pwr = (wav_est - wav_src).square().sum(dim=-1)
        s_pwr = wav_src.square().sum(dim=-1)

        thresh = self.tau * (s_pwr + self.eps)
        loss = 10 * (torch.log10(e_pwr + thresh) - torch.log10(s_pwr + self.eps))

        return loss


@dataclass
class Snapshot:
    wav_est: torch.Tensor
    cls_est: torch.Tensor
    #
    wav_src: torch.Tensor
    cls_tgt: torch.Tensor
    #
    wav_mix: torch.Tensor


class LossWeight(TypedDict):
    sep: float
    cls: float


class S5Task(OptimizerLightningModule):
    def __init__(
        self,
        separator: nn.Module,
        n_src: int,
        n_class: int,
        n_fft: int,
        hop_length: int,
        label_names: list[str],
        optimizer_config: OptimizerConfig,
        cls_loss_fn: nn.Module | None = None,
        loss_weight: LossWeight | None = None,
    ):
        super().__init__(optimizer_config)

        self.separator = separator

        self.stft = Spectrogram(n_fft=n_fft, hop_length=hop_length, power=None)
        self.istft = InverseSpectrogram(n_fft=n_fft, hop_length=hop_length)

        self.n_src = n_src

        assert len(label_names) == n_class
        self.label_names = label_names

        if loss_weight is None:
            loss_weight = LossWeight(sep=1.0, cls=10.0)
        self.loss_weight = loss_weight

        self.sep_loss_fn = SNRLoss(max_sdr=30)
        self.cls_loss_fn = cls_loss_fn if cls_loss_fn else nn.BCEWithLogitsLoss(reduction="none")

        self.snr_loss = SNRLoss(max_sdr=60, eps=1e-8)  # for monitoring  # todo: dirty max_snr

        self.f1 = MultilabelF1Score(num_labels=n_class, average=None)

    def forward(
        self,
        wav: torch.Tensor,
        return_for_train: bool = False,
    ):
        with torch.autocast("cuda", enabled=False):
            x, scale = self._normalize_wav(wav)  # [B, M, F, T]

        s, c, results = self.separator(x)

        if return_for_train:
            return results, x, scale
        else:
            with torch.autocast("cuda", enabled=False):
                wav_est = self.istft(s[:, :, 0], length=wav.shape[-1]) * scale[:, None, None]  # [B, N, T]

            return wav_est, c

    def _common_step(self, batch: dict[str, torch.Tensor], batch_idx: int, log_prefix: str) -> torch.Tensor:
        self.dump = None

        wav_mix = batch["wav_mix"]  # [B, M, T]
        wav_src = batch["wav_src"]  # [B, N, M, T]

        cls_tgt = batch["cls_tgt"]  # [B, N, C]

        results, x, scale = self.forward(wav_mix, return_for_train=True)

        log_dict = {}

        with torch.autocast("cuda", enabled=False):
            loss = torch.zeros((), device=x.device)
            for lidx, (s, cls_est) in enumerate(results):
                loss_, log_dict_, wav_est, *sorted_values = self._calculate_loss(
                    s,
                    cls_est,
                    #
                    wav_src,
                    cls_tgt,
                    #
                    wav_mix,
                    scale,
                )

                loss += loss_ / len(results)

                log_dict |= {f"{log_prefix}-layer{lidx}/{k}": v for k, v in log_dict_.items()}
                log_dict |= {f"{log_prefix}-layer{lidx}/loss": loss_}

            wav_src, cls_tgt, src_act, src_act_norm = sorted_values  # last value

            log_dict |= {f"{log_prefix}/loss": loss}
            log_dict |= self._calculate_logging_metrics(
                wav_est,
                cls_est,
                #
                wav_src,
                cls_tgt,
                src_act_norm,
                wav_mix,
                log_prefix,
            )

        self.log_dict(
            log_dict,
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=x.shape[0],
            sync_dist=True,
        )

        self.dump = Snapshot(
            wav_est=wav_est[:, :, 0, :].detach(),  # todo: unify shape rules
            cls_est=cls_est.detach(),
            #
            wav_src=wav_src[:, :, 0, :].detach(),
            cls_tgt=cls_tgt.detach(),
            #
            wav_mix=wav_mix[:, 0, :].detach(),
        )

        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        return self._common_step(batch, batch_idx, log_prefix="training")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        return self._common_step(batch, batch_idx, log_prefix="validation")

    def _normalize_wav(self, wav: torch.Tensor):
        x = self.stft(wav)
        scale = x.abs().square().clip(1e-6).mean(dim=(1, 2, 3)).sqrt()

        x = x / scale[:, None, None, None]

        return x, scale

    def _calculate_loss(
        self,
        s: torch.Tensor,
        cls_est: torch.Tensor,
        #
        wav_src: torch.Tensor,
        cls_tgt: torch.Tensor,
        #
        wav_mix: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        B, N, M, F, T = s.shape

        s = s.contiguous()
        wav_est: torch.Tensor = torch.einsum(
            "b,bnmt->bnmt", scale, self.istft(s, length=wav_mix.shape[-1])
        )  # [B, N, M, T]

        src_act = cls_tgt.amax(dim=-1)  # [B, N]
        src_act_norm = src_act / src_act.mean(dim=-1, keepdim=True).clip(1e-6)  # [B, N]

        # Hungarian maching
        with torch.no_grad():
            # separation
            cost = self.sep_loss_fn(  # [B, N, N, M] -> [B, N, N]
                repeat(wav_est, "b n1 m t -> b n1 n2 m t", n2=self.n_src),
                repeat(wav_src, "b n2 m t -> b n1 n2 m t", n1=self.n_src),
            ).mean(dim=-1)
            cost *= src_act_norm.unsqueeze(1)

            _, col_ind = linear_sum_assignment(cost)

            wav_src = torch.gather(wav_src, dim=1, index=repeat(col_ind, "b n -> b n m t", t=wav_src.shape[-1], m=M))
            cls_tgt = torch.gather(cls_tgt, dim=1, index=repeat(col_ind, "b n -> b n c", c=cls_tgt.shape[-1]))
            src_act = torch.gather(src_act, dim=1, index=col_ind)
            src_act_norm = torch.gather(src_act_norm, dim=1, index=col_ind)

        # loss calculation
        loss_sep = self.sep_loss_fn(
            wav_est,
            wav_src,
        ).mean(dim=-1)  # [B, N, M] -> [B, N]
        loss_sep = (loss_sep * src_act_norm).mean()

        loss_cls = self.cls_loss_fn(cls_est, cls_tgt).sum(dim=-1).mean()

        loss = self.loss_weight["sep"] * loss_sep
        loss += self.loss_weight["cls"] * loss_cls

        log_dict = {
            "sep_loss": loss_sep,
            "cls_loss": loss_cls,
        }

        return loss, log_dict, wav_est, wav_src, cls_tgt, src_act, src_act_norm

    def _calculate_logging_metrics(
        self,
        wav_est: torch.Tensor,
        cls_est: torch.Tensor,
        #
        wav_src: torch.Tensor,
        cls_tgt: torch.Tensor,
        src_act_norm: torch.Tensor,
        wav_mix: torch.Tensor,
        log_prefix: str,
    ) -> dict[str, torch.Tensor | Metric]:
        # measure snr
        snr = torch.mean(-self.snr_loss(wav_est[:, :, 0, :], wav_src[:, :, 0, :]) * src_act_norm)
        snri = snr - torch.mean(-self.snr_loss(wav_mix[:, 0, :][:, None, :], wav_src[:, :, 0, :]) * src_act_norm)

        # measure f1
        if log_prefix == "validation":
            self.f1.update(  # type: ignore
                cls_est.transpose(-1, -2).sigmoid(),
                cls_tgt.transpose(-1, -2).int(),
            )

        return {
            f"{log_prefix}/snr": snr,
            f"{log_prefix}/snri": snri,
        }

    def on_validation_epoch_end(self):
        class_wise_f1 = self.f1.compute()
        self.f1.reset()

        log_dict = {}
        for lidx, (label, f1) in enumerate(zip(self.label_names, class_wise_f1)):
            log_dict[f"validation-clswise_f1/{lidx:02d}-{label}"] = f1

        log_dict["validation/f1"] = class_wise_f1.mean()

        self.log_dict(
            log_dict,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )


class ModelParallelS5Task(S5Task):
    def __init__(self, *args, parallel_size: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.parallel_size = parallel_size

        self.group: dist.ProcessGroup | None = None
        self.src_rank = 0

    def setup(self, stage=None):
        super().setup(stage)

        if self.parallel_size <= 1 or self.group is not None:
            return

        self.separator.setup_dist()

        self.group, group_idx, _, rank = setup_dist_groups(self.parallel_size)

        self.src_rank = group_idx * self.parallel_size

        logger.info(
            "Initialized process group: global_rank=%d, group_idx=%d, src_rank=%d",
            rank,
            group_idx,
            self.src_rank,
        )

    def on_after_batch_transfer(self, batch: dict[str, torch.Tensor], dataloader_idx: int):
        if self.parallel_size > 1:
            for key in batch:
                dist.broadcast(batch[key], src=self.src_rank, group=self.group)

        return super().on_after_batch_transfer(batch, dataloader_idx)
