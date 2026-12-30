# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Generic, Literal, Protocol, TypeVar

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch.nn import functional as fn  # noqa

from aiaccel.torch.lightning import OptimizerLightningModule


class BatchLike(Protocol):
    @property
    def device(self) -> torch.device: ...

    @property
    def batch_size(self) -> int: ...

    def detach(self) -> "BatchLike": ...


class ResultLike(Protocol):
    layer_name: str

    def detach(self) -> "ResultLike": ...


@dataclass
class Snapshot:
    batch: BatchLike
    result: ResultLike
    data_name: str | None = None


BatchT = TypeVar("BatchT", bound=BatchLike)
ResultT = TypeVar("ResultT", bound=ResultLike)


class BaseSeparationTask(Generic[BatchT, ResultT], OptimizerLightningModule, ABC):
    @abstractmethod
    def on_after_batch_transfer(self, batch: dict[str, torch.Tensor], dataloader_idx: int) -> BatchT:
        pass

    def training_step(self, batch: BatchT, batch_idx: int) -> torch.Tensor:
        return self._common_step(batch, batch_idx, split="training")

    def validation_step(self, batch: BatchT, batch_idx: int):
        return self._common_step(batch, batch_idx, split="validation")

    def _common_step(self, batch: BatchT, batch_idx: int, split: Literal["training", "validation"]) -> torch.Tensor:
        self.snapshot = None

        # separate
        results: list[ResultT] = self._process_batch(batch)  # [B, N, M, F, T]
        assert len(results) > 0, "separator must return at least one result"

        log_dict = {}

        # calculate loss function
        with torch.autocast(batch.device.type, enabled=False):
            loss = torch.zeros((), device=batch.device)
            for result in results:
                loss_, log_dict_ = self._calculate_loss(result, batch)

                loss += loss_ / len(results)

                layer_suffix = f"-{result.layer_name}" if result.layer_name else ""
                log_dict |= {f"{split}{layer_suffix}{k}": v for k, v in log_dict_.items()}
                log_dict |= {f"{split}{layer_suffix}/loss": loss_}

            log_dict.update({f"{split}/loss": loss})

        # calculate metrics
        with torch.autocast(batch.device.type, enabled=False):
            log_dict |= self._calculate_metrics(results, batch, split)

        self.log_dict(
            log_dict,
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=batch.batch_size,
            sync_dist=True,
        )

        self.snapshot = Snapshot(batch=batch.detach(), result=results[-1].detach())

        return loss

    @abstractmethod
    def _process_batch(self, batch: BatchT) -> list[ResultT]: ...

    @abstractmethod
    def _calculate_loss(self, result: ResultT, batch: BatchT) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def _calculate_metrics(self, results: list[ResultT], batch: BatchT, split: str) -> dict[str, torch.Tensor]:
        return {}
