# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any, TypeVar

from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset

import lightning as lt
from lightning.fabric.utilities.seed import pl_worker_init_function


class ModelParallelSingleDataModule(lt.LightningDataModule):
    def __init__(
        self,
        train_dataset_fn: Callable[..., Dataset[str]],
        val_dataset_fn: Callable[..., Dataset[str]],
        batch_size: int,
        use_scatter: bool = True,
        num_workers: int = 10,
        common_args: dict[str, Any] | None = None,
        parallel_size: int = 4,
        val_shuffle: bool = True,
        val_batch_size: int | None = None,
    ):
        super().__init__()

        self.train_dataset_fn = train_dataset_fn
        self.val_dataset_fn = val_dataset_fn

        self.common_args = common_args if common_args is not None else {}

        self.batch_size = batch_size
        self.val_batch_size = batch_size if val_batch_size is None else val_batch_size

        self.use_scatter = use_scatter
        self.parallel_size = parallel_size

        self.num_workers = num_workers

        self.val_shuffle = val_shuffle

    def setup(self, stage: str | None) -> None:
        if stage == "fit":
            train_dataset = self.train_dataset_fn(**self.common_args)
            val_dataset = self.val_dataset_fn(**self.common_args)

            print(f"Dataset size: {len(train_dataset)=},  {len(val_dataset)=}")  # type: ignore

            if self.use_scatter:
                train_dataset = scatter_dataset(train_dataset, self.parallel_size)
                val_dataset = scatter_dataset(val_dataset, self.parallel_size)

            self.train_dataset = train_dataset
            self.val_dataset = val_dataset
        else:
            raise ValueError("`stage` is not 'fit'.")

    def _create_dataloader(self, dataset: Dataset[Any], batch_size: int, **kwargs: Any) -> DataLoader[Any]:
        rank = dist.get_rank() // self.parallel_size
        g = torch.Generator()
        g.manual_seed(rank)

        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            worker_init_fn=partial(pl_worker_init_function, rank=rank),
            generator=g,
            **kwargs,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        return self._create_dataloader(self.train_dataset, batch_size=self.batch_size, drop_last=True, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        return self._create_dataloader(
            self.val_dataset, batch_size=self.val_batch_size, drop_last=False, shuffle=self.val_shuffle
        )


T = TypeVar("T")


def scatter_dataset(
    dataset: Dataset[T],
    parallel_size: int = 1,
    permute_fn: Callable[[npt.NDArray[np.int64]], npt.NDArray[np.int64]] | None = None,
) -> Subset[T]:
    """
    Splits a dataset into subsets and returns the subset corresponding to the current process rank.

    Args:
        dataset (Dataset[T]): The input dataset to be split.
        permute_fn (Callable[[npt.NDArray[np.int64]], npt.NDArray[np.int64]] | None, optional):
            A function that takes an array of indices and returns a permuted version of the array.
            If None, a default permutation function using np.random.Generator is used.
            Defaults to None.

    Returns:
        Subset[T]: The subset of the input dataset corresponding to the current process rank.
    """

    if permute_fn is None:
        permute_fn = np.random.Generator(np.random.PCG64(0)).permutation

    group_size = dist.get_world_size() // parallel_size
    group_idx = dist.get_rank() // parallel_size
    # group_rank = rank % parallel_size

    dataset_size = len(dataset)  # type: ignore[arg-type]
    total_size = int(np.ceil(dataset_size / group_size)) * group_size

    indices = permute_fn(np.arange(dataset_size))
    repeated_indices = np.concatenate([indices, indices[: total_size - dataset_size]])

    split_indices = np.split(repeated_indices, group_size)

    return Subset(dataset, list(split_indices[group_idx]))
