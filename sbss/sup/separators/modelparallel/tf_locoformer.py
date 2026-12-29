# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

import logging

from einops import rearrange
import numpy as np

import torch  # noqa  # noqa
from torch import distributed as dist
from torch import nn

from sbss.common.utils.setup_dist_groups import setup_dist_groups
from sbss.sup.nn.distributed import all_gather_concat, swap_time_and_freq
from sbss.sup.separators.tf_locoformer import TFLocoformer, TFLocoformerBlock
from sbss.sup.tasks.sup_task import Result

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class ModelParallelTFLocoformerBlock(TFLocoformerBlock):
    def forward(
        self,
        input: torch.Tensor,
        F_splits: list[int] | None = None,
        T_splits: list[int] | None = None,
        group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        _, B, *_ = input.shape

        assert F_splits is not None and T_splits is not None, (
            "F_splits and T_splits must be provided for distributed training"
        )

        h = input

        # F-locoformer
        h = self.f_locoformer(rearrange(h, "t b f d -> (t b) f d").contiguous())
        h = rearrange(h, "(t b) f d -> f b t d", b=B).contiguous()

        # all_to_all [F, B, T', D] -> [F', B, T, D]
        h = swap_time_and_freq(h, F_splits, T_splits, group)

        # T-locoformer
        h = self.t_locoformer(rearrange(h, "f b t d -> (f b) t d").contiguous())
        h = rearrange(h, "(f b) t d -> t b f d", b=B).contiguous()

        # all_to_all [T, B, F', D] -> [T', B, F, D]
        h = swap_time_and_freq(h, T_splits, F_splits, group)

        return h


class ModelParallelTFLocoformer(TFLocoformer):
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
        parallel_size: int = 2,
        ffn_padding: Literal["half", "full"] = "half",
    ):
        self.parallel_size = parallel_size
        super().__init__(
            n_src,
            n_mic,
            d_model,
            nhead,
            dim_feedforward,
            kernel_size,
            n_blocks,
            n_mic_out,
            output_layers,
            masking,
            ffn_padding=ffn_padding,
        )

        if self.parallel_size <= 1:
            return

        self.tfl_blocks = nn.ModuleList(
            [
                ModelParallelTFLocoformerBlock(d_model, nhead, dim_feedforward, kernel_size, ffn_padding=ffn_padding)
                for _ in range(n_blocks)
            ]
        )

        for tfl in self.tfl_blocks:
            tfl.f_locoformer.compile()
            tfl.t_locoformer.compile()

        self.group = None
        self.rank = None

    def setup_dist(self):
        if self.parallel_size <= 1 or self.group is not None:
            return

        self.group, group_idx, self.sub_rank, global_rank = setup_dist_groups(self.parallel_size)

        logger.info(
            "Initialized process group: global_rank: %d, group_idx: %d, sub_rank: %d",
            global_rank,
            group_idx,
            self.sub_rank,
        )

    def forward(self, x: torch.Tensor) -> list[Result]:
        if self.parallel_size <= 1:
            return super().forward(x)

        if self.group is None:
            self.setup_dist()

        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        # encode
        with torch.autocast(x.device.type, enabled=False):
            h: torch.Tensor = self.encoder(torch.view_as_real(x))  # [T, B, F, D]

        if torch.is_autocast_enabled(x.device.type):
            h = h.to(torch.get_autocast_dtype(x.device.type))

        F_splits = [len(_) for _ in np.array_split(np.arange(F), self.parallel_size)]
        T_splits = [len(_) for _ in np.array_split(np.arange(T), self.parallel_size)]

        h = torch.split(h, T_splits, dim=0)[self.sub_rank].contiguous()  # [T', B, F, D]

        results = []
        for lidx, tfl in enumerate(self.tfl_blocks):
            # TF-Locoformer blocks
            h = tfl(h, F_splits, T_splits, self.group)

            # decode
            if lidx in self.output_layers:
                h_ = all_gather_concat(h, T_splits, self.group).contiguous()
                with torch.autocast("cuda", enabled=False):
                    results.append(self.head(h_.to(torch.float32), x, lidx))

        return results
