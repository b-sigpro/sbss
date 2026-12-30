# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import logging

from einops import rearrange, repeat
import numpy as np

import torch  # noqa  # noqa
from torch import nn
import torch.distributed as dist

from einops.layers.torch import Rearrange, Reduce

from sbss.common.utils.setup_dist_groups import setup_dist_groups
from sbss.sup.nn.distributed import all_gather_concat
from sbss.sup.separators.modelparallel.tf_locoformer import ModelParallelTFLocoformerBlock
from sbss.sup.separators.tf_locoformer import TFLocoformerBlock

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class TFLocoformer(nn.Module):
    def __init__(
        self,
        n_src: int,
        n_class: int,
        n_mic: int,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        n_blocks: int = 6,
        n_mic_out: int | None = None,
        output_layers: list[int] | None = None,
        masking: bool = False,
        use_glu: bool = True,
    ):
        super().__init__()

        self.n_src = n_src
        self.n_mic = n_mic
        self.n_mic_out = n_mic if n_mic_out is None else n_mic_out
        self.masking = masking
        self.use_glu = use_glu

        self.output_layers = [n_blocks - 1] if output_layers is None else output_layers
        self.output_layers.sort()

        self.encoder = nn.Sequential(
            Rearrange("b m f t d -> b (m d) f t"),
            nn.Conv2d(n_mic * 2, d_model, (3, 3), padding=(1, 1)),
            nn.GroupNorm(1, d_model),
            Rearrange("b d f t -> t b f d"),
        )

        self.tfl_blocks = nn.ModuleList(
            [TFLocoformerBlock(d_model, nhead, dim_feedforward, kernel_size) for _ in range(n_blocks)]
        )

        for tfl in self.tfl_blocks:
            tfl.compile()

        if self.use_glu:
            self.decoder = nn.ConvTranspose2d(d_model, 2 * n_src * self.n_mic_out * 2, (3, 3), padding=(1, 1))
            self.decoder_post = nn.GLU(dim=1)
        else:
            self.decoder = nn.ConvTranspose2d(d_model, n_src * self.n_mic_out * 2, (3, 3), padding=(1, 1))

        self.class_head = nn.Sequential(
            Rearrange("t b f d -> b f t d"),
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            Reduce("b f t d -> b d", "mean"),
            nn.Linear(dim_feedforward, n_src * n_class),
            Rearrange("b (n c) -> b n c", n=n_src),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        with torch.autocast("cuda", enabled=False):
            h = self.encoder(torch.view_as_real(x))  # [T, B, F, D]

        results = []
        for lidx, tfl in enumerate(self.tfl_blocks):
            h = tfl(h)

            if lidx in self.output_layers:
                with torch.autocast("cuda", enabled=False):
                    results.append(self._apply_head(h, x))

        return *results[-1], results

    def _signal_head(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        T, B, F, D = h.shape

        h_ = self.decoder(rearrange(h, "t b f d -> b d f t"), [B, 2 * self.n_src * self.n_mic_out * 2, F, T])
        if self.use_glu:
            h_ = self.decoder_post(h_)  # [B, N, F, M, T, 2]
        h_ = rearrange(h_, "b (n m d) f t -> b n m f t d", n=self.n_src, m=self.n_mic_out, d=2)
        y_ = torch.view_as_complex(h_.to(torch.float32).contiguous())

        s = y_ * repeat(x, "b m f t -> b n m f t", n=self.n_src) if self.masking else y_

        return s

    def _apply_head(self, h: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self._signal_head(h, x)

        c = self.class_head(h)

        return (s.contiguous(), c.contiguous())


class ModelParallelTFLocoformer(TFLocoformer):
    def __init__(
        self,
        *args,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        n_blocks: int = 6,
        parallel_size: int = 1,
        **kwargs,
    ):
        super().__init__(
            *args,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
            **kwargs,
        )

        self.parallel_size = parallel_size

        if self.parallel_size <= 1:
            return

        self.tfl_blocks = nn.ModuleList(
            [ModelParallelTFLocoformerBlock(d_model, nhead, dim_feedforward, kernel_size) for _ in range(n_blocks)]
        )

        for tfl in self.tfl_blocks:
            tfl.compile()

        self.group: dist.ProcessGroup | None = None
        self.rank: int | None = None

    def setup_dist(self):
        self.group, group_idx, self.sub_rank, global_rank = setup_dist_groups(self.parallel_size)

        logger.info(
            "Initialized process group: global_rank: %d, group_idx: %d, sub_rank: %d",
            global_rank,
            group_idx,
            self.sub_rank,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.parallel_size <= 1:
            return super().forward(x)

        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        # encode
        with torch.autocast("cuda", enabled=False):
            h: torch.Tensor = self.encoder(torch.view_as_real(x))  # [T, B, F, D]

        if h.is_cuda and torch.is_autocast_enabled("cuda"):
            h = h.to(torch.get_autocast_dtype("cuda"))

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
                    results.append(self._apply_head(h_.to(torch.float32), x))

        return *results[-1], results
