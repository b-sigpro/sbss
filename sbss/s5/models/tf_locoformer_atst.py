# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT


from pathlib import Path

from einops import rearrange, repeat
import numpy as np

import torch  # noqa  # noqa
from torch import nn
from torch.nn import functional as fn

from einops.layers.torch import Rearrange
from torchaudio.transforms import InverseSpectrogram, Resample

from sbss.common.encoders.atst_frame import ATSTFrameModel
from sbss.s5.models.tf_locoformer import ModelParallelTFLocoformer, TFLocoformer
from sbss.sup.nn.distributed import all_gather_concat, swap_time_and_freq


class ATSTMixin:
    sub_rank: int

    def setup_atst(
        self,
        n_src: int,
        n_fft: int,
        n_mic: int,
        d_model: int,
        hop_length: int,
        sr: int,
        atstframe_path: Path,
        atst_layers: list[str],
        apply_atst_to_input: bool = False,
        atst_dropout: float = 0.0,
    ):
        self.istft = InverseSpectrogram(n_fft=n_fft, hop_length=hop_length)
        self.atstframe = ATSTFrameModel(atstframe_path, 1)

        self.atst_proj1 = nn.Sequential(
            nn.Linear(self.atstframe.atst.embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(atst_dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(atst_dropout),
            Rearrange("bn t d -> bn d t"),
        )

        self.atst_proj2 = nn.Sequential(
            Rearrange("bn d t -> bn t d"),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(atst_dropout),
        )
        self.apply_atst_to_input = apply_atst_to_input
        self.atst_resample = Resample(orig_freq=sr, new_freq=16000)

        self.atst_layers = atst_layers
        self.atst_proj3_dict = nn.ModuleDict(
            {
                str(layer): nn.Sequential(
                    Rearrange("(b n) t d -> b t (d n)", n=n_src),
                    nn.Linear(d_model * n_src, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                    nn.Dropout(atst_dropout),
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                    nn.Dropout(atst_dropout),
                )
                for layer in self.atst_layers
            }
        )
        if apply_atst_to_input:
            self.atst_layers.append("input")
            self.atst_proj3_dict["input"] = nn.Sequential(
                Rearrange("(b n) t d -> b t (d n)", n=n_mic),
                nn.Linear(d_model * n_mic, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(atst_dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(atst_dropout),
            )

    def _atst(self, s: torch.Tensor, h: torch.Tensor, proj_key: str) -> torch.Tensor:
        wav = rearrange(self.istft(s), "b n s -> (b n) s").contiguous()

        h_emb = self.atst_proj1(self.atstframe(self.atst_resample(wav)))
        h_emb = self.atst_proj2(fn.adaptive_avg_pool1d(h_emb, h.shape[0])).contiguous()
        h_emb = self.atst_proj3_dict[proj_key](h_emb)
        h_emb = repeat(h_emb, "b t d -> t b f d", f=h.shape[2]).contiguous()

        return h_emb + h

    def _atst_parallel(self, s: torch.Tensor, h: torch.Tensor, proj_key: str, N_splits, T_splits) -> torch.Tensor:
        """
        s: [B, N, F, T]
        """

        B, N, F, T = s.shape

        s = torch.split(s, N_splits, dim=1)[self.sub_rank].contiguous()  # N-parallel

        wav = rearrange(self.istft(s), "b n s -> (b n) s").contiguous()

        h_emb = self.atst_proj1(self.atstframe(self.atst_resample(wav)))
        h_emb = self.atst_proj2(fn.adaptive_avg_pool1d(h_emb, T)).contiguous()

        # N-parallel -> T-parallel
        h_emb = swap_time_and_freq(rearrange(h_emb, "(b n) t d -> t b n d", b=B), T_splits, N_splits, self.group)
        h_emb = rearrange(h_emb, "t b n d -> (b n) t d")

        h_emb = self.atst_proj3_dict[proj_key](h_emb)
        h_emb = repeat(h_emb, "b t d -> t b f d", f=F).contiguous()

        return h_emb + h


class TFLocoformerATST(ATSTMixin, TFLocoformer):
    def __init__(
        self,
        n_src: int,
        n_class: int,
        n_mic: int,
        n_fft: int,
        hop_length: int,
        sr: int,
        atstframe_path: Path,
        atst_layers: list[str],
        apply_atst_to_input: bool = False,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        n_blocks: int = 6,
        n_mic_out: int | None = None,
        output_layers: list[int] | None = None,
        masking: bool = False,
        use_glu: bool = True,
        atst_dropout: float = 0.0,
    ):
        super().__init__(
            n_src=n_src,
            n_class=n_class,
            n_mic=n_mic,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
            n_mic_out=n_mic_out,
            output_layers=output_layers,
            masking=masking,
            use_glu=use_glu,
        )

        self.setup_atst(
            n_src=n_src,
            n_fft=n_fft,
            n_mic=n_mic,
            hop_length=hop_length,
            sr=sr,
            atstframe_path=atstframe_path,
            atst_layers=atst_layers,
            apply_atst_to_input=apply_atst_to_input,
            d_model=d_model,
            atst_dropout=atst_dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        with torch.autocast("cuda", enabled=False):
            h = self.encoder(torch.view_as_real(x))

        if self.apply_atst_to_input:
            h = self._atst(x.detach(), h, "input")

        results = []
        for lidx, tfl in enumerate(self.tfl_blocks):
            h = tfl(h)

            if lidx in self.output_layers:
                with torch.autocast("cuda", enabled=False):
                    result = self._apply_head(h, x)
                    results.append(result)

                if lidx in self.atst_layers:
                    s, *_ = result
                    h = self._atst(s[:, :, 0, :, :].detach(), h, str(lidx))

        return *results[-1], results


class ModelParallelTFLocoformerATST(ATSTMixin, ModelParallelTFLocoformer):
    def __init__(
        self,
        n_src: int,
        n_class: int,
        n_mic: int,
        n_fft: int,
        hop_length: int,
        sr: int,
        atstframe_path: Path,
        atst_layers: list[str],
        apply_atst_to_input: bool = False,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 384,
        kernel_size: int = 4,
        n_blocks: int = 6,
        n_mic_out: int | None = None,
        output_layers: list[int] | None = None,
        masking: bool = False,
        use_glu: bool = True,
        parallel_size: int = 1,
        atst_dropout: float = 0.0,
    ):
        super().__init__(
            n_src=n_src,
            n_class=n_class,
            n_mic=n_mic,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            kernel_size=kernel_size,
            n_blocks=n_blocks,
            n_mic_out=n_mic_out,
            output_layers=output_layers,
            masking=masking,
            use_glu=use_glu,
            parallel_size=parallel_size,
        )

        self.setup_atst(
            n_src=n_src,
            n_fft=n_fft,
            n_mic=n_mic,
            hop_length=hop_length,
            sr=sr,
            atstframe_path=atstframe_path,
            apply_atst_to_input=apply_atst_to_input,
            atst_layers=atst_layers,
            d_model=d_model,
            atst_dropout=atst_dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.parallel_size <= 1:
            return TFLocoformerATST.forward(self, x)  # type: ignore

        B, M, F, T = x.shape
        assert self.n_mic == M, f"Expected number of microphones: {self.n_mic}, but got {M}"

        F_splits = [len(_) for _ in np.array_split(np.arange(F), self.parallel_size)]
        T_splits = [len(_) for _ in np.array_split(np.arange(T), self.parallel_size)]
        M_splits = [len(_) for _ in np.array_split(np.arange(M), self.parallel_size)]
        N_splits = [len(_) for _ in np.array_split(np.arange(self.n_src), self.parallel_size)]

        with torch.autocast("cuda", enabled=False):
            h = self.encoder(torch.view_as_real(x))

        if h.is_cuda and torch.is_autocast_enabled("cuda"):
            h = h.to(torch.get_autocast_dtype("cuda"))

        h = torch.split(h, T_splits, dim=0)[self.sub_rank].contiguous()

        if self.apply_atst_to_input:
            h = self._atst_parallel(x.detach(), h, "input", M_splits, T_splits)

        results = []
        for lidx, tfl in enumerate(self.tfl_blocks):
            h = tfl(h, F_splits, T_splits, self.group)

            if lidx in self.output_layers:
                h_ = all_gather_concat(h, T_splits, self.group).contiguous()
                with torch.autocast("cuda", enabled=False):
                    result = self._apply_head(h_.to(torch.float32), x)
                    results.append(result)

                if lidx in self.atst_layers:
                    s, *_ = result
                    h = self._atst_parallel(s[:, :, 0, :, :].detach(), h, str(lidx), N_splits, T_splits)

        return *results[-1], results
