# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from einops import repeat

import torch
from torch import nn

from sbss.third.atst_frame.embedding import load_model


class ATSTFrameModel(nn.Module):
    def __init__(
        self,
        checkpoint_path: str | Path,
        n_blocks: int = 12,
    ):
        super().__init__()

        self.atst = load_model(str(checkpoint_path))

        self.n_blocks = n_blocks

        for param in self.atst.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.atst.transform(wav)
        mel = mel.unsqueeze(1)

        length = torch.tensor(mel.shape[-1], device=mel.device)
        length = repeat(length, " -> b", b=mel.shape[0])

        return self.atst.get_intermediate_layers(mel, length, n=self.n_blocks, scene=False)  # [B, T, n * D]
