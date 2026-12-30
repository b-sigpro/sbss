# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from argparse import ArgumentParser
from pathlib import Path

from omegaconf import OmegaConf as oc

import torch

from aiaccel.torch.lightning import load_checkpoint
from aiaccel.torch.pipelines import BasePipeline, reorder_fields
import attrs

import soundfile as sf

from sbss.sup.tasks.sup_task import Result


@attrs.define(slots=False, field_transformer=reorder_fields)
class SeparatePipeline(BasePipeline):
    model_path: str  # type: ignore

    device: str = "cuda"
    out_ch: int = 0
    max_n_mic: int = -1
    restore_scale: bool = False

    overwrite_config: list[str] | None = None

    src_ext: str = "wav"
    dst_ext: str = "wav"

    @classmethod
    def _prepare_parser(cls, fields: list[attrs.Attribute]) -> ArgumentParser:
        return super()._prepare_parser([f for f in fields if f.name != "overwrite_config"])

    @classmethod
    def _process_unk_args(
        cls,
        unk_args: list[str],
        kwargs: dict[str, Any],
        parser: ArgumentParser,
    ) -> dict[str, Any]:
        return kwargs | {"overwrite_config": oc.from_cli(unk_args)}

    def setup(self):
        self.model, self.config = load_checkpoint(
            self.model_path,
            device=self.device,
            overwrite_config=self.overwrite_config,
        )
        self.model.eval()

        # print_config(self.config)

    def __call__(self, wav: torch.Tensor) -> Result:
        return self.model(wav)

    @torch.inference_mode()
    def process_one(self, src_filename: Path, dst_filename: Path) -> None:
        wav_mix, sr = sf.read(src_filename, dtype="float32", always_2d=True)
        if self.max_n_mic > 0:
            wav_mix = wav_mix[:, : self.max_n_mic]

        wav_mix = torch.from_numpy(wav_mix.T).unsqueeze(0).to(self.device)
        assert sr == self.config.sr, f"Sample rate mismatch: {sr} != {self.config.sr}"

        with torch.autocast(wav_mix.device.type, dtype=torch.bfloat16, enabled=True):
            wav_est = self(wav_mix).wav_est.squeeze(0)[:, self.out_ch]

        if self.restore_scale:
            scale_numer = torch.einsum("nt,t->n", wav_est, wav_mix[0, 0])
            scale_denom = torch.einsum("nt,nt->n", wav_est, wav_est).clip(1e-8)

            wav_est = wav_est * (scale_numer / scale_denom)[:, None]

        sf.write(dst_filename, wav_est.cpu().numpy().T, sr, "FLOAT")


if __name__ == "__main__":
    SeparatePipeline.main()
