# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from argparse import ArgumentParser
from pathlib import Path

from omegaconf import OmegaConf as oc

import numpy as np

import torch

from aiaccel.torch.lightning import load_checkpoint
from aiaccel.torch.pipelines import BasePipeline, reorder_fields
import attrs

import soundfile as sf


@attrs.define(slots=False, field_transformer=reorder_fields)
class SeparatePipeline(BasePipeline):
    model_path: str  # type: ignore

    threshold: float = 0.5
    max_n_src: int = None  # type: ignore

    dump_path: Path = None  # type: ignore

    overwrite_config: list[str] | None = None

    src_ext: str = "wav"
    dst_ext: str = "wav"

    device: str = "cuda"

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

        if self.dump_path is not None:
            self.dump_path.mkdir(exist_ok=True)

    def __call__(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(wav)

    @torch.inference_mode()
    def process_one(self, src_filename: Path, dst_filename: Path) -> None:
        wav_mix, sr = sf.read(src_filename, dtype="float32")

        wav_mix = torch.from_numpy(wav_mix.T).unsqueeze(0).to(self.device)
        assert sr == self.config.sr, f"Sample rate mismatch: {sr} != {self.config.sr}"

        wav_est, cls_est, *_ = self(wav_mix)

        wav_est, cls_est = [_.squeeze(0).cpu() for _ in [wav_est, cls_est]]
        wav_est = wav_est.numpy()  # [N, M, T]
        cls_est = cls_est.sigmoid().numpy()  # [N, C]

        score = cls_est.max(axis=-1)
        for sidx in np.argsort(score)[::-1][: self.max_n_src]:
            if score[sidx] < self.threshold:
                break

            lidx = int(cls_est[sidx].argmax())

            name = f"{dst_filename.stem}_{sidx}_{self.config.label_names[lidx]}.wav"
            sf.write(dst_filename.with_name(name), wav_est[sidx], sr, subtype="FLOAT")

        if self.dump_path is not None:
            pass


if __name__ == "__main__":
    SeparatePipeline.main()
