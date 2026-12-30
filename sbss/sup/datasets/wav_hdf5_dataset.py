# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

import torch
from torch.nn import functional as fn

from aiaccel.torch.datasets import CachedDataset, HDF5Dataset


class WavHDF5Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_path: Path | str,
        n_src: int | None = None,
        n_mic: int | None = None,
        randperm_mic: bool = True,
        duration: int | None = None,
        grp_list: Path | str | list[str] | None = None,
    ) -> None:
        super().__init__()

        self._dataset = CachedDataset(HDF5Dataset(dataset_path, grp_list))

        assert n_src is None or n_src > 0, "n_src must be positive integer or None"
        self.n_src = n_src
        self.n_mic = n_mic
        self.randperm_mic = randperm_mic
        self.duration = duration

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int):
        item = self._dataset[index]
        wav_mix = item["wav_mix"]
        wav_tgt = item["wav_tgt"]  # todo

        if self.n_src is not None:
            assert wav_tgt.shape[0] <= self.n_src

            swap = wav_tgt.new_zeros((self.n_src, wav_tgt.shape[1], wav_tgt.shape[2]))
            swap[: wav_tgt.shape[0]] = wav_tgt
            wav_tgt = swap

            src_act = torch.zeros(wav_tgt.shape[0], dtype=torch.bool)
            src_act[: item["wav_tgt"].shape[0]] = 1
        else:
            src_act = torch.ones(wav_tgt.shape[0], dtype=torch.bool)

        if self.n_mic is not None:
            wav_mix = wav_mix[: self.n_mic]
            wav_tgt = wav_tgt[:, : self.n_mic]

        if self.randperm_mic:
            order = torch.randperm(wav_mix.shape[0])

            wav_mix = wav_mix[order]
            wav_tgt = wav_tgt[:, order]

        if self.duration is not None:
            if wav_mix.shape[1] >= self.duration:
                offset = torch.randint(0, wav_mix.shape[1] - self.duration + 1, (1,)).item()

                wav_mix = wav_mix[:, offset : offset + self.duration]
                wav_tgt = wav_tgt[:, :, offset : offset + self.duration]
            else:
                pad_len = self.duration - wav_mix.shape[1]
                head_pad_len = torch.randint(0, pad_len + 1, (1,)).item()
                tail_pad_len = pad_len - head_pad_len

                wav_mix = fn.pad(wav_mix, (head_pad_len, tail_pad_len))
                wav_tgt = fn.pad(wav_tgt, (head_pad_len, tail_pad_len))

        wav_mix = wav_mix.contiguous()
        wav_tgt = wav_tgt.contiguous()

        return {"wav_mix": wav_mix, "wav_tgt": wav_tgt, "src_act": src_act}
