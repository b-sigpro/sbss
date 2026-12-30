#! /usr/bin/env python3

# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from aiaccel.torch.h5py.hdf5_writer import HDF5Writer

import soundfile as sf


class SupervisedHDF5Writer(HDF5Writer[Path, None]):
    def __init__(self, split: str, dataset_path: Path, data: str):
        super().__init__()

        self.split = split
        self.dataset_path = dataset_path
        self.split_path = self.dataset_path / "data" / self.split

        self.data = data

    def prepare_globals(self) -> tuple[list[Path], None]:
        wav_filename_list = list((self.split_path / self.data).glob("*.wav"))
        wav_filename_list.sort(key=lambda x: x.stat().st_size)

        return wav_filename_list, None

    def prepare_group(
        self,
        item: Path,
        context: None,
    ) -> dict[str, dict[str, np.ndarray]]:
        wav_filename = item

        wav_mix, sr = sf.read(wav_filename, dtype="float32", always_2d=True)

        duration, n_mic = wav_mix.shape

        wav_tgt_list = []
        for ii in range(2):  # todo: use config
            src_filename = self.split_path / f"s{ii + 1}_anechoic" / wav_filename.name

            wav_tgt_, _ = sf.read(src_filename, dtype="float32", always_2d=True)
            wav_tgt_list.append(wav_tgt_.T)
        wav_tgt = np.stack(wav_tgt_list, 0)

        return {
            wav_filename.name: {
                "wav_mix": wav_mix.T,
                "wav_tgt": wav_tgt,
            }
        }


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    parser = ArgumentParser()
    parser.add_argument("split", type=str)
    parser.add_argument("--data", type=str, default="mix")
    parser.add_argument("--parallel", action="store_true")
    args, unk_args = parser.parse_known_args()

    args_str = f"{args.data}.{args.split}"

    # write HDF5 file
    hdf_filename = dataset_path / "hdf5" / f"supervised.{args_str}.hdf5"
    hdf_filename.unlink(missing_ok=True)

    writer = SupervisedHDF5Writer(args.split, dataset_path, args.data)
    writer.write(hdf_filename, parallel=args.parallel)


if __name__ == "__main__":
    main()
