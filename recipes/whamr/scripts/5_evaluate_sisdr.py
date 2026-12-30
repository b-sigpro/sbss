#! /usr/bin/env python3

# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import pickle as pkl

import numpy as np
from scipy.optimize import linear_sum_assignment

import torch

from aiaccel.config import prepare_config

import soundfile as sf

from sbss.common.functional.sdr import scale_invariant_signal_to_distortion_ratio


def evaluate_sisdr(est_filename: Path, src_path: Path, data: str):
    name = est_filename.name

    wav_src = torch.from_numpy(
        np.stack([sf.read(src_path / f"s{sidx}_anechoic" / name, always_2d=True)[0][:, 0] for sidx in (1, 2)])
    )
    wav_mix = torch.from_numpy(sf.read(src_path / data / name, always_2d=True)[0][:, 0])

    wav_est = sf.read(est_filename, always_2d=True)[0].T
    wav_est = torch.from_numpy(wav_est[np.argsort(np.mean(wav_est**2, axis=1))[-2:]])

    sisdr_mix = scale_invariant_signal_to_distortion_ratio(wav_mix, wav_src).numpy()

    pairwise_sisdr = scale_invariant_signal_to_distortion_ratio(wav_est[None, :, :], wav_src[:, None, :]).numpy()
    row_idx, col_idx = linear_sum_assignment(pairwise_sisdr, maximize=True)
    sisdr = pairwise_sisdr[row_idx, col_idx]

    return name, (sisdr, sisdr - sisdr_mix)


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    config = prepare_config(
        dataset_path / "config.yaml",
        print_config=True,
    )
    parser = ArgumentParser(description="SI-SDR evaluation")
    parser.add_argument("split", type=str)
    parser.add_argument("inference_name", type=str)
    parser.add_argument("--data", type=str, default="mix_both_reverb")

    args = parser.parse_args()

    sep_path = dataset_path / args.inference_name / args.split
    src_path = dataset_path / "data" / args.split

    est_filename_list = list(filter(lambda p: p.name not in config.blacklist, sep_path.glob("*.wav")))

    evaluate_sisdr_ = partial(evaluate_sisdr, src_path=src_path, data=args.data)

    torch.set_num_threads(1)

    with Pool() as p:
        scores = {}
        for idx, (key, values) in enumerate(p.imap_unordered(evaluate_sisdr_, est_filename_list)):
            scores[key] = values

            print(f"{key:>42s} ({idx:04d}) | " + ", ".join(map("{:+06.2f}".format, values[0])))

    print(f"Average SI-SDR: {np.mean([sisdr for sisdr, _ in scores.values()])}")
    print(f"Average SI-SDRi: {np.mean([sisdri for _, sisdri in scores.values()])}")

    with open(sep_path / "sisdr.pkl", "wb") as f:
        pkl.dump(scores, f)


if __name__ == "__main__":
    main()
