#! /usr/bin/env python3

# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from functools import partial
from multiprocessing import Pool
import os
from pathlib import Path
import pickle as pkl
import warnings

import numpy as np

from aiaccel.config import prepare_config
from mir_eval.separation import bss_eval_sources

import soundfile as sf

warnings.simplefilter(action="ignore", category=FutureWarning)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


def evaluate_sdr(est_filename: Path, src_path: Path, data: str):
    name = est_filename.name

    wav_src = []
    for sidx in (1, 2):
        wav, _ = sf.read(src_path / f"s{sidx}_anechoic" / name, always_2d=True)

        wav_src.append(wav[:, 0])
    wav_src = np.stack(wav_src, axis=0)

    wav_mix_, _ = sf.read(src_path / data / name, always_2d=True)
    wav_mix = np.zeros_like(wav_src)
    wav_mix[:] = wav_mix_[None, :, 0]

    # sdr_mix
    sdr_mix, *_ = bss_eval_sources(wav_src, wav_mix, compute_permutation=False)

    # sdr
    wav_est = sf.read(est_filename, always_2d=True)[0].T
    wav_est = wav_est[np.argsort(np.mean(wav_est**2, axis=1))[-2:]]

    try:
        sdr, sir, sar, _ = bss_eval_sources(wav_src, wav_est)
    except ValueError as err:
        print(f"Value Error: {err}")

        nans = np.full(wav_est.shape[0], np.nan)

        return name, (nans.copy(), nans.copy(), nans.copy(), nans.copy())
    else:
        return name, (sdr, sir, sar, sdr - sdr_mix)


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    config = prepare_config(
        dataset_path / "config.yaml",
        print_config=True,
    )
    parser = ArgumentParser(description="SDR evaluation")
    parser.add_argument("split", type=str)
    parser.add_argument("inference_name", type=str)
    parser.add_argument("--data", type=str, default="mix_both_reverb")

    args = parser.parse_args()

    sep_path = dataset_path / args.inference_name / args.split
    src_path = dataset_path / "data" / args.split

    est_filename_list = list(filter(lambda p: p.name not in config.blacklist, sep_path.glob("*.wav")))

    evaluate_sdr_ = partial(evaluate_sdr, src_path=src_path, data=args.data)

    with Pool() as p:
        scores = {}
        for idx, (key, values) in enumerate(p.imap_unordered(evaluate_sdr_, est_filename_list)):
            scores[key] = values

            utt_name = f"{key}"
            if not np.isnan(values[0]).any():
                print(f"{utt_name:>42s} ({idx:04d}) | " + ", ".join(map("{:+06.2f}".format, values[0])))
            else:
                print(f"{utt_name:>42s} ({idx:04d}) | nan error")

    print(f"Average SDR: {np.mean([sdr for sdr, _, _, _ in scores.values()])}")
    print(f"Average SDRi: {np.mean([sdri for _, _, _, sdri in scores.values()])}")

    with open(sep_path / "sdr.pkl", "wb") as f:
        pkl.dump(scores, f)


if __name__ == "__main__":
    main()
