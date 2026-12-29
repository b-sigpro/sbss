#! /usr/bin/env python3

# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from pathlib import Path
import pickle as pkl

import numpy as np

from aiaccel.config import prepare_config


def main():
    dataset_path = Path(__file__).parent.parent
    config = prepare_config(dataset_path / "config.yaml")

    parser = ArgumentParser()
    parser.add_argument("inference_name", type=str)
    args = parser.parse_args()

    title_texts = []
    score_texts = []
    for split in ["cv", "tt"]:
        sep_path = Path.cwd() / "results" / args.inference_name / split

        if (n_separated := len(list(sep_path.glob("*.wav")))) != config.n_mixtures[split]:
            raise ValueError(f"{split}: expected {config.n_mixtures[split]} estimated WAV files, got {n_separated}")

        # sdr
        title_texts.extend(["  SDR", " SDRi"])

        with open(sep_path / "sdr.pkl", "rb") as f:
            scores = pkl.load(f)

        avg_sdr = np.mean([sdr for sdr, _, _, _ in scores.values()])
        avg_sdri = np.mean([sdri for _, _, _, sdri in scores.values()])

        score_texts.extend([f"{avg_sdr:5.2f}", f"{avg_sdri:5.2f}"])

        # si-sdr
        title_texts.extend(["SI-SDR", "SI-SDRi"])

        with open(sep_path / "sisdr.pkl", "rb") as f:
            scores = pkl.load(f)

        avg_sisdr = np.mean([sisdr for sisdr, _ in scores.values()])
        avg_sisdri = np.mean([sisdri for _, sisdri in scores.values()])

        score_texts.extend([f"{avg_sisdr:6.2f}", f"{avg_sisdri:7.2f}"])

    print(", ".join(title_texts))
    print(", ".join(score_texts))


if __name__ == "__main__":
    main()
