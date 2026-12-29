#! /usr/bin/env python3

# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from aiaccel.config import prepare_config


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    config = prepare_config(
        dataset_path / "config.yaml",
        print_config=True,
    )

    whamr_path = Path(config.path.whamr)

    for split in ["tr", "cv", "tt"]:
        split_path = dataset_path / "data" / split
        split_path.mkdir(exist_ok=True, parents=True)

        for src in [
            "mix_both_anechoic",
            "mix_both_reverb",
            "mix_clean_anechoic",
            "mix_clean_reverb",
            "mix_single_anechoic",
            "mix_single_reverb",
            "noise",
            "s1_anechoic",
            "s1_reverb",
            "s2_anechoic",
            "s2_reverb",
        ]:
            (split_path / src).symlink_to(whamr_path / split / src)


if __name__ == "__main__":
    main()
