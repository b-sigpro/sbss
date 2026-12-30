# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
import json
from pathlib import Path


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    parser = ArgumentParser()
    parser.add_argument("inference_name", type=str)
    args = parser.parse_args()

    inference_path = dataset_path / args.inference_name

    title_texts = []
    score_texts = []
    for split in ["valid", "test"]:
        with open(inference_path / f"dev_set_{split}_results.json") as f:
            scores = json.load(f)

        title_texts += ["CAPI-SDRi", "Acc. (mix)", "Acc. (src)"]
        score_texts += [
            f"{scores['CAPI-SDRi']['mean']:.3f}",
            f"{scores['label_metrics']['accuracy_mix']:.3f}",
            f"{scores['label_metrics']['accuracy_src']:.3f}",
        ]

    print(", ".join(title_texts))
    print(", ".join(score_texts))


if __name__ == "__main__":
    main()
