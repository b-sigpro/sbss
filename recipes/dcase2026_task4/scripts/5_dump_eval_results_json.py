# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
import json
from pathlib import Path

from omegaconf import OmegaConf as oc

from aiaccel.torch.lightning import load_checkpoint


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    parser = ArgumentParser()
    parser.add_argument("model_path", type=str)
    parser.add_argument("inference_path", type=Path)
    args, unk_args = parser.parse_known_args()

    mixture_dir = dataset_path / "data" / "eval_set" / "synthesized" / "eval" / "soundscape"
    result_path = dataset_path / args.inference_path / "eval_out"

    mixture_path_list = sorted(mixture_dir.glob("*.wav"))

    probabilities_list = []
    for mixture_path in mixture_path_list:
        probabilities_one = {}
        mixture_stem = mixture_path.stem
        probabilities_one["soundscape"] = str(mixture_stem)

        est_list = []
        for est_path in sorted((result_path).glob(f"{mixture_stem}_*.wav")):
            est_one = {}
            est_one["filename"] = str(est_path.name)
            est_one["label"] = str(est_path.stem).split("_")[-1]
            est_one["probability"] = 1.00
            est_list.append(est_one)
        probabilities_one["estimate"] = est_list
        probabilities_list.append(probabilities_one)

    results = {}
    results["probabilities"] = probabilities_list

    model, *_ = load_checkpoint(args.model_path, device="cpu", overwrite_config=oc.from_cli(unk_args))
    total_params = sum(p.numel() for p in model.parameters())

    results["nparams"] = total_params

    results["config"] = []

    with (args.inference_path / "eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
