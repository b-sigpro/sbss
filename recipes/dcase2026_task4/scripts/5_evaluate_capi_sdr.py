# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from pathlib import Path

from sbss.third.dcase2026_task4_baseline.evaluation.evaluate import Evaluator
import yaml


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    parser = ArgumentParser()
    parser.add_argument("inference_name", type=str)
    parser.add_argument("split", type=str)
    args = parser.parse_args()

    if args.split == "valid":
        src_path = Path.cwd() / "data.generated" / args.split
    elif args.split == "test":
        src_path = Path.cwd() / "data" / "dev_set" / "synthesized" / args.split
    else:
        raise ValueError()

    inference_path = dataset_path / args.inference_name
    est_path = inference_path / f"{args.split}_out"

    # make config for baseline's evaluator
    config = {
        "dataset": {
            "module": "sbss.third.dcase2026_task4_baseline.dataset",
            "main": "DatasetS3",
            "args": {
                "config": {
                    "mode": "waveform",
                    "soundscape_dir": str(src_path / "soundscape"),
                    "oracle_target_dir": str(src_path / "oracle_target"),
                    "estimate_target_dir": str(est_path),
                    "sr": 32000,
                },
                "n_sources": 5,
                "label_set": "dcase2026t4",
                "return_source": True,
                "label_vector_mode": "stack",
                "silence_label_mode": "onehot",
                "return_meta": False,
            },
        }
    }

    # save config
    metadata_path = inference_path / f"_dev_set_{args.split}.yaml"
    with metadata_path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    # eval
    Evaluator(
        str(metadata_path),
        result_dir=str(inference_path),
        result_filename=f"dev_set_{args.split}_results.json",
        use_cpu=True,
    ).evaluate()


if __name__ == "__main__":
    main()
