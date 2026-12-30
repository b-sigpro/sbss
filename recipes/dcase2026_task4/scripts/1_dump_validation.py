# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf as oc

from tqdm import tqdm

import soundfile as sf


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    sr = 32000

    conf = oc.create(
        {
            "dataset": {
                "_target_": "sbss.third.dcase2026_task4_baseline.dataset.DatasetS3",
                "_convert_": "partial",
                "config": {
                    "mode": "metadata",
                    "metadata_list": f"{str(dataset_path)}/data/dev_set/metadata/valid.json",
                    "fg_return": {
                        "dry": True,
                        "dry_channel": 0,
                        "metadata": True,
                    },
                    "sr": sr,
                },
                "n_sources": 5,
                "label_set": "dcase2026t4",
                "return_source": True,
                "label_vector_mode": "stack",
                "silence_label_mode": "zeros",
                "return_meta": True,
            }
        }
    )
    dataset = instantiate(conf.dataset)

    dst_path = dataset_path / "data.generated" / "valid"

    soundscape_path = dst_path / "soundscape"
    soundscape_path.mkdir(parents=True, exist_ok=True)

    oracle_dst_path = dst_path / "oracle_target"
    oracle_dst_path.mkdir(parents=True, exist_ok=True)

    for sample_id in tqdm(range(len(dataset)), desc="dump dataset"):
        item = dataset[sample_id]
        file_id = f"valid_{sample_id:04d}"

        wav_mix = item["mixture"].detach().cpu().numpy()
        sf.write(soundscape_path / f"{file_id}.wav", wav_mix.T, sr, "FLOAT")

        wav_src = item["dry_sources"]
        labels = item["label"]

        for source_id in range(wav_src.shape[0]):
            class_name = labels[source_id]

            if class_name == "silence":
                continue

            wav = wav_src[source_id, 0].detach().cpu().numpy()

            sf.write(oracle_dst_path / f"{file_id}_{source_id}_{class_name}.wav", wav, sr, "FLOAT")


if __name__ == "__main__":
    main()
