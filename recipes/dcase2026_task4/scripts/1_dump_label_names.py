# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from pathlib import Path

from sbss.third.dcase2026_task4_baseline.utils import LABELS
import yaml


def main():
    script_path = Path(__file__)
    dataset_path = script_path.parent.parent

    dst_path = dataset_path / "metadata" / "label_names.yaml"

    dst_path.parent.mkdir(exist_ok=True, parents=True)

    data = {"label_names": LABELS["dcase2026t4"]}

    with dst_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    main()
