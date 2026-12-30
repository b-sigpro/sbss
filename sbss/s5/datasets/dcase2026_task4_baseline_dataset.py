# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT


import torch
import torch.distributed as dist

from sbss.third.dcase2026_task4_baseline.dataset import DatasetS3


class DCASE2026Task4BaselineDataset(DatasetS3):
    def __getitem__(self, idx):
        item_orig = super().__getitem__(idx)

        item = {}
        item["wav_mix"] = item_orig["mixture"].to(torch.float32)
        item["wav_src"] = item_orig["dry_sources"].to(torch.float32)
        item["cls_tgt"] = item_orig["label_vector"].to(torch.float32)

        return item


class ModelParallelDCASE2026Task4BaselineDataset(DCASE2026Task4BaselineDataset):
    def __init__(self, *args, parallel_size: int = 1, **kwargs):
        super().__init__(*args, **kwargs)

        self.group_rank = dist.get_rank() % parallel_size

    def __getitem__(self, idx):
        if self.group_rank == 0:
            return super().__getitem__(idx)

        item = {}
        item["wav_mix"] = torch.empty([4, 32000 * 10], dtype=torch.float32)
        item["wav_src"] = torch.empty([self.n_sources, 1, 32000 * 10], dtype=torch.float32)
        item["cls_tgt"] = torch.empty([self.n_sources, 18], dtype=torch.float32)

        return item
