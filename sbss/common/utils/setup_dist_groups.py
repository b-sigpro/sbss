# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch.distributed as dist


def setup_dist_groups(parallel_size: int):
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()

    assert world_size % parallel_size == 0

    num_groups = world_size // parallel_size

    group, group_idx, sub_rank = None, None, None
    for group_idx_ in range(num_groups):
        ranks_ = [group_idx_ * parallel_size + i for i in range(parallel_size)]

        group_ = dist.new_group(ranks=ranks_)

        if global_rank in ranks_:
            group = group_
            group_idx = group_idx_
            sub_rank = global_rank - group_idx * parallel_size

    assert group is not None and group_idx is not None and sub_rank is not None

    return group, group_idx, sub_rank, global_rank
