# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT


import torch

from aiaccel.torch.functional import linear_sum_assignment

from sbss.sup.tasks.sup_task import Batch, Result, SupervisedTask


class PITTask(SupervisedTask):
    def _process_batch(self, batch: Batch) -> list[Result]:
        results = super()._process_batch(batch)

        for i, result in enumerate(results):
            cost: torch.Tensor = self.criterion.pairwise_cost(result.detach(), batch)  # type: ignore
            _, permutation = linear_sum_assignment(cost.detach())

            results[i] = result.permute(permutation)

        return results
