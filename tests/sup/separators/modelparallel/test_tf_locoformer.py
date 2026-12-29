# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import pytest

from sbss.sup.separators.modelparallel.tf_locoformer import ModelParallelTFLocoformer
from sbss.sup.separators.tf_locoformer import TFLocoformer


def _check_equivalence(rank: int, rendezvous: str, padding: str):
    torch.set_num_threads(1)

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        # Disable compilation to test the underlying model and collectives.
        with patch.object(nn.Module, "compile"):
            torch.manual_seed(42)
            kwargs = dict(
                n_src=2,
                n_mic=1,
                d_model=8,
                nhead=2,
                dim_feedforward=8,
                kernel_size=4,
                n_blocks=1,
                ffn_padding=padding,
            )
            reference = TFLocoformer(**kwargs)
            parallel = ModelParallelTFLocoformer(**kwargs, parallel_size=2)
            parallel.load_state_dict(reference.state_dict(), strict=True)

            model = DistributedDataParallel(parallel, broadcast_buffers=False)

            x = torch.randn(1, 1, 7, 8, dtype=torch.complex64)
            y_ref = reference(x)[-1].s
            y_mp = model(x)[-1].s
            torch.testing.assert_close(y_mp, y_ref, rtol=1e-4, atol=1e-5)

            y_ref.abs().square().mean().backward()
            y_mp.abs().square().mean().backward()
            for (name, p_ref), p_mp in zip(reference.named_parameters(), parallel.parameters(), strict=True):
                torch.testing.assert_close(p_mp.grad, p_ref.grad, rtol=1e-4, atol=1e-5, msg=name)

    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("padding", ["half", "full"])
def test_modelparallel_equivalence(tmp_path: Path, padding: str):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_check_equivalence, args=(rendezvous, padding), nprocs=2, join=True)
