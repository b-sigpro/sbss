# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch
import torch.distributed as dist


class _SwapTimeAndFreq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, F_splits: list[int], T_splits: list[int], group: dist.ProcessGroup | None = None):
        _, B, _, D = h.shape

        rank = dist.get_rank(group)

        send_chunks = torch.split(h, F_splits, dim=0)
        send = torch.cat([c.reshape(-1) for c in send_chunks], dim=0)

        send_sizes = [c.numel() for c in send_chunks]
        recv_sizes = [F_splits[rank] * B * T_ * D for T_ in T_splits]

        resv = h.new_empty(sum(recv_sizes))
        dist.all_to_all_single(resv, send, output_split_sizes=recv_sizes, input_split_sizes=send_sizes, group=group)

        resv_chunks = torch.split(resv, recv_sizes, dim=0)
        out = torch.cat([c.view(F_splits[rank], B, -1, D) for c in resv_chunks], dim=2)

        # save context
        ctx.B, ctx.D = B, D
        ctx.F_splits, ctx.T_splits = F_splits, T_splits
        ctx.group = group
        ctx.rank = rank

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        B, D = ctx.B, ctx.D
        F_splits, T_splits = ctx.F_splits, ctx.T_splits
        group = ctx.group
        rank = ctx.rank

        send_chunks = torch.split(grad_out, T_splits, dim=2)
        send = torch.cat([c.reshape(-1) for c in send_chunks], dim=0)

        send_sizes = [c.numel() for c in send_chunks]
        recv_sizes = [F_ * B * T_splits[rank] * D for F_ in F_splits]

        resv = grad_out.new_empty(sum(recv_sizes))
        dist.all_to_all_single(resv, send, output_split_sizes=recv_sizes, input_split_sizes=send_sizes, group=group)

        resv_chunks = torch.split(resv, recv_sizes, dim=0)
        out = torch.cat([c.view(-1, B, T_splits[rank], D) for c in resv_chunks], dim=0)

        return out, None, None, None


class _AllGatherConcat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, T_splits: list[int], group: dist.ProcessGroup | None = None):
        _, B, F, D = h.shape

        resv = list(torch.split(h.new_empty((sum(T_splits), B, F, D)), T_splits, dim=0))
        dist.all_gather(resv, h.contiguous(), group=group)

        out = torch.cat(resv, dim=0)

        # save context
        ctx.T_splits = T_splits
        ctx.group = group
        ctx.rank = dist.get_rank(group)

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        send = list(torch.split(grad_out.contiguous(), ctx.T_splits, dim=0))
        send = torch.cat([_.reshape(-1) for _ in send], dim=0)

        B, F, D = grad_out.shape[1:]
        elem = B * F * D

        input_split_sizes = [_ * elem for _ in ctx.T_splits]
        output_split_sizes = [ctx.T_splits[ctx.rank] * elem for _ in ctx.T_splits]

        resv = grad_out.new_empty(sum(output_split_sizes))
        dist.all_to_all_single(
            resv,
            send,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=ctx.group,
        )

        resv = resv.view(len(ctx.T_splits), ctx.T_splits[ctx.rank], B, F, D)
        resv = resv.sum(dim=0)

        return resv, None, None


def swap_time_and_freq(
    h: torch.Tensor,
    F_splits: list[int],
    T_splits: list[int],
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """
    A method to swap time and frequency dimensions across multiple processes.

    Args:
        h (torch.Tensor): Input tensor of shape [F, B, T, D].
        F_splits (list[int]): List of frequency splits for each process.
        T_splits (list[int]): List of time splits for each process.
        group (dist.ProcessGroup, optional): The process group for communication. Defaults to None.

    Usage:
        h_: [F', B, T, D] = swap_time_and_freq(h, F_splits, T_splits, group)
    """
    return _SwapTimeAndFreq.apply(h, F_splits, T_splits, group)


def all_gather_concat(
    h: torch.Tensor,
    T_splits: list[int],
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """
    A method to gather and concatenate tensors across multiple processes along the time dimension.

    Args:
        h (torch.Tensor): Input tensor of shape [T, B, F, D].
        T_splits (list[int]): List of time splits for each process.
        group (dist.ProcessGroup, optional): The process group for communication. Defaults to None.

    Usage:
      h_: [sum(T_splits), B, F, D] = gather_concat(h, T_splits, group)
    """
    return _AllGatherConcat.apply(h, T_splits, group)
