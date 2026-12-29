# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any, Literal

import matplotlib
from matplotlib import pyplot as plt

import torch

import lightning as lt
from lightning.fabric.utilities.rank_zero import rank_zero_only

matplotlib.use("Agg")


class SeparationVisualizerCallback(lt.Callback):
    def __init__(
        self,
        min_db: int = -80,
        vmax_mode: Literal["global", "local"] = "global",
    ):
        self.min_db = min_db

        self.vmax_mode = vmax_mode

    def calculate_logspec(self, x: torch.Tensor):
        return x.abs().clip(1e-8).log10().mul_(20).cpu().numpy()

    @rank_zero_only
    def on_validation_start(self, trainer: lt.Trainer, pl_module, split: str = "training"):  # type: ignore
        if not hasattr(pl_module, "snapshot") or pl_module.snapshot is None:
            return

        snapshot = pl_module.snapshot

        prefix = f"{split}/"
        if hasattr(snapshot, "data_name") and snapshot.data_name is not None:
            prefix += f"{snapshot.data_name}-"

        # B, *_ = snapshot.wav_src.shape
        # b = np.random.choice(B)
        b = 0

        logx = self.calculate_logspec(snapshot.batch.x[b, 0])

        s_tgt, _ = pl_module.stft(snapshot.batch.wav_tgt, scale=snapshot.batch.scale_mix)
        s_est, _ = pl_module.stft(snapshot.result.wav_est, scale=snapshot.batch.scale_mix)
        logs_tgt = self.calculate_logspec(s_tgt[b, :, 0])
        logs_est = self.calculate_logspec(s_est[b, :, 0])

        n_src = logs_tgt.shape[0]

        fig, axs = plt.subplots(1 + n_src, 2, figsize=[12, 1.5 * (1 + n_src)], sharex=True, sharey=True)

        xmax = logx.max()
        xmin = xmax + self.min_db

        for ax in axs[0]:
            ax.imshow(logx, origin="lower", aspect="auto", vmin=xmin, vmax=xmax)

        for n, (ax1, ax2) in enumerate(axs[1:]):
            vmax = xmax if self.vmax_mode == "global" else logs_tgt[n].max()
            ax1.imshow(logs_tgt[n], origin="lower", aspect="auto", vmin=vmax + self.min_db, vmax=vmax)

            vmax = xmax if self.vmax_mode == "global" else logs_est[n].max()
            ax2.imshow(logs_est[n], origin="lower", aspect="auto", vmin=vmax + self.min_db, vmax=vmax)

        fig.tight_layout(pad=0.1)
        pl_module.logger.experiment.add_figure(f"{prefix}sep", fig, global_step=trainer.global_step)
        plt.close(fig)

    def on_validation_end(self, trainer: lt.Trainer, pl_module: Any):
        self.on_validation_start(trainer, pl_module, split="validation")
