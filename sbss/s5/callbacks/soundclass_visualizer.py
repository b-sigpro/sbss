# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from matplotlib import pyplot as plt
import numpy as np

import lightning as lt
from lightning.fabric.utilities.rank_zero import rank_zero_only


class SoundClassVisualizerCallback(lt.Callback):
    """Callback to visualize model predictions during training and validation.

    Args:
        label_names (list[str]): List of class labels.

    Methods:
        on_validation_start: Called when the validation loop starts. Plots class targets and predictions
            for the first sample in the dumped batch, and logs the figure to the experiment logger.
        on_validation_end: Called when the validation loop ends. Runs the same visualization
            as ``on_validation_start`` but with the "validation" tag.
    """

    def __init__(self, label_names: list[str]):
        self.label_names = np.asarray(label_names)

    @rank_zero_only
    def on_validation_start(self, trainer: lt.Trainer, pl_module: Any, tag: str = "training"):
        dump = getattr(pl_module, "dump", None)
        if dump is None:
            return

        cls_tgt = dump.cls_tgt[0].float().cpu().numpy()  # [N, C]
        cls_est = dump.cls_est[0].sigmoid().float().cpu().numpy()  # [N, C]

        class_indices = np.arange(len(self.label_names))

        fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)

        axs[0].imshow(cls_tgt, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axs[1].imshow(cls_est, aspect="auto", vmin=0, vmax=1, cmap="viridis")

        axs[-1].set_xticks(class_indices)
        axs[-1].set_xticklabels(self.label_names, rotation=45, ha="right", fontsize=10)

        fig.tight_layout(pad=0.3)
        pl_module.logger.experiment.add_figure(f"{tag}/cls", fig, global_step=trainer.global_step)
        plt.close(fig)

    def on_validation_end(self, trainer: lt.Trainer, pl_module: Any):
        self.on_validation_start(trainer, pl_module, tag="validation")
