# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

import matplotlib
from matplotlib import pyplot as plt

import lightning as lt
from lightning.fabric.utilities.rank_zero import rank_zero_only
from torchaudio.transforms import Spectrogram

matplotlib.use("Agg")


class SeparationVisualizerCallback(lt.Callback):
    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        min_db: int = -80,
    ):
        self.stft = Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2)
        self.min_db = min_db

    @rank_zero_only
    def on_validation_start(self, trainer: lt.Trainer, pl_module: Any, tag: str = "training"):
        if not hasattr(pl_module, "dump"):
            return

        dump = pl_module.dump

        prefix = f"{tag}"
        if hasattr(dump, "data_name"):
            prefix += f"/{dump.data_name}"

        # B, *_ = dump.wav_src.shape
        # b = np.random.choice(B)
        b = 0

        x = self.stft(dump.wav_mix[b].cpu()).clip(1e-8).log10().mul_(10).numpy()

        s_ora = self.stft(dump.wav_src[b].cpu()).clip(1e-8).log10().mul_(10).numpy()
        s_est = self.stft(dump.wav_est[b].cpu()).clip(1e-8).log10().mul_(10).numpy()

        n_src = s_ora.shape[0]

        fig, axs = plt.subplots(1 + n_src, 2, figsize=[12, 1.5 * (1 + n_src)], sharex=True, sharey=True)

        vmax = x.max()
        vmin = vmax + self.min_db

        for ax in axs[0]:
            ax.imshow(x, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)

        for n, (ax1, ax2) in enumerate(axs[1:]):
            ax1.imshow(s_ora[n], origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
            ax2.imshow(s_est[n], origin="lower", aspect="auto", vmin=vmin, vmax=vmax)

        fig.tight_layout(pad=0.1)
        pl_module.logger.experiment.add_figure(f"{prefix}/sep", fig, global_step=trainer.global_step)
        plt.close(fig)

    def on_validation_end(self, trainer: lt.Trainer, pl_module: Any):
        self.on_validation_start(trainer, pl_module, tag="validation")
