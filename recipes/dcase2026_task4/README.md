# DCASE 2026 Task 4

## Overview

This recipe provides the end-to-end S5 system based on TF-Locoformer and ATST-Frame used in the [DCASE 2026 Challenge Task 4 submission](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Bando_140_t4.pdf).

> [!IMPORTANT]
> This recipe is intended for scientific reproducibility of our submitted systems for DCASE 2026 Challenge Task 4.
>
> It depends on the NTT [DCASE 2026 Task 4 baseline](https://github.com/nttcslab/dcase2026_task4_baseline) and [SpAudSyn](https://github.com/nttcslab/SpAudSyn). Their source code is not included in SBSS. Obtain these components separately from their original repositories and use them in compliance with their respective evaluation licenses ([baseline](https://github.com/nttcslab/dcase2026_task4_baseline/blob/main/LICENSE.pdf), [SpAudSyn](https://github.com/nttcslab/SpAudSyn/blob/main/LICENSE.pdf)).

> [!NOTE]
> SBSS is under active development. If you have any questions or find anything missing from this recipe, please feel free to open an issue. Feedback and contributions are always welcome!

## Preparation

Install and activate the SBSS development environment (e.g., `pixi shell` from the repository root). GNU Make 4.4 or later is required.

### External baseline

The following instructions were checked against [baseline commit 20e6992](https://github.com/nttcslab/dcase2026_task4_baseline/tree/20e6992867a7a5d0dcde1308945831e4e7c136fa) and [SpAudSyn commit 28d3c51](https://github.com/nttcslab/SpAudSyn/tree/28d3c5157f62530ada850fb60a7cc916e74be4ee).

Manually place the following files in the local `sbss/third/dcase2026_task4_baseline/` directory relative to the SBSS repository root:

| Repository | Source path | Destination (under `sbss/third/dcase2026_task4_baseline/`) |
| --- | --- | --- |
| Baseline | `src/datamodules/dataset.py` | `dataset.py` |
| Baseline | `src/utils.py` | `utils.py` |
| Baseline | `src/evaluation/evaluate.py` | `evaluation/evaluate.py` |
| Baseline | `src/evaluation/metrics/label_metric.py` | `evaluation/metrics/label_metric.py` |
| Baseline | `src/evaluation/metrics/s5capi_metric.py` | `evaluation/metrics/s5capi_metric.py` |
| SpAudSyn | `src/room.py` | `spatial_audio_synthesizer/room.py` |
| SpAudSyn | `src/spatial_audio_synthesizer.py` | `spatial_audio_synthesizer/spatial_audio_synthesizer.py` |
| SpAudSyn | `src/utils.py` | `spatial_audio_synthesizer/utils.py` |

Adjust the module paths manually in the locally acquired files:

- In `dataset.py` (lines 10–11), replace the import prefix `src.modules.spatial_audio_synthesizer` with `sbss.third.dcase2026_task4_baseline.spatial_audio_synthesizer`, and `src.utils` with `sbss.third.dcase2026_task4_baseline.utils`.
- In `evaluation/evaluate.py` (line 11), replace `src.utils` with `sbss.third.dcase2026_task4_baseline.utils`.
- In `spatial_audio_synthesizer/utils.py` (lines 104–105), resolve the module name in `initialize_config` by replacing the prefix `src.modules.spatial_audio_synthesizer` with `sbss.third.dcase2026_task4_baseline.spatial_audio_synthesizer` before the module lookup, reload, and import. This also handles reference metadata containing the original module paths.

No other changes to these external files are needed for the checked versions.

### Dataset

Follow the baseline README to prepare the development and evaluation datasets, including the additional sound events and interference. From this recipe directory, link the prepared dataset directory as `data`, so that `data/dev_set` and `data/eval_set` exist.

Stage 1 generates the label names and validation waveforms automatically as part of `make all`. To run only this preparation stage:

```sh
make -j stage1
```

The validation files are written to `data.generated/valid/`. The evaluation dataset is required only for the full inference and submission workflow.

### ATST-Frame pretrained model

For ATST-Frame models, obtain the pretrained ATST-Frame Base checkpoint from the [official audiossl repository](https://github.com/Audio-WestlakeU/audiossl), subject to its checkpoint license (CC BY 4.0). Set the path to the checkpoint before training or inference:

```sh
export ATSTFRAME_PATH=/path/to/atstframe_base.ckpt
```

## Models

| Submission | Model (`train_path` under `models/s5/`) | TF-Locoformer blocks | ATST-Frame | `max_epochs` | Standard epochs (P1–P4) | Submission epochs (S1–S4) |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | `sub.tf-locoformer` | 6 | No | 400 | 200 (P1) | 320 |
| S2 | `sub.tf-locoformer.large` | 9 | No | 400 | 200 (P2) | 251 |
| S3 | `sub.tf-locoformer.atst` | 6 | Yes | 400 | 200 (P3) | 257 |
| S4 | `sub.tf-locoformer.atst.large` | 9 | Yes | 400 | 200 (P4) | 216 |

We used 32 GPUs (model-parallel size 4) to obtain the best-performing models within a 24-hour training budget. Training should also be possible with only a few GPUs, depending on the available GPU memory and model size, although it will take longer.

To use fewer GPUs, edit `n_gpus` and `parallel_size` in `models/s5/sub.tf-locoformer/config.yaml`, which is inherited by all four submitted configurations. For example, to train on eight GPUs without model parallelism:

```yaml
n_gpus: 8
parallel_size: 1
```

`n_gpus` must be divisible by `parallel_size`. Increase `parallel_size` if a model does not fit on a single GPU. The default `datamodule.batch_size` in `models/s5/tf-locoformer.mp/config.yaml` is set to `8 // (n_gpus // parallel_size)` to keep the effective batch size at 8 for the submitted setting. Override it if GPU memory is limited. When changing the effective batch size, consider adjusting the learning rate; also increase `walltime` as needed.

## Pipeline stages

| Stage | Description |
| --- | --- |
| `stage0` | Check that the prepared dataset directory (`data/`) exists. |
| `stage1` | Generate label names and validation waveforms. |
| `stage2` | Skipped (the training mixtures are generated on the fly). |
| `stage3` | Train the model specified by `train_path/config.yaml`. |
| `stage4` | Separate the validation, test and evaluation mixtures. |
| `stage5` | Evaluate CAPI-SDRi and label accuracy, summarize scores and generate the submission JSON. |

## Training and evaluation

From this recipe directory, run the training stage (`stage3`), followed by inference and evaluation (`stage5`, which also runs the inference prerequisites). Commit any changes to the training configuration before running the recipe. The Git check can be bypassed by setting `AIACCEL_SKIP_CHECK_GIT=1`, but this is not recommended for experiment traceability.

All four configurations set `trainer.max_epochs` to 400. Table 1 of the technical report also gives results after 200 epochs (P1–P4) and after longer training for the challenge submission (S1–S4). The following commands train each model once and evaluate both the 200-epoch and submission-epoch checkpoints. The filenames are derived from the reported number of completed epochs using Lightning's zero-based epoch indices (e.g., `epoch=0199.ckpt` after 200 epochs). Check the actual filenames when using existing checkpoints.

### S1: `sub.tf-locoformer`

```sh
make -j stage3 train_path=models/s5/sub.tf-locoformer
make -j stage5 train_path=models/s5/sub.tf-locoformer tag=tfloco-p1 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0199.ckpt'
make -j stage5 train_path=models/s5/sub.tf-locoformer tag=tfloco-s1 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0319.ckpt'
```

### S2: `sub.tf-locoformer.large`

```sh
make -j stage3 train_path=models/s5/sub.tf-locoformer.large
make -j stage5 train_path=models/s5/sub.tf-locoformer.large tag=tfloco-large-p2 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0199.ckpt'
make -j stage5 train_path=models/s5/sub.tf-locoformer.large tag=tfloco-large-s2 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0250.ckpt'
```

### S3: `sub.tf-locoformer.atst`

```sh
make -j stage3 train_path=models/s5/sub.tf-locoformer.atst
make -j stage5 train_path=models/s5/sub.tf-locoformer.atst tag=tfloco-atst-p3 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0199.ckpt'
make -j stage5 train_path=models/s5/sub.tf-locoformer.atst tag=tfloco-atst-s3 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0256.ckpt'
```

### S4: `sub.tf-locoformer.atst.large`

```sh
make -j stage3 train_path=models/s5/sub.tf-locoformer.atst.large
make -j stage5 train_path=models/s5/sub.tf-locoformer.atst.large tag=tfloco-atst-large-p4 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0199.ckpt'
make -j stage5 train_path=models/s5/sub.tf-locoformer.atst.large tag=tfloco-atst-large-s4 \
    inference_args='parallel_size=1 checkpoint_filename=epoch=0215.ckpt'
```

For ATST-Frame models, set `ATSTFRAME_PATH` before training and inference.

Results are stored under `results/<inference_name>/`, including CAPI-SDRi and label accuracy for validation and test, and `eval_results.json` for the submission.

To run inference and evaluation only with existing checkpoints, run `make -j stage1` followed by `make skip-stage3` with the corresponding `train_path`, then run the evaluation commands above.
