# WHAMR!

## Overview

This recipe provides speech separation experiments on [WHAMR!](https://wham.whisper.ai/), using the 8 kHz, minimum-length dataset. The default supervised experiment separates noisy reverberant two-speaker mixtures into anechoic speech using TF-Locoformer and PIT.

## Preparation

Install the SBSS development environment, activate it (e.g., `pixi shell` from the repository root), and use GNU Make 4.4 or later. Prepare WHAMR! separately and set `CORPUS_BASE_PATH` so that the dataset is available at `$CORPUS_BASE_PATH/wham/whamr/wav8k/min/` with `tr`, `cv`, and `tt` subdirectories.

From this recipe directory:

```sh
mkdir -p hdf5
make status
```

## Pipeline stages

| Stage | Description |
| --- | --- |
| `stage0` | Create symbolic links to the prepared dataset. |
| `stage1` | No additional preprocessing. |
| `stage2` | Create HDF5 datasets for training and validation. |
| `stage3` | Train the model specified by `train_path/config.yaml`. |
| `stage4` | Separate the validation and test mixtures. |
| `stage5` | Evaluate BSS Eval metrics, SI-SDR and SI-SDRi and summarize scores. |

## Supervised training and evaluation

```sh
make all tag=tfloco
```

The default model uses one microphone, two sources, a 256-point STFT with a 64-sample hop, and four-second training segments. Validation uses full utterances with batch size one and shuffling. The default configuration requests four GPUs.

For model-parallel training (eight GPUs, model-parallel size two):

```sh
make all train_path=models/pit/mp.tf-locoformer tag=mp-tfloco inference_args='parallel_size=1'
```

The inference override disables model parallelism only when loading the checkpoint for inference; it does not change training. Each inference process uses a single GPU. The recipe explicitly selects the first microphone with `--max_n_mic=1`.

To evaluate an existing trained model, run `make stage5` with the same options and an appropriate `inference_name`. Keep the name fixed across separate stage invocations to reuse results. Separated waveforms, job logs and evaluation results are stored under `results/<inference_name>/` by default.

## Results

All scores are in dB.

| Model | Split | SDR | SDRi | SI-SDR | SI-SDRi |
| --- | --- | ---: | ---: | ---: | ---: |
| TF-Locoformer | Validation (cv) | 13.43 | 16.58 | 12.57 | 18.39 |
| TF-Locoformer (model parallel) | Validation (cv) | 13.39 | 16.54 | 12.45 | 18.27 |
| TF-Locoformer | Test (tt) | 13.76 | 17.25 | 12.85 | 18.98 |
| TF-Locoformer (model parallel) | Test (tt) | 13.75 | 17.23 | 12.76 | 18.88 |

## Make variables

| Variable | Default | Description |
| --- | --- | --- |
| `mode` | `sup` | Supervised or unsupervised (`unsup`) recipe. |
| `data` | `mix_both_reverb` | Input mixture type; the supplied supervised training configuration assumes this default. |
| `duration` | `32000` | Excerpt length for unsupervised HDF5 generation. |
| `train_path` | `models/pit/tf-locoformer` | Training configuration and checkpoint directory (supervised mode). |
| `inference_args` | empty | Additional supervised inference arguments, including config overrides. |
| `tag` | `tfloco` | Prefix for the generated inference run name. |
| `inference_name` | generated | Name of the inference run. |
| `cmd` | `aiaccel-job local` | Job execution command (or `JOB_COMMAND`). |
| `job_ops` | empty | Additional job options. |

The unsupervised Makefile mode is available for HDF5 preparation and NFCA experiments, but requires a separate training configuration; no WHAMR! NFCA model configuration is bundled.

Stage completion is tracked with `.done` files. Training may prompt before deleting existing checkpoints and logs. See `make help` for additional targets.
