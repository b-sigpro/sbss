# Spatialized WSJ0-2mix

## Overview

This recipe provides multichannel blind speech separation experiments on Spatialized WSJ0-2mix, using the 16 kHz, minimum-length dataset and neural FCA/FastFCA models.

## Preparation

Install the SBSS development environment, activate it (e.g., `pixi shell` from the repository root), and use GNU Make 4.4 or later. Prepare the spatialized and original WSJ0-2mix datasets separately and set `CORPUS_BASE_PATH` so that the following directories exist:

- `$CORPUS_BASE_PATH/spatialized_wsj0mix/data/2speakers_reverb/wav16k/min/`
- `$CORPUS_BASE_PATH/wsj0mix/data/2speakers/wav16k/min/`

From this recipe directory:

```sh
mkdir -p hdf5
make status
```

## Pipeline stages

| Stage | Description |
| --- | --- |
| `stage0` | Create symbolic links to the prepared datasets. |
| `stage1` | Add noise and perform dereverberation. |
| `stage2` | Create unsupervised HDF5 datasets for training and validation. |
| `stage3` | Train the model specified by `train_path/config.yaml`. |
| `stage4` | Separate the validation and test mixtures. |
| `stage5` | Evaluate SDR, STOI and PESQ and summarize scores. |

## Training and evaluation

```sh
make all inference_name=nfastfca
```

The default model is neural FastFCA with a U-Net. Alternative configurations are available under `models/nfca/unet` and `models/nfca/dilcnv`.

To evaluate an existing trained model, run `make stage5` with the corresponding `train_path` and an appropriate `inference_name`. Keep the name fixed across separate stage invocations to reuse results.

## Make variables

| Variable | Default | Description |
| --- | --- | --- |
| `data` | `derev` | Preprocessed input used for HDF5 generation. |
| `duration` | `64000` | Excerpt length in samples. |
| `train_path` | `models/nfastfca/unet` | Training configuration and checkpoint directory. |
| `inference_name` | generated | Name of the inference run. |
| `cmd` | `aiaccel-job local` | Job execution command (or `JOB_COMMAND`). |
| `job_ops` | empty | Additional job options. |

Stage completion is tracked with `.done` files. Training may prompt before deleting existing checkpoints and logs. See `make help` for additional targets.
