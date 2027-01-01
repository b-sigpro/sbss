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
| `stage0` | Create symbolic links to the prepared spatialized and dry datasets (`scripts/0_prepare_dataset.py`). |
| `stage1` | Add white noise and perform WPE dereverberation for `tr`, `cv`, and `tt` (`scripts/1_add_noise.py` and `scripts/1_dereverberate.py`). |
| `stage2` | Create chunked unsupervised HDF5 datasets for training (`tr`) and validation (`cv`) using `scripts/2_make_hdf5_unsupervised.py`. |
| `stage3` | Train the model specified by `train_path/config.yaml` using `aiaccel.torch.apps.train`. |
| `stage4` | Separate the dereverberated validation (`cv`) and test (`tt`) mixtures using `sbss.nfca.pipelines.separate`. |
| `stage5` | Evaluate SDR, STOI and PESQ and summarize scores using `scripts/summarize_scores.py`. |

Run a single stage with `make stageN` or the complete pipeline with `make all`. Override Make variables on the command line, e.g., `make stage2 duration=96000`. Use a matching model configuration when training on a different excerpt length.

## Training and evaluation

```sh
make all inference_name=nfastfca
```

The default model is neural FastFCA with a U-Net. Alternative configurations are available under `models/nfca/unet` and `models/nfca/dilcnv`.

To evaluate an existing trained model, run `make stage5` with the corresponding `train_path` and an appropriate `inference_name`. Keep the name fixed across separate stage invocations to reuse results. Separated waveforms, job logs and evaluation results are stored under `results/<inference_name>/` by default.

## Make variables

| Variable | Default | Description |
| --- | --- | --- |
| `data` | `derev` | Preprocessed input used for HDF5 generation. |
| `duration` | `64000` | Excerpt length in samples. |
| `train_path` | `models/nfastfca/unet` | Training configuration and checkpoint directory. |
| `tag` | `nfastfca` | Prefix for the automatically generated inference run name. |
| `inference_name` | `<tag>_<timestamp>_<rand>` | Name of the inference run. |
| `inference_command` | `python -m sbss.nfca.pipelines.separate batch $(train_path) $$src_path $$dst_path` | Command executed during stage4; override to use another inference pipeline. |
| `inference_path` | `results/$(inference_name)` | Output directory for inference and evaluation. |
| `cmd` | `aiaccel-job local` | Job execution command (or `JOB_COMMAND`). |
| `job_ops` | empty | Additional job options. |

Stage completion is tracked with `.done` files. Training may prompt before deleting existing checkpoints and logs. See `make help` for additional targets.

## Dataset configuration

The recipe's `config.yaml` inherits `recipes/globals.yaml`. Key fields are:

| Key | Default | Description |
| --- | --- | --- |
| `n_mics` | `4` | Number of microphone channels used in preprocessing. |
| `n_fft` / `hop_length` | `512` / `128` | STFT window size and hop length for WPE dereverberation. |
| `snr` | `30` | Target SNR (dB) for added white noise. |
| `wpe.taps` / `wpe.delay` | `10` / `3` | WPE dereverberation parameters. |
| `blacklist` | list of mixture filenames | Mixtures excluded from evaluation. |

`n_mixtures.tr`, `n_mixtures.cv`, and `n_mixtures.tt` contain the nominal split sizes (20000, 5000, and 3000); the recipe uses the wav files in the prepared datasets.
