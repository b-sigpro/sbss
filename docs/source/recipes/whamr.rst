WHAMR!
======

The ``recipes/whamr`` directory provides an end-to-end speech separation
recipe for WHAMR!, using 8 kHz minimum-length mixtures. The default
supervised experiment uses noisy reverberant mixtures and anechoic targets
with TF-Locoformer and PIT.

Preparation
-----------

Prepare WHAMR! separately and set ``CORPUS_BASE_PATH`` so that the dataset
is available at ``$CORPUS_BASE_PATH/wham/whamr/wav8k/min/``.
Activate the SBSS development environment and use GNU Make 4.4 or later.

From the recipe directory::

    mkdir -p hdf5
    make status

Stage-by-stage guide
--------------------

.. list-table::
   :header-rows: 1

   * - Stage
     - Description
   * - ``stage0``
     - Link the prepared dataset.
   * - ``stage1``
     - No additional preprocessing.
   * - ``stage2``
     - Generate training and validation HDF5 datasets.
   * - ``stage3``
     - Train using the selected model configuration.
   * - ``stage4``
     - Separate validation and test mixtures.
   * - ``stage5``
     - Evaluate BSS Eval metrics, SI-SDR and SI-SDRi and summarize scores.

Training and inference
----------------------

Run the standard TF-Locoformer experiment::

    make all tag=tfloco

The supplied configuration requests four GPUs and uses one microphone,
two sources, a 256-point STFT, a 64-sample hop and four-second training segments. Validation uses full
utterances with batch size one and shuffling.

For model-parallel training with eight GPUs and parallel size two::

    make all train_path=models/pit/mp.tf-locoformer tag=mp-tfloco inference_args='parallel_size=1'

The override applies only during inference, allowing each inference process
to run on a single GPU. The supervised recipe selects the first microphone
explicitly with ``--max_n_mic=1``.

Use a fixed ``inference_name`` across separate stage invocations. Results
are stored under ``results/<inference_name>``. Existing training artifacts
may be deleted after interactive confirmation when retraining.

Configurable Make variables
---------------------------

.. list-table::
   :header-rows: 1

   * - Variable
     - Default
     - Description
   * - ``mode``
     - ``sup``
     - Supervised or unsupervised mode.
   * - ``data``
     - ``mix_both_reverb``
     - Mixture type; the supplied supervised training configuration assumes this default.
   * - ``duration``
     - ``32000``
     - Unsupervised excerpt length in samples.
   * - ``train_path``
     - ``models/pit/tf-locoformer``
     - Supervised training configuration directory.
   * - ``inference_args``
     - empty
     - Additional supervised inference arguments.
   * - ``tag``
     - ``tfloco``
     - Prefix for the generated inference run name.
   * - ``inference_name``
     - generated
     - Inference run identifier.
   * - ``cmd`` / ``job_ops``
     - inherited from ``recipes/globals.mk``
     - Job execution command and options.

Unsupervised mode requires a separate NFCA training configuration, which
is not bundled for WHAMR!.
