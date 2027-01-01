Supervised Separation
=====================

This package provides components for supervised source separation, including
TF-Locoformer models, waveform datasets and training losses. For training
with unordered source targets, see :doc:`pit`.

Tasks
-----

.. currentmodule:: sbss.sup.tasks

.. autosummary::
    :toctree: generated/

    SupervisedTask

.. currentmodule:: sbss.sup.tasks.sup_task

.. autosummary::
    :toctree: generated/

    Batch
    Result


Datasets
--------

.. currentmodule:: sbss.sup.datasets

.. autosummary::
    :toctree: generated/

    WavHDF5Dataset


Losses
------

.. currentmodule:: sbss.sup.losses.sdr_loss

.. autosummary::
    :toctree: generated/

    SNRLoss
    SISDRLoss


Separators
----------

.. currentmodule:: sbss.sup.separators.tf_locoformer

.. autosummary::
    :toctree: generated/

    TFLocoformer
    TFLocoformerBlock

.. currentmodule:: sbss.sup.separators.modelparallel.tf_locoformer

.. autosummary::
    :toctree: generated/

    ModelParallelTFLocoformer
    ModelParallelTFLocoformerBlock


Network Building Blocks
-----------------------

.. currentmodule:: sbss.sup.nn.locoformer

.. autosummary::
    :toctree: generated/

    RMSGroupNorm
    ConvSwiGLU
    LocoformerBlock


Lightning Callbacks
-------------------

.. currentmodule:: sbss.sup.callbacks

.. autosummary::
    :toctree: generated/

    SeparationVisualizerCallback


Inference
---------

.. currentmodule:: sbss.sup.pipelines.separate

.. autosummary::
    :toctree: generated/

    SeparatePipeline
