Permutation-Invariant Training (PIT)
====================================

This package extends :doc:`sup` to train source separation models without
requiring a fixed ordering of the target sources. The training task uses
the criterion's pairwise costs to match estimates to targets before
computing the loss.

Use a criterion that implements ``pairwise_cost``, such as
:class:`~sbss.sup.losses.sdr_loss.SNRLoss` or
:class:`~sbss.sup.losses.sdr_loss.SISDRLoss`.
See the :doc:`../recipes/whamr` recipe for an example.

Tasks
-----

.. currentmodule:: sbss.pit.tasks

.. autosummary::
    :toctree: generated/

    PITTask
