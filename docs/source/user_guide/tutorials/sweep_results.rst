Measured Ladders
================

GLASS ships overlapping thread, warp, block and vendor-backed implementations.
For an operation present in more than one, the fastest choice depends on the
operation, size, precision and batch regime. The ladder leg of
``bench/tune.py`` measures every supported contender. Those measurements,
after the confirmation step described below, generate the ``recommend<>()``
tables in ``glass-defaults.cuh`` (see :doc:`../concepts/tuning` and
:doc:`../../api_reference/defaults`).

The figures on this page are committed static assets from the RTX 5090
(sm_120) and Jetson AGX Orin (sm_87) selection captures. They describe those
machines. Regenerate them on yours with::

   python bench/tune.py --sm auto      # remeasure, regenerate tables and figures

To redraw the figures alone, pass the ladder capture and the solver capture
written by the same ``tune.py`` run. Without ``--solver`` the script takes the
latest solver capture in ``bench/``, which may not match. The comment above
each table in ``glass-defaults.cuh`` names the pair that generated it::

   python bench/export_sweep_figures.py bench/mega_sweep_<stamp>.txt \
       --solver bench/solver_ladder_<stamp>.txt

The paper's comparisons and headline numbers are on the `GLASS project page
<https://a2r-lab.org/GLASS/#results>`_. The machine-written tables for every
leg are in ``bench/RESULTS.md``.

Reading the ladder
------------------

Each subplot is one operation and shows time per problem against the size
``N``; lower is faster. The curves are native warp (green), block (blue) and
thread (orange), and NVIDIA block (red) and thread (purple). Both thread
curves pack one problem per CUDA thread. A curve that stops marks the largest
size instantiated in the harness or a shared-memory limit, not a limit of the
library.

``recommend<>()`` is keyed on the ``NPROB=8192`` throughput regime. The policy
applies a ±2% tie band among the dependency-free contenders, then requires an
NVIDIA contender to beat the best native choice by more than 5%. The
destructive solvers (``potrf``, ``trsv``, ``posv``) are measured on fresh
valid inputs in every trial, and a vendor candidate for them must also pass
the tuner's interval confirmation before it is shipped. The winner can change
with batch size, so the low-batch plots describe that workload and do not
override the table.

RTX 5090, float32
~~~~~~~~~~~~~~~~~

.. image:: /_static/mega_sweep_ladder_f32_n64.png
   :alt: f32 ladder, NPROB=64
   :width: 100%

.. image:: /_static/mega_sweep_ladder_f32_n1024.png
   :alt: f32 ladder, NPROB=1024
   :width: 100%

.. image:: /_static/mega_sweep_ladder_f32_n8192.png
   :alt: f32 ladder, NPROB=8192 (the regime that feeds recommend)
   :width: 100%

RTX 5090, float64
~~~~~~~~~~~~~~~~~

.. image:: /_static/mega_sweep_ladder_f64_n64.png
   :alt: f64 ladder, NPROB=64
   :width: 100%

.. image:: /_static/mega_sweep_ladder_f64_n1024.png
   :alt: f64 ladder, NPROB=1024
   :width: 100%

.. image:: /_static/mega_sweep_ladder_f64_n8192.png
   :alt: f64 ladder, NPROB=8192 (the regime that feeds recommend)
   :width: 100%

Jetson AGX Orin
~~~~~~~~~~~~~~~

Across the 396 operation, size, precision and batch cells the two selection
captures share, the Orin's winner differs from the RTX 5090's in 145; see
:ref:`tuning-per-arch-results`.

.. image:: /_static/mega_sweep_ladder_f32_sm87.png
   :alt: f32 ladder on Jetson AGX Orin, NPROB=8192
   :width: 100%

.. image:: /_static/mega_sweep_ladder_f64_sm87.png
   :alt: f64 ladder on Jetson AGX Orin, NPROB=8192
   :width: 100%

Selection-capture winners
-------------------------

These are the RTX 5090 selection-capture winners by median time, before the
solver interval confirmation. They are not always what ``recommend<>()``
ships: at float32 ``potrf``, ``N=4``, ``NPROB=8192`` the capture's winner is
NVIDIA thread and the shipped table recommends native thread. Query
``recommend<>()`` for the shipped plan.

.. literalinclude:: /_static/sweep_winners.txt
   :language: text
