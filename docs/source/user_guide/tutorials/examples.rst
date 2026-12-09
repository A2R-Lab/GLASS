Worked Examples
===============

Each file in ``examples/`` is a complete program: a kernel that calls GLASS, and
a ``main`` that launches it, copies the result back and checks it. An example
exits non-zero when a check or a CUDA call fails, and the test suite compiles
and runs every one.

The examples share one small header, ``examples/example_checks.h``, for the
CUDA status check and a maximum that keeps NaN. It is not part of GLASS. All
examples are pure SIMT except ``03_nvidia_gemm``, which requires MathDx.

.. code-block:: bash

   cd examples
   make -j ARCH=sm_120                    # detects ARCH if omitted
   make run                               # runs every built example
   # 03_nvidia_gemm builds only when MATHDX_ROOT is set

Start here
----------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - Shows
   * - ``00_quickstart``
     - the first program: 1000 4×4 ``gemm`` products at block scope and at warp scope, checked exactly against the host
   * - ``01_vector_ops``
     - runtime-length ``axpy``, ``reduce``, the warp-shuffle ``reduce_fast`` with ``reduce_fast_scratch_bytes``, and ``nrm2`` at block and warp scope
   * - ``02_gemm_conventions``
     - GEMM in full: the BLAS convention on a non-square shape, both size overloads, the four transpose combinations, row-major as a transpose, the ``glass::cgrps::`` spelling, ``gemm_strided`` with leading dimensions, and ``gemm_dispatch`` with its shared-memory helper
   * - ``03_nvidia_gemm``
     - the cuBLASDx-backed ``glass::nvidia::block::gemm`` (requires MathDx)

Scopes and launch shape
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - Shows
   * - ``04_warp_ops``
     - one problem per warp: ``warp::reduce``, a 4×4 ``warp::gemm``, and an SPD solve from ``warp::potrf`` and ``warp::trsv``
   * - ``05_thread_pack``
     - one problem per thread: 4096 6×6 SPD solves with ``thread::posv``, launch shape from ``recommend()``
   * - ``06_backend_picker``
     - ask ``glass::recommend()`` for an ``execution_plan``, then launch an SPD solve at the scope and packing it names

Solvers
-------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - Shows
   * - ``07_ldlt_solve``
     - symmetric indefinite solve with ``ldlt`` and ``ldlt_solve``, the ``CHECK`` failure flag, and the inertia
   * - ``08_general_solve``
     - general solve with pivoted LU ``gesv`` on matrices with a zero leading pivot, with the ``CHECK`` flag
   * - ``09_inv``
     - inverse on the augmented ``[A | I]`` layout with ``inv``, and ``inv_pivoted`` on a zero leading pivot
   * - ``10_psd_project``
     - make indefinite Hessians positive definite with ``psd_project``, checked against a closed form
   * - ``11_pcg_solve``
     - one block-tridiagonal system solved two ways, iterative ``pcg`` and direct ``bdsv``, and compared
   * - ``12_riccati_gain``
     - the LQR gain ``(R + BᵀPB)⁻¹(BᵀPA)`` in one ``riccati_gain`` call
   * - ``13_gauss_newton_fit``
     - nonlinear least squares: one warp per problem iterates ``warp::gn_step`` to fit a sphere

Robotics
--------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - Shows
   * - ``14_spatial_dynamics``
     - one link of recursive Newton-Euler: ``motion_transform_mul``, ``motion_cross_mul``, ``spatial_inertia_mul``, ``force_cross_mul``, ``force_transform_mul``, checked against dense 6×6 matrices in double
   * - ``15_floating_base_retract``
     - integrate floating-base poses with ``thread::se3_retract``; the quaternion stays unit
   * - ``16_pose_error``
     - goal error between two poses with ``pose_error`` in the local and world frames, ``quat_angle``, ``quat_rotate``, ``quat_retract``
   * - ``17_cone_projection``
     - constraint terms: ``soc_project`` and ``al_soc_value`` for a friction cone, ``al_interval_value`` and ``al_interval_grad_hess`` for bounds, and the relaxed log barrier
   * - ``18_collision_spheres``
     - sphere collision cost: ``transform_sphere``, ``sphere_box_dist``, ``smooth_hinge``
   * - ``19_best_fit_rotation``
     - best-fit rotation between point sets with ``thread::closest_rotation``
   * - ``20_mppi_weights``
     - the MPPI weight update with ``softmax`` and ``argmin``, identical across block sizes

Sources
-------

00_quickstart
~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/00_quickstart.cu
   :language: cuda

01_vector_ops
~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/01_vector_ops.cu
   :language: cuda

02_gemm_conventions
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/02_gemm_conventions.cu
   :language: cuda

03_nvidia_gemm
~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/03_nvidia_gemm.cu
   :language: cuda

04_warp_ops
~~~~~~~~~~~

.. literalinclude:: ../../../../examples/04_warp_ops.cu
   :language: cuda

05_thread_pack
~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/05_thread_pack.cu
   :language: cuda

06_backend_picker
~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/06_backend_picker.cu
   :language: cuda

07_ldlt_solve
~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/07_ldlt_solve.cu
   :language: cuda

08_general_solve
~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/08_general_solve.cu
   :language: cuda

09_inv
~~~~~~

.. literalinclude:: ../../../../examples/09_inv.cu
   :language: cuda

10_psd_project
~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/10_psd_project.cu
   :language: cuda

11_pcg_solve
~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/11_pcg_solve.cu
   :language: cuda

12_riccati_gain
~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/12_riccati_gain.cu
   :language: cuda

13_gauss_newton_fit
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/13_gauss_newton_fit.cu
   :language: cuda

14_spatial_dynamics
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/14_spatial_dynamics.cu
   :language: cuda

15_floating_base_retract
~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/15_floating_base_retract.cu
   :language: cuda

16_pose_error
~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/16_pose_error.cu
   :language: cuda

17_cone_projection
~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/17_cone_projection.cu
   :language: cuda

18_collision_spheres
~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/18_collision_spheres.cu
   :language: cuda

19_best_fit_rotation
~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/19_best_fit_rotation.cu
   :language: cuda

20_mppi_weights
~~~~~~~~~~~~~~~

.. literalinclude:: ../../../../examples/20_mppi_weights.cu
   :language: cuda
