Preconditioned Conjugate Gradient (``glass::pcg``)
====================================================

A single-block **preconditioned conjugate gradient** solver for a
block-tridiagonal symmetric-positive-definite system ``S x = b``, with a
block-tridiagonal preconditioner ``Pinv`` applied as ``z = Pinv·r``. One CUDA
block solves one system (launch one block per independent solve); it uses only
``__syncthreads()`` — no cooperative groups.

``S`` and ``Pinv`` use the ``[L|D|R]`` block-tridiagonal layout of
:doc:`banded`, and all vectors use the same padded
``(knot_points + 2)·state_size`` layout. Size the dynamic shared memory with
``glass::pcg_scratch_bytes<T, state_size, knot_points>(threads)``; it returns
bytes, ready to pass as the launch argument. Any thread count is legal (the
fast dot reduction bounds its shuffle mask to the active lanes of a ragged
last warp); multiples of 32 are the fast path and reproduce the historical
results bit-for-bit.

See :doc:`../user_guide/concepts/block_tridiagonal` for the layout and a worked
walkthrough.

Checked SPD solves
------------------

Use the opt-in call when the outer solver needs to distinguish convergence,
an iteration limit, and breakdown. Every thread in the block calls it and
receives the same result; one thread can store it for the problem:

.. code-block:: cuda

   auto result = glass::pcg_checked<T, SS, KP>(
       x, S, Pinv, b, s_mem, max_iters, rel_tol, abs_tol);
   if (threadIdx.x == 0) reports[blockIdx.x] = result;  // 1-D launch

``result.status`` is a ``glass::pcg_status``:

- ``converged``: the recursive residual is exactly zero, or positive
  ``rᵀz`` satisfies the same tolerance as unchecked PCG.
- ``max_iters``: the last permitted update did not converge.
- ``nonpositive_preconditioner``: ``rᵀz <= 0`` with a nonzero residual.
  This includes a dot product that underflows to zero. A zero dot product
  alone cannot distinguish underflow from cancellation by an indefinite
  preconditioner, so a positive tolerance does not override this check.
- ``nonpositive_curvature``: ``pᵀSp <= 0`` before the step.
- ``nonfinite``: a nonfinite recurrence, tolerance or candidate update.

``result.iterations`` counts completed finite solution/residual updates.
On failure, ``x`` holds the last such iterate, or the original guess if
the count is zero. The checked call updates only the interior solution and leaves its pads
unchanged. RHS pads are not residual components. As with ``bdmv``, use
zero padding for absent neighbors.
Both calls use the same dynamic scratch allocation; the checked call also
uses one static shared dot-product scalar. It checks
the positive-definite convention, not a negated system, and does not
recompute a true residual or certify the caller's assembled equations.
The original ``glass::pcg`` retains its magnitude-based stopping rule.

.. doxygenfile:: src/base/pcg/solve.cuh
   :no-link:
