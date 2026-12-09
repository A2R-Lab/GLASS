Quickstart
==========

One complete program: include the umbrella header, write a kernel that calls a
GLASS function, launch one problem per block or per warp, and check the result.
The file is ``examples/00_quickstart.cu``; the test suite compiles and runs it.

.. literalinclude:: ../../../../examples/00_quickstart.cu
   :language: cuda

Build and run
-------------

GLASS is header-only. Clone the repository, put its root on the include path
and set ``-arch`` to your GPU:

.. code-block:: bash

   git clone https://github.com/A2R-Lab/GLASS.git
   cd GLASS/examples
   nvcc -std=c++17 -arch=sm_75 -I.. 00_quickstart.cu -o quickstart && ./quickstart

.. code-block:: text

   block scope: 1000 problems, 0 wrong entries  OK
   warp  scope: 1000 problems, 0 wrong entries  OK

The program exits non-zero if a CUDA call fails or if either result differs
from the host reference.

What the two kernels show
-------------------------

A ``glass::block::`` call is entered by every thread of one CUDA block, and
the threads cooperate on one problem. A ``glass::warp::`` call gives one
problem to one full 32-lane warp. The call and its arguments are the same; the
namespace and the launch shape change. ``glass::thread::`` goes one step
further and gives one problem to each thread. See
:doc:`../concepts/namespaces` for the scopes and what each one supports.

For GEMM, ``glass::gemm`` calls the block implementation. To use the warp
implementation, call ``glass::warp::gemm`` from a warp-scoped kernel. The
example launches one warp per block to keep ownership obvious.
``examples/06_backend_picker.cu`` chooses a launch from the measured tables,
and ``examples/05_thread_pack.cu`` packs one problem per thread.

Sizes
-----

The example passes the sizes as template arguments, which lets the compiler
unroll the loops. Sizes known only at run time go in the argument list:

.. code-block:: cpp

   glass::gemm<float, 6, 6, 6>(1.f, A, B, 0.f, C);   // C = alpha*A*B + beta*C
   glass::gemm(m, n, k, 1.f, A, B, 0.f, C);          // same, runtime sizes
   glass::gemv(m, n, 1.f, A, x, 0.f, y);             // y = alpha*A*x + beta*y
   glass::axpy(n, 1.5f, x, y);                       // y = alpha*x + y

Matrices are column-major, as in BLAS. ``examples/02_gemm_conventions.cu``
covers the transpose flags and row-major operands.

Next steps
----------

* :doc:`examples` — the worked examples, each a complete program.
* :doc:`using_nvidia_backend` — route to cuBLASDx / cuSOLVERDx for larger
  shapes.
* :doc:`../concepts/index` — synchronization, tuning and the structured
  solvers.
