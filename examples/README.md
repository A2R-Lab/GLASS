# GLASS examples

Each file is a complete program: a kernel that calls GLASS, and a `main` that
launches it, copies the result back and checks it. An example exits non-zero
when a check or a CUDA call fails, and `test/test_examples.py` compiles and
runs every one.

The examples share one small header, `example_checks.h`, for the CUDA status
check and a maximum that keeps NaN. It is not part of GLASS.

All examples are pure SIMT except `03_nvidia_gemm.cu`, which needs MathDx.
The hosted page `docs/source/user_guide/tutorials/examples.rst` carries the
same list with the sources; change both together.

## Start here

| File | Shows |
|------|-------|
| [`00_quickstart.cu`](00_quickstart.cu) | the first program: 1000 4×4 `gemm` products at block scope and at warp scope, checked exactly against the host |
| [`01_vector_ops.cu`](01_vector_ops.cu) | runtime-length `axpy`, `reduce`, the warp-shuffle `reduce_fast` with `reduce_fast_scratch_bytes`, and `nrm2` at block and warp scope |
| [`02_gemm_conventions.cu`](02_gemm_conventions.cu) | GEMM in full: the BLAS convention on a non-square shape, both size overloads, the four transpose combinations, row-major as a transpose, the `glass::cgrps::` spelling, `gemm_strided` with leading dimensions, and `gemm_dispatch` with its shared-memory helper |
| [`03_nvidia_gemm.cu`](03_nvidia_gemm.cu) | the cuBLASDx-backed `glass::nvidia::block::gemm` (requires MathDx) |

## Scopes and launch shape

| File | Shows |
|------|-------|
| [`04_warp_ops.cu`](04_warp_ops.cu) | one problem per warp: `warp::reduce`, a 4×4 `warp::gemm`, and an SPD solve from `warp::potrf` and `warp::trsv` |
| [`05_thread_pack.cu`](05_thread_pack.cu) | one problem per thread: 4096 6×6 SPD solves with `thread::posv`, launch shape from `recommend()` |
| [`06_backend_picker.cu`](06_backend_picker.cu) | ask `glass::recommend()` for an `execution_plan`, then launch an SPD solve at the scope and packing it names |

## Solvers

| File | Shows |
|------|-------|
| [`07_ldlt_solve.cu`](07_ldlt_solve.cu) | symmetric indefinite solve with `ldlt` and `ldlt_solve`, the `CHECK` failure flag, and the inertia |
| [`08_general_solve.cu`](08_general_solve.cu) | general solve with pivoted LU `gesv` on matrices with a zero leading pivot, with the `CHECK` flag |
| [`09_inv.cu`](09_inv.cu) | inverse on the augmented `[A \\| I]` layout with `inv`, and `inv_pivoted` on a zero leading pivot |
| [`10_psd_project.cu`](10_psd_project.cu) | make indefinite Hessians positive definite with `psd_project`, checked against a closed form |
| [`11_pcg_solve.cu`](11_pcg_solve.cu) | one block-tridiagonal system solved two ways, iterative `pcg` and direct `bdsv`, and compared |
| [`12_riccati_gain.cu`](12_riccati_gain.cu) | the LQR gain `(R + BᵀPB)⁻¹(BᵀPA)` in one `riccati_gain` call |
| [`13_gauss_newton_fit.cu`](13_gauss_newton_fit.cu) | nonlinear least squares: one warp per problem iterates `warp::gn_step` to fit a sphere |

## Robotics

| File | Shows |
|------|-------|
| [`14_spatial_dynamics.cu`](14_spatial_dynamics.cu) | one link of recursive Newton-Euler: `motion_transform_mul`, `motion_cross_mul`, `spatial_inertia_mul`, `force_cross_mul`, `force_transform_mul`, checked against dense 6×6 matrices in double |
| [`15_floating_base_retract.cu`](15_floating_base_retract.cu) | integrate floating-base poses with `thread::se3_retract`; the quaternion stays unit |
| [`16_pose_error.cu`](16_pose_error.cu) | goal error between two poses with `pose_error` in the local and world frames, `quat_angle`, `quat_rotate`, `quat_retract` |
| [`17_cone_projection.cu`](17_cone_projection.cu) | constraint terms: `soc_project` and `al_soc_value` for a friction cone, `al_interval_value` and `al_interval_grad_hess` for bounds, and the relaxed log barrier |
| [`18_collision_spheres.cu`](18_collision_spheres.cu) | sphere collision cost: `transform_sphere`, `sphere_box_dist`, `smooth_hinge` |
| [`19_best_fit_rotation.cu`](19_best_fit_rotation.cu) | best-fit rotation between point sets with `thread::closest_rotation` |
| [`20_mppi_weights.cu`](20_mppi_weights.cu) | the MPPI weight update with `softmax` and `argmin`, identical across block sizes |

## Building

The easy way (auto-detects your GPU arch; skips 03 unless `MATHDX_ROOT` is set):

```bash
cd examples
make -j            # or: make -j ARCH=sm_120  /  make -j MATHDX_ROOT=/opt/nvidia/mathdx/26.03
make run           # runs every built example
```

On a Jetson, pass `ARCH=sm_87` (Orin) or `ARCH=sm_72` (Xavier); clean before
reusing Make binaries for another architecture. For CMake, use
`-DGLASS_BUILD_EXAMPLES=ON -DCMAKE_CUDA_ARCHITECTURES=87` (or `72`).
Both build paths select the matching GLASS dispatch table. When compiling
by hand, likewise pair `-arch=sm_87` with `-DGLASS_TARGET_SM=870`.

Or by hand — all examples `#include` the GLASS headers from the repo root, so
build **from inside `examples/`** with `-I..` and the `-arch` matching your GPU:

```bash
nvcc -std=c++17 -arch=sm_75 -I.. 00_quickstart.cu -o quickstart && ./quickstart
```

### The MathDx example (03)

Install MathDx and set `MATHDX_ROOT` first — see
[`../bench/INSTALL.md`](../bench/INSTALL.md). Then:

```bash
nvcc -std=c++17 -arch=sm_86 -I.. \
     -DGLASS_BENCH_CUBLASDX -DGLASS_TARGET_SM=860 \
     --expt-relaxed-constexpr -Xptxas -O1 \
     -I$MATHDX_ROOT/include \
     -I$MATHDX_ROOT/external/cutlass/include \
     03_nvidia_gemm.cu -o nvidia_gemm && ./nvidia_gemm
```

| Flag | Why |
|------|-----|
| `-DGLASS_BENCH_CUBLASDX` | force-includes `<cublasdx.hpp>` from `glass-nvidia.cuh` (otherwise gated on include order) |
| `-DGLASS_TARGET_SM=860` | selects native and MathDx tables; **must match `-arch`** (860↔sm_86, 1200↔sm_120, …) |
| `--expt-relaxed-constexpr` | required by cuBLASDx's constexpr `__host__`/`__device__` helpers |
| `-Xptxas -O1` | works around a cuBLASDx miscompilation on recent CUDA (see `INSTALL.md`) |
| `-I$MATHDX_ROOT/include` | cuBLASDx headers |
| `-I$MATHDX_ROOT/external/cutlass/include` | CUTLASS headers cuBLASDx depends on |

> The cuSOLVERDx (LAPACK: `potrf` / `posv` / `gels` / …) path is **not**
> covered by these examples — it additionally requires linking a precompiled
> device library (`-rdc=true -dlto -L$MATHDX_ROOT/lib -lcusolverdx -lcublas
> -lcusolver -lcudart`). See [`../bench/INSTALL.md`](../bench/INSTALL.md).

## Notes

- **One block per data item.** Every GLASS function assumes it runs inside a
  single CUDA block; most examples launch `<<<1, threads>>>`. To process many
  independent items, launch one block each (`<<<num_items, threads>>>`) — most
  of the solver and robotics examples do that.
- **Column-major by default.** Matrices are Fortran/column-major (`A[row +
  col*m]`), matching cuBLAS / Eigen. GEMM follows the standard BLAS convention
  (`C` is M×N, contraction K) with `TRANSPOSE_A` / `TRANSPOSE_B` / `ROW_MAJOR_C`
  flags; a row-major operand is just a transpose (`02_gemm_conventions.cu`).
  The `glass::nvidia::` path uses the `layout` enum.
- Reductions (`reduce`, `dot`, `nrm2`) write their result **in place** to
  `x[0]` and may consume the input as scratch (the `glass::warp::` forms return
  the value instead).
