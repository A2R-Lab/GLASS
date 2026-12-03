# Changelog

All notable changes to GLASS will be documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Signed receipts for the two Jetson lanes, `test/gpu-proof-sm87.json`
  (AGX Orin, CUDA 13.2) and `test/gpu-proof-sm72.json` (AGX Xavier, CUDA
  11.4), recorded on the device with `run_gpu_proof.sh --lane <name>
  --unsigned` and signed on the keyholder's box. CI verifies each lane in a
  worktree at the commit it attests under `test/gpu-proof-policy-lane.json`
  (no carried shards, 180-day horizon) and pins the Xavier's skips through
  `test/expected_skips_sm72.txt`. The runner takes `GLASS_PY`,
  `GLASS_GPU_PROOF`, `GLASS_SKIP_PIP` and `GLASS_ROOT` for a device without
  the repository's `.venv`. The Xavier lane runs on Python 3.9 and records
  its GPU through the driver API, so the pin moves to pytest-gpu-proof 0.5.1,
  the release that supports both.
- Double-precision tests across the library. Every test driver takes a
  leading `--f64` switch, and the tests of precision-templated routines are
  parametrized on `float` and `double`, each with a double bound chosen for
  the operation. The movers (`copy`, `swap`, `transpose`, `laswp`, the
  row-strided movers, `store_block`, `load_block`) and `iamax` also run on
  native float64 operands that differ below float resolution (`--f64x`). A new
  static gate, `.github/scripts/precision_coverage.py`, requires for every
  documented function whose signature uses the precision type a call site
  that a driver compiles in double; it runs in CI and in `release.sh`. Seven
  vendor-backed routines have float bodies only and are listed, with the
  reason, under `double_exempt` in `test/api-coverage-policy.json`.
- A GLASS logo and favicon on the README, the project page and the
  documentation, with Dartmouth Green and River Blue as the site colors.
- A compile matrix in CI: CUDA 13.2, 12.4 and 11.8 across `sm_70` to
  `sm_120` (sixteen cells), nvcc only, replacing the two-cell smoke.
- A supported-platforms page that lists every device and toolkit at its
  evidence level (attested, exercised, compiles) and states what is not
  claimed.

- `glass::warp::transform_points` applies a column-major 4×4 homogeneous
  transform (`float` or `double`) to packed `float` points, lanes striding the
  points, in two forms: one transform for all points, or one transform index
  per point. The per-component expression order is fixed so results are
  bit-identical to the inlined sphere-placement loop it replaces.
- `glass::warp::any` / `glass::warp::all` wrap `__any_sync` / `__all_sync`
  under the full mask, for symmetry with `warp::reduce` / `warp::argmin_pair`.
- A PTX-JIT lane of the restricted-caller regression (`test_restrict.py`
  `*_jit` tests, `GLASS_JIT_ARCH`, default `compute_75`) runs the same callers
  through the driver's code generator for an older virtual architecture on
  every receipt; the documentation gains a validated-lanes table and the
  pointer-qualifier contract.
- `glass::nvidia::thread::` provides one-problem-per-thread cuSOLVERDx
  implementations for the supported LAPACK subset. The measured sm_120 and
  sm_87 ladders select it only where it clears the native implementation by
  the tuning margin.

### Changed

- Every test-driver subprocess is time-bounded (`GLASS_RUN_TIMEOUT`, default
  600 s; `GLASS_COMPILE_TIMEOUT` for `nvcc`), so a hung kernel fails its test
  instead of stalling the run.
- Pin pytest-gpu-proof 0.5.0 for Python 3.10 support and signed CUDA compiler
  metadata in fresh GPU receipts.

- **Breaking:** NVIDIA operations now require an explicit execution scope
  (`glass::nvidia::block::op`, `glass::nvidia::warp::op`, or
  `glass::nvidia::thread::op`); the ambiguous bare `glass::nvidia::op`
  re-export is removed.
- **Breaking:** the flat `backend` and `suggested_*` advisor family is replaced
  by `glass::recommend<op,T,dims...>()`, which returns one `execution_plan`
  containing implementation family, execution scope, and launch packing.
  Measured architectures carry paired MathDx and native-only tables.
- **Breaking:** advisor operation names use `op::potrf` and
  `op::ldlt_solve`, and rectangular GEMM shape arguments use conventional
  `(M,N,K)` order.
- `GLASS_TARGET_SM` is the single architecture selector for native dispatch,
  execution plans, and MathDx descriptors; legacy `SMS` remains an input alias.
- `glass::block::riccati_gain` reuses the symmetric `P·B` intermediate
  (`BᵀPA = (PB)ᵀA`), shrinking its shared-scratch requirement from
  `NU²+NX²` to `NU²+NX·NU` scalars and speeding up the fused gain solve.
  Results can shift at ULP level relative to earlier releases;
  `riccati_scratch_bytes<T,NX,NU>()` reflects the smaller footprint.
- `glass::block::pcg` elides trailing barriers that were immediately followed
  by an explicit `__syncthreads()` between composed sub-operations
  (numerically identical, fewer barriers per iteration).
- Compile-time `ger` uses a flat one-thread-per-output work mapping
  (bit-identical results by construction).
- Documented-overload coverage is measured per overload contract — 669
  contracts extracted from Doxygen XML with call-shape evidence
  (`test/api-contracts.json`) — instead of per public name, plus 22 declared
  behavioral correctness obligations checked against the signed receipt.
- The signed GPU receipt is split into eight dependency-scoped shards with
  lazy test-binary compilation; development reruns only affected shards, and
  releases still require a fresh all-shard receipt (now enforced by a
  no-carry verify policy in `release.sh`).
- Layout compatibility of `pcg`/`bdsv` (bit-identical `[L|D|R]` strips +
  padded vectors) is now DECLARED obligation #20 with a receipt-gated
  same-system-both-solvers test, and the tuning docs gain a solver-level
  cutoff calibration recipe (probe → fit → persist).
- `pcg` — and the whole block-scope `_fast` reduction family — is now legal
  at ANY thread count: the warp shuffle folds bound their sync mask to the
  active lanes of a ragged last warp (previously a latent full-mask UB that
  passed by hardware behavior). Multiple-of-32 launches are unchanged
  bit-for-bit and remain the fast path; `test/test_pcg.py` sweeps ragged
  counts again.

### Fixed

- `glass::thread::gemm` returned nondeterministic values, often NaN, when its
  read operand was a pointer selected at runtime between a thread-local array
  filled by an inlined writer and shared memory: nvcc (11.4 and 13.2, on
  sm_72, sm_87 and sm_120) dropped the writer's stores once the operand carried
  `__restrict__`. GLASS no longer declares `__restrict__` on any parameter of
  its own functions (the qualifier was on the gemm and symm operands; removing
  it changed no instruction count in the measured gemm kernels). The
  selected-operand regression `test/test_select.py` covers the case in both
  precisions. Reported by the GRiD HJCD suffix (GRiD guide 7.z79).
- The differential checkers in the trailing-sync, dispatch and NVIDIA-dispatch
  drivers report `+inf` for any non-finite element or a size mismatch; a NaN
  output previously read as zero error because `std::max` keeps the previous
  maximum on a NaN comparison. Each of those drivers gains a `checker_selftest`
  op that injects NaN, ±inf, equal infinities and a size mismatch.
- Test drivers print their outputs from the host after a copy instead of
  through device `printf`, whose FIFO is 1 MB by default on a Jetson AGX Orin
  (8 MB on an RTX 5090) and silently truncated the robotics drivers' larger
  dumps at 2048 values, failing those tests only on Jetson.
- Handoff reloads now also cover `reduce_fast` / `reduce_min_fast`, the block
  `argreduce` fold and the internal box-QP objective and termination scalars,
  so every cross-thread scalar handoff in the block tier goes through
  `cooperative_detail::load`.
- Restricted optimized callers now reload cross-thread handoffs in triangular
  solves, softmax/logsumexp, LU pivot selection/permutation, pivoted inverse,
  pivoted LDLT and symmetric eigendecomposition. This fixes wrong results,
  invalid accesses and divergent control flow seen despite existing barriers
  (including issue #44). Thread-only solves retain ordinary loads.
- Optimized regression coverage now retains the minimal failing caller context
  alongside independent-oracle checks for shared/global memory, runtime sizes,
  launch geometry, pivoting and trailing synchronization.

- `glass-dispatch.cuh` is included in the CMake install file list (previously
  a CMake-installed GLASS could not compile the bare measured-default face).
- CMake propagates the cuBLASDx CUTLASS include path when
  `GLASS_ENABLE_MATHDX` is on.
- `pcg` documentation states the scratch size in BYTES and the dynamic
  shared-memory launch requirement explicitly (the old wording said
  "elements", understating the allocation).

[Unreleased]: https://github.com/A2R-Lab/GLASS/commits/main
