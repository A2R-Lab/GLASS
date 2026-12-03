"""L1 GLASS function tests — NumPy oracle + canonical thread-count sweep.

Thread discipline (see docs/open-tasks/test_hardening_thread_sweep_2026-06-24.md):
  • elementwise / halving-tree / serial-tail ops → BYTE-IDENTICAL output across
    the sweep (cg, simple, simple_lm versions).
  • warp-shuffle reductions (simple_hs / *_fast) → oracle-close at every count;
    the per-thread partial grouping varies with blockDim, so byte-identity
    across counts is not the contract there.
  • warp:: ops → exactly one 32-lane warp (never swept).
  • prefix sums document `n <= blockDim.x`, so they sweep only counts >= n.

The CUDA runner takes the block size as a runtime arg:
    ./test_l1 [--f64] <op> <ver> <threads> <n> [args...] [files...]

Precision: every test runs in float and in double (`dtype` from DTYPES). The
double reference is computed in float64 from the float32-rounded operands
(`_ops`), and compared at near machine precision (`_close` / `_rel_ok`), far
below anything a float instantiation could reach.
Most tests sweep THREAD_SWEEP_CORE; the *_full_sweep tests cover the full
canonical THREAD_SWEEP at a representative odd non-boundary size (57).
Inputs vary between 'normal' (mixed sign) and 'mixed' (alternating 1e3/1e-3
magnitudes — stresses reductions/1-norms) via conftest.make_vec.
"""

import numpy as np
import pytest
from conftest import (run_op, THREAD_SWEEP, THREAD_SWEEP_CORE, make_vec, DTYPES,
                      f32exact, below_float)

RNG = np.random.default_rng(42)

ATOL = 1e-5
RTOL = 1e-4

# (n, input kind) pairs: every op sees >= 2 input kinds across its size matrix.
SIZED_KINDS = [(8, "normal"), (64, "mixed"), (256, "normal")]
SIZES = [8, 64, 256]

CG_SIMPLE = ["cg", "simple"]
CG_LM_HS  = ["cg", "simple_lm", "simple_hs"]

# versions whose result is required to be byte-identical across block sizes
# (halving-tree / serial-tail); simple_hs is the warp-shuffle strategy whose
# summation grouping legitimately changes with blockDim.
EXACT_VERSIONS = ("cg", "simple", "simple_lm")


# f64 bounds. Elementwise ops are one or two correctly rounded operations, so
# the only slack needed is an FMA-contraction ulp on |x| ~ 1e3 operands (1e-13).
# Reductions accumulate a few ulps of sum|x|. Both sit orders of magnitude below
# the 6e-8 relative error of a float narrowing.
F64_RTOL, F64_ATOL = 1e-13, 1e-12
F64_REDUCE_RTOL = 1e-11


def _ops(dtype, *arrs):
    """Operands in the precision the reference is computed in: unchanged
    float32 for f32, the exactly-widened float64 values for f64."""
    out = tuple(f32exact(a) if dtype == "f64" else a for a in arrs)
    return out[0] if len(out) == 1 else out


def _close(dtype, got, expected, rtol=RTOL, atol=ATOL):
    """allclose at the test's float tolerance, or at the f64 bound."""
    if dtype == "f64":
        return np.allclose(got, expected, rtol=F64_RTOL, atol=F64_ATOL)
    return np.allclose(got, expected, rtol=rtol, atol=atol)


def _unchanged(dtype, after, before):
    """Input came back untouched: %.8g print tolerance in float, bit-exact in
    double (%.17g round-trips)."""
    if dtype == "f64":
        return np.array_equal(after, before)
    return np.allclose(after, before, rtol=1e-6, atol=0.0)


def _rel_ok(got, expected, rtol=2e-3, dtype="f32"):
    """Scalar closeness with a relative-dominant tolerance (mixed-magnitude
    inputs make absolute tolerances meaningless)."""
    if dtype == "f64":
        rtol = F64_REDUCE_RTOL
    return abs(float(got) - float(expected)) <= rtol * max(1.0, abs(float(expected)))


def sweep_exact(binary, op, version, args, inputs, sweep=THREAD_SWEEP_CORE,
                dtype="f32"):
    """Run `op` at every thread count in `sweep`; assert the output is
    BYTE-IDENTICAL at every count and return the first result."""
    ref = None
    for th in sweep:
        r = run_op(binary, op, version, [th] + list(args), inputs, dtype=dtype)
        if ref is None:
            ref = r
        elif isinstance(ref, list):
            for a, b in zip(ref, r):
                assert np.array_equal(a, b), \
                    f"{op}/{version}: thread-count non-invariance at {th} threads"
        else:
            assert np.array_equal(ref, r), \
                f"{op}/{version}: thread-count non-invariance at {th} threads"
    return ref


def sweep_scalar(binary, op, version, args, inputs, expected,
                 sweep=THREAD_SWEEP_CORE, exact=True, rtol=2e-3, dtype="f32"):
    """Scalar-reduction sweep: oracle-close at every count; byte-identical
    across counts when `exact` (halving/serial strategies)."""
    ref = None
    for th in sweep:
        r = run_op(binary, op, version, [th] + list(args), inputs, dtype=dtype)
        got = r[0] if not isinstance(r, list) else r[0][0]
        assert _rel_ok(got, expected, rtol, dtype), \
            f"{op}/{version} threads={th}: {got} vs {expected}"
        if exact:
            if ref is None:
                ref = got
            else:
                assert got == ref, \
                    f"{op}/{version}: thread-count non-invariance at {th} threads"


# ─── axpy ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_axpy(bins, n, kind, version, dtype):
    alpha = 1.5
    x = _ops(dtype, make_vec(n, seed=n + 1, kind=kind))
    y = _ops(dtype, make_vec(n, seed=n + 2, kind=kind))
    result = sweep_exact(bins["l1"], "axpy", version, [n, alpha], [x, y], dtype=dtype)
    assert _close(dtype, result, alpha * x + y)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed"])
def test_axpy_full_sweep(bins, kind, dtype):
    """Representative elementwise op over the FULL canonical sweep."""
    n, alpha = 57, -1.25
    x = _ops(dtype, make_vec(n, seed=3, kind=kind))
    y = _ops(dtype, make_vec(n, seed=4, kind=kind))
    result = sweep_exact(bins["l1"], "axpy", "simple", [n, alpha], [x, y],
                         sweep=THREAD_SWEEP, dtype=dtype)
    assert _close(dtype, result, alpha * x + y)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_axpy_out_of_place(bins, n, kind, version, dtype):
    """z = alpha*x + y overload (separate destination)."""
    alpha = -0.7
    x = _ops(dtype, make_vec(n, seed=n + 3, kind=kind))
    y = _ops(dtype, make_vec(n, seed=n + 4, kind=kind))
    result = sweep_exact(bins["l1"], "axpy3", version, [n, alpha], [x, y], dtype=dtype)
    assert _close(dtype, result, alpha * x + y)


# ─── axpby ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_axpby(bins, n, kind, version, dtype):
    alpha, beta = 1.5, 0.3
    x = _ops(dtype, make_vec(n, seed=n + 5, kind=kind))
    y = _ops(dtype, make_vec(n, seed=n + 6, kind=kind))
    result = sweep_exact(bins["l1"], "axpby", version, [n, alpha, beta], [x, y], dtype=dtype)
    assert _close(dtype, result, alpha * x + beta * y)


# ─── copy ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_copy(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 7, kind=kind))
    result = sweep_exact(bins["l1"], "copy", version, [n], [x], dtype=dtype)
    assert _close(dtype, result, x)


# ─── scal ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_scal(bins, n, kind, version, dtype):
    alpha = 2.5
    x = _ops(dtype, make_vec(n, seed=n + 8, kind=kind))
    result = sweep_exact(bins["l1"], "scal", version, [n, alpha], [x], dtype=dtype)
    assert _close(dtype, result, alpha * x)


# ─── swap ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_swap(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 9, kind=kind))
    y = _ops(dtype, make_vec(n, seed=n + 10, kind=kind))
    result = sweep_exact(bins["l1"], "swap", version, [n], [x, y], dtype=dtype)
    assert _close(dtype, result[0], y)
    assert _close(dtype, result[1], x)


# ─── movers on native double operands ─────────────────────────────────────────
# Float32 operand files cannot show a mover that narrows: the narrowed value
# equals the operand. These operands differ only below float resolution (they
# all round to 1.0f), so exact preservation requires a double path end to end.

@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_movers_preserve_double_operands(bins, version, threads):
    n = 67
    x, y = below_float(n, seed=1), below_float(n, seed=2) + 2.0 ** -32
    assert len(set(x.astype(np.float32))) == 1, "operands must collapse in float"

    def run(op, args, inputs):
        return run_op(bins["l1"], op, version, [threads] + args, inputs,
                      dtype="f64", operands="f64")

    assert np.array_equal(run("copy", [n], [x]), x)
    swapped = run("swap", [n], [x, y])
    assert np.array_equal(swapped[0], y) and np.array_equal(swapped[1], x)
    N, M = 6, 9
    A = below_float(N * M, seed=3).reshape(N, M)
    At = run("transpose", [N, M], [A.ravel(order="F")]).reshape(M, N, order="F")
    assert np.array_equal(At, A.T)


# ─── dot ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_LM_HS)
def test_dot(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 11, kind=kind))
    y = _ops(dtype, make_vec(n, seed=n + 12, kind=kind))
    expected = np.dot(x.astype(np.float64), y.astype(np.float64))
    sweep_scalar(bins["l1"], "dot", version, [n], [x, y], expected,
                 exact=(version in EXACT_VERSIONS), dtype=dtype)


# ─── reduce ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_LM_HS)
def test_reduce(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 13, kind=kind))
    expected = float(np.sum(x.astype(np.float64)))
    sweep_scalar(bins["l1"], "reduce", version, [n], [x], expected,
                 exact=(version in EXACT_VERSIONS), dtype=dtype)


# ─── reduce_fast register-partial overload ─────────────────────────────
# Each thread forms a per-thread partial (strided slice of x) and passes it
# directly to reduce(partial, scratch); the returned block total is broadcast to
# every thread. Partial grouping varies with blockDim → oracle-close per count.

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
def test_reduce_partial(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 14, kind=kind))
    expected = float(np.sum(x.astype(np.float64)))
    sweep_scalar(bins["l1"], "reduce_partial", "simple_hs", [n], [x], expected,
                 exact=False, dtype=dtype)


# ─── reduce_fast_min register-partial overload ─────────────────────────
# Min twin of test_reduce_partial. Exact: min selects an input element, so no
# summation-order rounding — unlike the sum overload it must match the oracle
# bit-for-bit at every thread count.

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
def test_reduce_min_partial(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 17, kind=kind))
    expected = float(np.min(x.astype(np.float64)))
    # exact=True: min SELECTS an input element rather than accumulating, so unlike
    # the sum overload there is no grouping-dependent rounding — it must hit the
    # oracle and stay byte-identical across every thread count.
    sweep_scalar(bins["l1"], "reduce_min_partial", "simple_hs", [n], [x], expected,
                 exact=True, dtype=dtype)


# ─── warp::reduce (single warp, always launched <<<1,32>>>) ───────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
def test_reduce_warp(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 15, kind=kind))
    result = run_op(bins["l1"], "reduce", "warp", args=[32, n], inputs=[x], dtype=dtype)
    expected = float(np.sum(x.astype(np.float64)))
    assert _rel_ok(result[0], expected, dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
def test_reduce_partial_warp(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 16, kind=kind))
    result = run_op(bins["l1"], "reduce_partial", "warp", args=[32, n], inputs=[x], dtype=dtype)
    expected = float(np.sum(x.astype(np.float64)))
    assert _rel_ok(result[0], expected, dtype=dtype)


# ─── nrm2 ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_LM_HS)
def test_nrm2(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 17, kind=kind))
    expected = float(np.linalg.norm(x.astype(np.float64)))
    sweep_scalar(bins["l1"], "nrm2", version, [n], [x], expected,
                 exact=(version in EXACT_VERSIONS), dtype=dtype)


# ─── vector_norm (non-destructive ‖a‖₂ into out[0]) ───────────────────────────
# All three strategies: bare default (halving tree), _lowmem (thread-0 serial),
# _fast (warp shuffle + inter-warp scratch, sized per reduce_fast_scratch_bytes
# in the runner). The runner prints out[0] AND the input vector afterwards so
# we can prove the input is untouched (the destructive nrm2's whole point).

VN_VERSIONS = ["simple", "simple_lm", "simple_hs"]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS + [(57, "pos")])
@pytest.mark.parametrize("version", VN_VERSIONS)
def test_vector_norm(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 18, kind=kind))
    expected = float(np.linalg.norm(x.astype(np.float64)))
    exact = version in EXACT_VERSIONS
    ref = None
    for th in THREAD_SWEEP_CORE:
        norm_line, a_after = run_op(bins["l1"], "vector_norm", version,
                                    args=[th, n], inputs=[x], dtype=dtype)
        assert _rel_ok(norm_line[0], expected, dtype=dtype), \
            f"vector_norm/{version} threads={th}: {norm_line[0]} vs {expected}"
        # non-destructive: input must come back unchanged (%.8g print tolerance;
        # the f64 %.17g print round-trips, so there it is bit-exact)
        assert _unchanged(dtype, a_after, x), \
            f"vector_norm/{version} threads={th}: input vector was clobbered"
        if exact:
            if ref is None:
                ref = norm_line[0]
            else:
                assert norm_line[0] == ref, \
                    f"vector_norm/{version}: non-invariance at {th} threads"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed"])
@pytest.mark.parametrize("version", VN_VERSIONS)
def test_vector_norm_full_sweep(bins, version, kind, dtype):
    n = 57
    x = _ops(dtype, make_vec(n, seed=19, kind=kind))
    expected = float(np.linalg.norm(x.astype(np.float64)))
    exact = version in EXACT_VERSIONS
    ref = None
    for th in THREAD_SWEEP:
        norm_line, a_after = run_op(bins["l1"], "vector_norm", version,
                                    args=[th, n], inputs=[x], dtype=dtype)
        assert _rel_ok(norm_line[0], expected, dtype=dtype), \
            f"vector_norm/{version} threads={th}: {norm_line[0]} vs {expected}"
        assert _unchanged(dtype, a_after, x), \
            f"vector_norm/{version} threads={th}: input vector was clobbered"
        if exact:
            if ref is None:
                ref = norm_line[0]
            else:
                assert norm_line[0] == ref, \
                    f"vector_norm/{version}: non-invariance at {th} threads"


# ─── infnorm (halving max-reduce → byte-identical) ────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_infnorm(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 20, kind=kind))
    expected = float(np.max(np.abs(x)))
    sweep_scalar(bins["l1"], "infnorm", version, [n], [x], expected, exact=True, dtype=dtype)


# ─── asum ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_LM_HS)
def test_asum(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 21, kind=kind))
    expected = float(np.sum(np.abs(x).astype(np.float64)))
    sweep_scalar(bins["l1"], "asum", version, [n], [x], expected,
                 exact=(version in EXACT_VERSIONS), dtype=dtype)


# ─── reductions: FULL canonical sweep at an odd non-boundary size ─────────────

REDUCTION_ORACLES = {
    "dot":    (2, lambda x, y: float(np.dot(x.astype(np.float64), y.astype(np.float64)))),
    "reduce": (1, lambda x: float(np.sum(x.astype(np.float64)))),
    "nrm2":   (1, lambda x: float(np.linalg.norm(x.astype(np.float64)))),
    "asum":   (1, lambda x: float(np.sum(np.abs(x).astype(np.float64)))),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", sorted(REDUCTION_ORACLES))
@pytest.mark.parametrize("version", ["simple_lm", "simple_hs"])
@pytest.mark.parametrize("kind", ["normal", "mixed"])
def test_reduction_full_sweep(bins, op, version, kind, dtype):
    """dot/reduce/nrm2/asum over the FULL THREAD_SWEEP: oracle-close at every
    count; the serial-tail (_lowmem) strategy additionally byte-identical."""
    n = 57
    nin, oracle = REDUCTION_ORACLES[op]
    vecs = [make_vec(n, seed=30 + i, kind=kind) for i in range(nin)]
    expected = oracle(*vecs)
    sweep_scalar(bins["l1"], op, version, [n], vecs, expected,
                 sweep=THREAD_SWEEP, exact=(version in EXACT_VERSIONS), dtype=dtype)


# ─── clip ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_clip(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 22, kind=kind))
    lo = _ops(dtype, np.full(n, -0.5, dtype=np.float32))
    hi = _ops(dtype, np.full(n,  0.5, dtype=np.float32))
    result = sweep_exact(bins["l1"], "clip", version, [n], [x, lo, hi], dtype=dtype)
    assert _close(dtype, result, np.clip(x, lo, hi))


# ─── set_const ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_set_const(bins, n, version, dtype):
    alpha = 3.14
    result = sweep_exact(bins["l1"], "set_const", version, [n, alpha], [], dtype=dtype)
    # the driver parses alpha with atof and converts to T: float32(3.14) in
    # float, the float64 3.14 in double (which a float narrowing cannot hit)
    expected = np.full(n, alpha, dtype=np.float64 if dtype == "f64" else np.float32)
    assert _close(dtype, result, expected)


# ─── set_identity ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [4, 8, 16])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_loadIdentity(bins, n, version, dtype):
    result = sweep_exact(bins["l1"], "set_identity", version, [n], [], dtype=dtype)
    # column-major identity: reshape as (n, n) Fortran order
    mat = result.reshape(n, n, order='F')
    assert _close(dtype, mat, np.eye(n, dtype=np.float32))


# ─── add_identity ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [4, 8, 16])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_addI(bins, n, version, dtype):
    alpha = 0.5
    A = _ops(dtype, RNG.random((n, n)).astype(np.float32))
    A_col = np.asfortranarray(A)
    result = sweep_exact(bins["l1"], "add_identity", version, [n, alpha],
                         [A_col.ravel(order='F')], dtype=dtype)
    expected = A + alpha * np.eye(n, dtype=np.float32)
    mat = result.reshape(n, n, order='F')
    assert _close(dtype, mat, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,dc", [(8, 3), (8, 8), (16, 1)])
def test_addI_partial(bins, n, dc, dtype):
    alpha = 0.5
    A = _ops(dtype, RNG.random((n, n)).astype(np.float32))
    A_col = np.asfortranarray(A)
    result = sweep_exact(bins["l1"], "add_identity_partial", "simple",
                         [n, alpha, dc], [A_col.ravel(order='F')], dtype=dtype)
    eye = np.zeros((n, n), dtype=np.float32)
    for i in range(dc):
        eye[i, i] = 1.0
    expected = A + alpha * eye
    mat = result.reshape(n, n, order='F')
    assert _close(dtype, mat, expected)


# ─── transpose ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N,M", [(4, 6), (8, 8), (12, 4)])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_transpose(bins, N, M, version, dtype):
    A = _ops(dtype, (RNG.standard_normal((N, M))).astype(np.float32))
    A_col = np.asfortranarray(A)  # column-major
    result = sweep_exact(bins["l1"], "transpose", version, [N, M],
                         [A_col.ravel(order='F')], dtype=dtype)
    # Result is MxN in column-major order
    mat = result.reshape(M, N, order='F')
    assert _close(dtype, mat, A.T)


# ─── elementwise ops ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
@pytest.mark.parametrize("op,ref", [
    ("elementwise_add",  lambda a, b: a + b),
    ("elementwise_sub",  lambda a, b: a - b),
    ("elementwise_mult", lambda a, b: a * b),
    ("elementwise_max",  np.maximum),
    ("elementwise_min",  np.minimum),
])
def test_elementwise_binary(bins, n, kind, version, op, ref, dtype):
    a = _ops(dtype, make_vec(n, seed=n + 23, kind=kind))
    b = _ops(dtype, make_vec(n, seed=n + 24, kind=kind))
    result = sweep_exact(bins["l1"], op, version, [n], [a, b], dtype=dtype)
    assert _close(dtype, result, ref(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_elementwise_abs(bins, n, kind, version, dtype):
    a = _ops(dtype, make_vec(n, seed=n + 25, kind=kind))
    result = sweep_exact(bins["l1"], "elementwise_abs", version, [n], [a], dtype=dtype)
    assert _close(dtype, result, np.abs(a))


# ─── dot_strided ──────────────────────────────────────────────────────────────
# Per-thread primitive launched <<<1,1>>> by design — no thread sweep.

DOT_STRIDED_SHAPES = [
    (4, 4, 1),   # x_size=16, y_size=4
    (6, 1, 1),   # x_size=6,  y_size=6
    (6, 6, 1),   # x_size=36, y_size=6
    (6, 6, 6),   # x_size=36, y_size=36
]


def _make_test_vec(size, case):
    if case == "positive": return RNG.random(size).astype(np.float32)
    if case == "negative": return -RNG.random(size).astype(np.float32)
    if case == "mixed":    return (RNG.random(size) - 0.5).astype(np.float32)
    if case == "zero":     return np.zeros(size, dtype=np.float32)
    if case == "tiny":     return (RNG.random(size) * 1e-6).astype(np.float32)
    raise ValueError(case)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,sx,sy", DOT_STRIDED_SHAPES)
@pytest.mark.parametrize("case", ["positive", "negative", "mixed", "zero", "tiny"])
def test_dot_strided(bins, n, sx, sy, case, dtype):
    x = _ops(dtype, _make_test_vec(n * sx, case))
    y = _ops(dtype, _make_test_vec(n * sy, case))
    # args: <threads> then the required <n> positional (unused by this dispatch)
    result = run_op(bins["l1"], f"dot_strided_{n}_{sx}_{sy}", "simple",
                    args=[1, 0], inputs=[x, y], dtype=dtype)
    expected = sum(float(x[i * sx]) * float(y[i * sy]) for i in range(n))
    if dtype == "f64":
        # condition-aware: a few ulps of sum|x_i*y_i| (also tight for the 1e-12
        # products of the "tiny" case, where a fixed atol would hide a narrowing)
        scale = sum(abs(float(x[i * sx]) * float(y[i * sy])) for i in range(n))
        assert abs(float(result[0]) - expected) <= 1e-14 * scale
    else:
        assert np.isclose(float(result[0]), expected, rtol=RTOL, atol=ATOL)


# ─── dot_strided_coalesced ──────────────────────────────────────────────────
# Block-cooperative sibling of dot_strided: same value, coalesced global loads.
# "simple" version dispatches the per-thread dot_strided reference (thread 0
# writes); "simple_hs" dispatches the coalesced block-reduction primitive.
# The block reduction's partial grouping varies with blockDim → oracle-close
# at every swept count (not byte-identical).

DOT_COALESCED_SHAPES = [
    (64, 64, 64),   # x,y = 4096 each; stride 64 (column of a 64-wide row-major mat)
    (256, 256, 1),  # x = 65536, y = 256; large x stride, unit y stride
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,sx,sy", DOT_COALESCED_SHAPES)
def test_dot_strided_coalesced(bins, n, sx, sy, dtype):
    x = _ops(dtype, (RNG.random(n * sx) - 0.5).astype(np.float32))
    y = _ops(dtype, (RNG.random(n * sy) - 0.5).astype(np.float32))
    op = f"dot_coalesced_{n}_{sx}_{sy}"
    expected = sum(float(x[i * sx]) * float(y[i * sy]) for i in range(n))
    # f64: a few ulps of sum|x_i*y_i| (n <= 256 terms), not the float tolerance
    scale = sum(abs(float(x[i * sx]) * float(y[i * sy])) for i in range(n))
    tol = (dict(rtol=0.0, atol=1e-13 * scale) if dtype == "f64"
           else dict(rtol=1e-3, atol=1e-4))
    reference = run_op(bins["l1"], op, "simple", args=[64, 0], inputs=[x, y], dtype=dtype)
    assert np.isclose(float(reference[0]), expected, **tol)
    for th in THREAD_SWEEP_CORE:
        coalesced = run_op(bins["l1"], op, "simple_hs", args=[th, 0], inputs=[x, y], dtype=dtype)
        assert np.isclose(float(coalesced[0]), expected, **tol), \
            f"{op} threads={th}"


# ─── prefix sum ───────────────────────────────────────────────────────────────
# Documented contract: n must not exceed blockDim.x (tid-indexed Hillis-Steele
# scan, no grid stride) — so the sweep uses only thread counts >= n.

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", [(8, "normal"), (32, "mixed"), (64, "normal")])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_prefix_sum_excl(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 26, kind=kind))
    sweep = [t for t in THREAD_SWEEP if t >= n]
    result = sweep_exact(bins["l1"], "prefix_sum_excl", version, [n], [x], sweep=sweep, dtype=dtype)
    expected = np.concatenate([[0], np.cumsum(x.astype(np.float64))[:-1]])
    assert _close(dtype, result, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", [(8, "normal"), (32, "mixed"), (64, "normal")])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_prefix_sum_incl(bins, n, kind, version, dtype):
    x = _ops(dtype, make_vec(n, seed=n + 27, kind=kind))
    sweep = [t for t in THREAD_SWEEP if t >= n]
    result = sweep_exact(bins["l1"], "prefix_sum_incl", version, [n], [x], sweep=sweep, dtype=dtype)
    expected = np.cumsum(x.astype(np.float64))
    assert _close(dtype, result, expected, rtol=1e-3, atol=1e-3)


# ── comparison / logic / scalar elementwise ──────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
@pytest.mark.parametrize("op,ref", [
    ("elementwise_less_than",       lambda a, b: (a < b).astype(np.float32)),
    ("elementwise_more_than",       lambda a, b: (a > b).astype(np.float32)),
    ("elementwise_less_than_or_eq", lambda a, b: (a <= b).astype(np.float32)),
])
def test_elementwise_compare(bins, n, kind, version, op, ref, dtype):
    a = _ops(dtype, make_vec(n, seed=n + 28, kind=kind))
    b = _ops(dtype, make_vec(n, seed=n + 29, kind=kind))
    result = sweep_exact(bins["l1"], op, version, [n], [a, b], dtype=dtype)
    assert _close(dtype, result, ref(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_elementwise_and(bins, n, version, dtype):
    # logical AND needs zeros to exercise both branches
    a = _ops(dtype, RNG.integers(0, 2, n).astype(np.float32))
    b = _ops(dtype, RNG.integers(0, 2, n).astype(np.float32))
    result = sweep_exact(bins["l1"], "elementwise_and", version, [n], [a, b], dtype=dtype)
    assert _close(dtype, result, ((a != 0) & (b != 0)).astype(np.float32))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_elementwise_not(bins, n, version, dtype):
    a = _ops(dtype, RNG.integers(0, 2, n).astype(np.float32))
    result = sweep_exact(bins["l1"], "elementwise_not", version, [n], [a], dtype=dtype)
    assert _close(dtype, result, (a == 0).astype(np.float32))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
@pytest.mark.parametrize("version", CG_SIMPLE)
@pytest.mark.parametrize("op,ref", [
    ("elementwise_mult_scalar", lambda a, s: a * s),
    ("elementwise_max_scalar",  lambda a, s: np.maximum(a, s)),
    ("elementwise_min_scalar",  lambda a, s: np.minimum(a, s)),
])
def test_elementwise_scalar(bins, n, kind, version, op, ref, dtype):
    a = _ops(dtype, make_vec(n, seed=n + 30, kind=kind))
    s = np.float32(0.5)
    result = sweep_exact(bins["l1"], op, version, [n, float(s)], [a], dtype=dtype)
    assert _close(dtype, result, ref(a, s))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n,kind", SIZED_KINDS)
def test_elementwise_less_than_scalar(bins, n, kind, dtype):
    a = _ops(dtype, make_vec(n, seed=n + 31, kind=kind))
    s = np.float32(0.5)
    result = sweep_exact(bins["l1"], "elementwise_less_than_scalar", "simple",
                         [n, float(s)], [a], dtype=dtype)
    assert _close(dtype, result, (a < s).astype(np.float32))


@pytest.mark.parametrize("dtype", DTYPES)
def test_reduced_tree32(bins, dtype):
    """The shared 32-way tree-reduction primitive, direct: sum of 32 partials."""
    x = _ops(dtype, RNG.random(32).astype(np.float32))
    result = run_op(bins["l1"], "reduced_tree32", "simple", [32], [x], dtype=dtype)
    tol = dict(rtol=1e-13, atol=0.0) if dtype == "f64" else dict(rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result[0], np.sum(x.astype(np.float64)), **tol)
