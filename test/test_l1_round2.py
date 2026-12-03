"""Round-2 L1 ops: nrm1_diff (‖x−y‖₁), warp norms (asum / nrm2), and the
row-strided AXPY / COPY block movers.

Thread discipline (see test_hardening_thread_sweep_2026-06-24.md):
  • block elementwise / serial-tail ops  → full THREAD_SWEEP, byte-identical.
  • block warp-shuffle reductions (nrm1_hs) → full sweep, oracle-close (the
    reduction order varies with blockDim, so not byte-identical across counts).
  • warp ops                              → exactly one 32-lane warp.
Varied inputs: normal (mixed sign), mixed-magnitude (stresses the 1-norm/L2
accumulation), and strictly-positive draws.

Precision: every test runs in float and in double (leading `--f64` on the
runner). The double reference is float64 arithmetic on the float32-rounded
operands, compared at near machine precision.
"""

import os
import subprocess
from conftest import RUN_TIMEOUT
import tempfile

import numpy as np
import pytest

from conftest import THREAD_SWEEP, make_vec, DTYPES, f32exact, below_float

RTOL, ATOL = 1e-4, 1e-4
WARP = 32


def _write(arr, file_dtype=np.float32):
    f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    np.asarray(arr, dtype=file_dtype).tofile(f)
    f.close()
    return f.name


def _run(bins, args, dtype="f32", operands="f32"):
    """operands='f64' (with dtype='f64') passes `--f64x`: the operand files are
    native float64 (write them with _write(arr, np.float64))."""
    switch = [] if dtype == "f32" else ["--f64x"] if operands == "f64" else ["--f64"]
    out_dt = np.float64 if dtype == "f64" else np.float32
    cmd = [str(bins["l1_round2"])] + switch + [str(a) for a in args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    if res.returncode != 0:
        raise RuntimeError(f"runner failed:\n{res.stderr}")
    return [np.fromstring(l, sep=" ").astype(out_dt)
            for l in res.stdout.strip().split("\n") if l.strip()]


# f64 bounds: these are sums of non-negative terms (1-norms, sums of squares) or
# single multiply-adds, so a few ulps suffice — far below a float narrowing.
F64_SCALAR = dict(rtol=1e-12, atol=1e-14)
F64_ELEM = dict(rtol=1e-13, atol=1e-14)


def _ops(dtype, *arrs):
    """Operands in the precision the reference is computed in: unchanged
    float32 for f32, the exactly-widened float64 values for f64."""
    out = tuple(f32exact(a) if dtype == "f64" else a for a in arrs)
    return out[0] if len(out) == 1 else out


def _tol(dtype, **f32):
    return F64_SCALAR if dtype == "f64" else f32


# ─── nrm1_diff ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed", "pos"])
@pytest.mark.parametrize("n", [7, 20, 65])
def test_nrm1_diff_lowmem(bins, n, kind, dtype):
    """low_memory ‖x−y‖₁: oracle-correct and byte-identical across the full sweep."""
    x, y = _ops(dtype, make_vec(n, seed=1, kind=kind), make_vec(n, seed=2, kind=kind))
    xf, yf = _write(x), _write(y)
    try:
        expected = np.abs(x - y).sum()
        ref = None
        for t in THREAD_SWEEP:
            out = _run(bins, ["nrm1_lm", t, n, xf, yf], dtype)[0][0]
            assert np.allclose(out, expected, **_tol(dtype, rtol=RTOL, atol=ATOL)), f"t={t}: {out} vs {expected}"
            if ref is None:
                ref = out
            else:
                assert out == ref, f"t={t}: non-invariant ({out} vs {ref})"
    finally:
        os.unlink(xf); os.unlink(yf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed"])
@pytest.mark.parametrize("n", [7, 20, 65])
def test_nrm1_diff_highspeed(bins, n, kind, dtype):
    """high_speed ‖x−y‖₁: oracle-correct across the full sweep (warp-shuffle reduce
    order varies with blockDim → close, not byte-identical)."""
    x, y = _ops(dtype, make_vec(n, seed=3, kind=kind), make_vec(n, seed=4, kind=kind))
    xf, yf = _write(x), _write(y)
    try:
        expected = np.abs(x - y).sum()
        for t in THREAD_SWEEP:
            out = _run(bins, ["nrm1_hs", t, n, xf, yf], dtype)[0][0]
            assert np.allclose(out, expected, **_tol(dtype, rtol=1e-3, atol=1e-3)), f"t={t}: {out} vs {expected}"
    finally:
        os.unlink(xf); os.unlink(yf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed", "pos"])
@pytest.mark.parametrize("n", [7, 33, 65])
def test_nrm1_diff_warp(bins, n, kind, dtype):
    """warp ‖x−y‖₁ at one warp, matching the oracle."""
    x, y = _ops(dtype, make_vec(n, seed=5, kind=kind), make_vec(n, seed=6, kind=kind))
    xf, yf = _write(x), _write(y)
    try:
        out = _run(bins, ["nrm1_warp", WARP, n, xf, yf], dtype)[0][0]
        assert np.allclose(out, np.abs(x - y).sum(), **_tol(dtype, rtol=1e-3, atol=1e-3))
    finally:
        os.unlink(xf); os.unlink(yf)


# ─── warp norms ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed", "pos"])
@pytest.mark.parametrize("n", [7, 33, 65])
def test_warp_asum(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=7, kind=kind))
    xf = _write(x)
    try:
        out = _run(bins, ["warp_asum", WARP, n, xf], dtype)[0][0]
        assert np.allclose(out, np.abs(x).sum(), **_tol(dtype, rtol=1e-3, atol=1e-3))
    finally:
        os.unlink(xf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["normal", "mixed", "pos"])
@pytest.mark.parametrize("n", [7, 33, 65])
def test_warp_nrm2(bins, n, kind, dtype):
    x = _ops(dtype, make_vec(n, seed=8, kind=kind))
    xf = _write(x)
    try:
        out = _run(bins, ["warp_nrm2", WARP, n, xf], dtype)[0][0]
        assert np.allclose(out, np.linalg.norm(x), **_tol(dtype, rtol=1e-3, atol=1e-3))
    finally:
        os.unlink(xf)


# ─── row-strided AXPY / COPY ──────────────────────────────────────────────────
# Shapes match the harness table: 0=(14,14,21,14) PDDP, 1=(6,5,8,6), 2=(4,4,4,4).
SHAPES = {0: (14, 14, 21, 14), 1: (6, 5, 8, 6), 2: (4, 4, 4, 4)}


def _rs_io(shape_id, seed, dtype="f32"):
    M, N, YRS, XRS = SHAPES[shape_id]
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((XRS, N)).astype(np.float32)
    Y = rng.standard_normal((YRS, N)).astype(np.float32)
    X, Y = _ops(dtype, X, Y)
    return M, N, YRS, XRS, X, Y


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape_id", [0, 1, 2])
@pytest.mark.parametrize("op,copy", [("rsaxpy", False), ("rscopy", True)])
def test_row_strided_block(bins, op, copy, shape_id, dtype):
    """Block row-strided AXPY/COPY: oracle-correct, byte-identical across the full
    sweep (each (r,c) written once → no reduction, exact invariance)."""
    M, N, YRS, XRS, X, Y = _rs_io(shape_id, seed=10 + shape_id, dtype=dtype)
    alpha = 0.5
    expected = Y.copy()
    if copy:
        expected[:M, :N] = alpha * X[:M, :N]
    else:
        expected[:M, :N] += alpha * X[:M, :N]
    Xf = _write(np.asfortranarray(X).ravel(order="F"))
    try:
        ref = None
        for t in THREAD_SWEEP:
            Yf = _write(np.asfortranarray(Y).ravel(order="F"))
            try:
                flat = _run(bins, [op, t, shape_id, alpha, Xf, Yf], dtype)[0]
                got = flat.reshape((YRS, N), order="F")
                assert np.allclose(got, expected, **(F64_ELEM if dtype == "f64" else dict(rtol=1e-5, atol=1e-5))), f"{op} shape={shape_id} t={t}"
                if ref is None:
                    ref = flat
                else:
                    assert np.array_equal(flat, ref), f"{op} t={t}: non-invariant"
            finally:
                os.unlink(Yf)
    finally:
        os.unlink(Xf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape_id", [0, 1, 2])
@pytest.mark.parametrize("op,copy", [("rsaxpy_warp", False), ("rscopy_warp", True)])
def test_row_strided_warp(bins, op, copy, shape_id, dtype):
    """Warp row-strided AXPY/COPY at one warp, matching the block/oracle."""
    M, N, YRS, XRS, X, Y = _rs_io(shape_id, seed=20 + shape_id, dtype=dtype)
    alpha = -1.5
    expected = Y.copy()
    if copy:
        expected[:M, :N] = alpha * X[:M, :N]
    else:
        expected[:M, :N] += alpha * X[:M, :N]
    Xf = _write(np.asfortranarray(X).ravel(order="F"))
    Yf = _write(np.asfortranarray(Y).ravel(order="F"))
    try:
        flat = _run(bins, [op, WARP, shape_id, alpha, Xf, Yf], dtype)[0]
        got = flat.reshape((YRS, N), order="F")
        assert np.allclose(got, expected, **(F64_ELEM if dtype == "f64" else dict(rtol=1e-5, atol=1e-5))), f"{op} shape={shape_id}"
    finally:
        os.unlink(Xf); os.unlink(Yf)


# Native double operands: every entry of X and Y rounds to 1.0f, so a mover
# that narrows to float writes a constant and the exact check fails. With
# alpha = +-1 the copy is a pure move and the axpy sum is exact in double.
@pytest.mark.parametrize("shape_id", [0, 1, 2])
@pytest.mark.parametrize("alpha", [1.0, -1.0])
@pytest.mark.parametrize("op,copy,threads", [
    ("rscopy", True, 33), ("rscopy", True, 256), ("rsaxpy", False, 33),
    ("rscopy_warp", True, WARP), ("rsaxpy_warp", False, WARP)])
def test_row_strided_preserves_double_operands(bins, op, copy, threads, alpha, shape_id):
    M, N, YRS, XRS = SHAPES[shape_id]
    X = below_float(XRS * N, seed=30 + shape_id).reshape(XRS, N)
    Y = below_float(YRS * N, seed=40 + shape_id).reshape(YRS, N) + 2.0 ** -32
    assert len(set(np.concatenate([X.ravel(), Y.ravel()]).astype(np.float32))) == 1
    expected = Y.copy()
    if copy:
        expected[:M, :N] = alpha * X[:M, :N]
    else:
        expected[:M, :N] += alpha * X[:M, :N]
    Xf = _write(np.asfortranarray(X).ravel(order="F"), np.float64)
    Yf = _write(np.asfortranarray(Y).ravel(order="F"), np.float64)
    try:
        flat = _run(bins, [op, threads, shape_id, alpha, Xf, Yf], "f64", operands="f64")[0]
    finally:
        os.unlink(Xf); os.unlink(Yf)
    assert np.array_equal(flat.reshape((YRS, N), order="F"), expected)
