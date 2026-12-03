"""Contraction-parallel GEMV / SYRK (glass::gemv_reduced / glass::syrk_reduced).

Validates against NumPy. Within a surface the result is thread-count invariant
(bit-identical across block sizes); across surfaces it agrees to tolerance (FMA
may fuse differently per instantiation), so cross-surface checks use allclose.
"""

import os
import subprocess
from conftest import RUN_TIMEOUT
import tempfile

import numpy as np
import pytest

from conftest import THREAD_SWEEP, THREAD_SWEEP_CORE, DTYPES, f32exact, make_vec

RNG = np.random.default_rng(53)
RTOL, ATOL = 2e-2, 2e-3
# The f64 cases draw from their own stream so the float cases keep the exact
# operands they had before the precision sweep was added.
_RNG = {"f32": RNG, "f64": np.random.default_rng(1053)}
# f64: short sums of products, so the double result sits at machine precision of
# the float64 oracle built from the float32-exact operands; a path that narrowed
# to float anywhere (1e-7 relative) cannot pass.
_TOL = {"f32": dict(rtol=RTOL, atol=ATOL), "f64": dict(rtol=1e-11, atol=1e-12)}
_DT = {"f32": np.float32, "f64": np.float64}


def _wide(dtype, *arrs):
    """Oracle operands: unchanged for f32; for f64 the float64 arrays holding
    exactly the float32 values the driver reads."""
    if dtype == "f32":
        return arrs
    return tuple(f32exact(a) for a in arrs)
# symmetry of the mirrored output
_SYM_TOL = {"f32": dict(rtol=1e-4, atol=1e-5), "f64": dict(rtol=1e-12, atol=1e-13)}
_SW = {"f32": [], "f64": ["--f64"]}

GEMV = [(14, 14), (7, 21), (8, 3), (33, 5), (5, 33), (64, 3), (3, 7)]
SYRK = [(14, 7), (8, 8), (5, 3), (33, 4), (7, 14), (64, 2)]
AL, BE = 1.5, 0.3


def _w(a):
    f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    a.astype(np.float32).ravel(order="F").tofile(f)
    f.close()
    return f.name


def _gemv(binary, s, th, M, N, tr, A, x, y, dtype="f32"):
    t = [_w(A), _w(x), _w(y)]
    try:
        r = subprocess.run([str(binary)] + _SW[dtype] + ["gemv", s, str(th), str(M), str(N), str(int(tr)),
                            str(AL), str(BE)] + t, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        return np.fromstring(r.stdout.strip(), sep=" ").astype(_DT[dtype])
    finally:
        for f in t:
            os.unlink(f)


def _syrk(binary, s, th, R, C, tr, A, Cm, dtype="f32"):
    t = [_w(A), _w(Cm)]
    try:
        r = subprocess.run([str(binary)] + _SW[dtype] + ["syrk", s, str(th), str(R), str(C), str(int(tr)),
                            str(AL), str(BE)] + t, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        OUT = C if tr else R
        return np.fromstring(r.stdout.strip(), sep=" ").astype(_DT[dtype]).reshape(OUT, OUT, order="F")
    finally:
        for f in t:
            os.unlink(f)


# ─── gemv_reduced ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M,N", GEMV)
@pytest.mark.parametrize("tr", [False, True])
def test_gemv_reduced(bins, M, N, tr, dtype):
    A = _RNG[dtype].random((M, N)).astype(np.float32)
    xl, yl = (M if tr else N), (N if tr else M)
    x = _RNG[dtype].random(xl).astype(np.float32)
    y0 = _RNG[dtype].random(yl).astype(np.float32)
    Ao, xo, yo = _wide(dtype, A, x, y0)
    expected = (AL * ((Ao.T @ xo) if tr else (Ao @ xo)) + BE * yo).astype(_DT[dtype])
    outs = [_gemv(bins["reduced_blas"], "block", t, M, N, tr, A, x, y0.copy(), dtype)
            for t in THREAD_SWEEP_CORE]
    assert np.allclose(outs[0], expected, **_TOL[dtype])
    for t, r in zip(THREAD_SWEEP_CORE[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"
    for s, th in [("cgrps", 128), ("warp", 32)]:
        r = _gemv(bins["reduced_blas"], s, th, M, N, tr, A, x, y0.copy(), dtype)
        assert np.allclose(r, outs[0], **_TOL[dtype]), f"{s} disagrees with block"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M,N", [(14, 14), (33, 5), (64, 3)])
@pytest.mark.parametrize("kind", ["normal", "mixed"])
def test_gemv_thread_invariance(bins, M, N, kind, dtype):
    A = _RNG[dtype].random((M, N)).astype(np.float32)
    x = make_vec(N, seed=M + N, kind=kind)
    y0 = _RNG[dtype].random(M).astype(np.float32)
    outs = [_gemv(bins["reduced_blas"], "block", t, M, N, False, A, x, y0.copy(), dtype)
            for t in THREAD_SWEEP]
    for t, r in zip(THREAD_SWEEP[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"


# ─── syrk_reduced ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("R,C", SYRK)
@pytest.mark.parametrize("tr", [False, True])
def test_syrk_reduced(bins, R, C, tr, dtype):
    A = _RNG[dtype].random((R, C)).astype(np.float32)
    OUT = C if tr else R
    C0 = _RNG[dtype].random((OUT, OUT)).astype(np.float32)
    C0 = (C0 + C0.T).astype(np.float32)
    Ao, Co = _wide(dtype, A, C0)
    expected = (AL * ((Ao.T @ Ao) if tr else (Ao @ Ao.T)) + BE * Co).astype(_DT[dtype])
    outs = [_syrk(bins["reduced_blas"], "block", t, R, C, tr, A, C0.copy(), dtype)
            for t in THREAD_SWEEP_CORE]
    assert np.allclose(outs[0], expected, **_TOL[dtype])
    assert np.allclose(outs[0], outs[0].T, **_SYM_TOL[dtype]), "C not symmetric"
    for t, r in zip(THREAD_SWEEP_CORE[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"
    for s, th in [("cgrps", 96), ("warp", 32)]:
        r = _syrk(bins["reduced_blas"], s, th, R, C, tr, A, C0.copy(), dtype)
        assert np.allclose(r, outs[0], **_TOL[dtype]), f"{s} disagrees with block"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("R,C", [(14, 7), (33, 4), (8, 8)])
@pytest.mark.parametrize("kind", ["normal", "scaled"])
def test_syrk_thread_invariance(bins, R, C, kind, dtype):
    A = _RNG[dtype].random((R, C)).astype(np.float32)
    if kind == "scaled":   # alternating huge/tiny columns stress the lane partials
        A[:, 0::2] *= 1e3
        A[:, 1::2] *= 1e-3
    C0 = _RNG[dtype].random((R, R)).astype(np.float32)
    C0 = (C0 + C0.T).astype(np.float32)
    outs = [_syrk(bins["reduced_blas"], "block", t, R, C, False, A, C0.copy(), dtype)
            for t in THREAD_SWEEP]
    for t, r in zip(THREAD_SWEEP[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"
