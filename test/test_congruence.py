"""Congruence / bilinear forms (glass::congruence_sym / glass::bilinear).

Validates the fused two-step products against NumPy. Within a surface the result
is thread-count invariant (bit-identical across block sizes); across surfaces it
agrees to floating-point tolerance (step 1's gemm may fuse FMA differently per
instantiation — see the header note), so cross-surface checks use allclose.
"""

import os
import subprocess
from conftest import RUN_TIMEOUT
import tempfile

import numpy as np
import pytest

from conftest import DTYPES, f32exact

RNG = np.random.default_rng(37)
RTOL, ATOL = 2e-2, 2e-3
# The f64 cases draw from their own stream so the float cases keep the exact
# operands they had before the precision sweep was added.
_RNG = {"f32": RNG, "f64": np.random.default_rng(1037)}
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

CONG = [(14, 21), (8, 8), (5, 3), (7, 14), (33, 5), (64, 3), (14, 14), (3, 4)]
BIL = [(14, 7, 21), (8, 5, 3), (5, 5, 5), (33, 4, 6), (7, 14, 7)]
THREADS_SWEEP = (1, 7, 31, 32, 33, 57, 64, 96, 128, 256)
ALPHA, BETA = 1.5, 0.3


def _w(a):
    f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    a.astype(np.float32).ravel(order="F").tofile(f)
    f.close()
    return f.name


def _run(binary, args, files, rows, cols, dtype="f32"):
    tmp = [_w(a) for a in files]
    try:
        r = subprocess.run([str(binary)] + (["--f64"] if dtype == "f64" else []) + args + tmp, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        return np.fromstring(r.stdout.strip(), sep=" ").astype(_DT[dtype]).reshape(rows, cols, order="F")
    finally:
        for f in tmp:
            os.unlink(f)


def _cong(binary, surf, th, N, K, acc, X, M, Q, dtype="f32"):
    return _run(binary, ["cong", surf, str(th), str(N), str(K), str(int(acc)), str(ALPHA), str(BETA)],
                [X, M, Q], K, K, dtype)


def _bil(binary, surf, th, N, P, Qd, acc, X, M, Y, R, dtype="f32"):
    return _run(binary, ["bil", surf, str(th), str(N), str(P), str(Qd), str(int(acc)), str(ALPHA), str(BETA)],
                [X, M, Y, R], P, Qd, dtype)


def _sym(n, rng=RNG):
    A = rng.random((n, n)).astype(np.float32)
    return (A + A.T).astype(np.float32)


# ─── congruence_sym: Q = alpha X^T M X + beta Q (symmetric) ───────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N,K", CONG)
@pytest.mark.parametrize("acc", [False, True])
def test_congruence_sym(bins, N, K, acc, dtype):
    X = _RNG[dtype].random((N, K)).astype(np.float32)
    M = _sym(N, _RNG[dtype])
    Q0 = _sym(K, _RNG[dtype])
    Xo, Mo, Qo = _wide(dtype, X, M, Q0)
    expected = (ALPHA * (Xo.T @ Mo @ Xo) + (BETA * Qo if acc else 0)).astype(_DT[dtype])
    block = _cong(bins["congruence"], "block", 128, N, K, acc, X, M, Q0.copy(), dtype)
    assert np.allclose(block, expected, **_TOL[dtype]), f"\n{block}\nvs\n{expected}"
    assert np.allclose(block, block.T, **_SYM_TOL[dtype]), "Q not symmetric"
    for surf, th in [("cgrps", 96), ("warp", 32)]:
        r = _cong(bins["congruence"], surf, th, N, K, acc, X, M, Q0.copy(), dtype)
        assert np.allclose(r, block, **_TOL[dtype]), f"{surf} disagrees with block"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N,K", [(14, 21), (33, 5), (64, 3), (8, 8)])
def test_congruence_thread_invariance(bins, N, K, dtype):
    X = _RNG[dtype].random((N, K)).astype(np.float32)
    M = _sym(N, _RNG[dtype])
    Q0 = _sym(K, _RNG[dtype])
    outs = [_cong(bins["congruence"], "block", t, N, K, True, X, M, Q0.copy(), dtype) for t in THREADS_SWEEP]
    for t, r in zip(THREADS_SWEEP[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"


# ─── bilinear: R = alpha X^T M Y + beta R (general) ──────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N,P,Qd", BIL)
@pytest.mark.parametrize("acc", [False, True])
def test_bilinear(bins, N, P, Qd, acc, dtype):
    X = _RNG[dtype].random((N, P)).astype(np.float32)
    M = _RNG[dtype].random((N, N)).astype(np.float32)
    Y = _RNG[dtype].random((N, Qd)).astype(np.float32)
    R0 = _RNG[dtype].random((P, Qd)).astype(np.float32)
    Xo, Mo, Yo, Ro = _wide(dtype, X, M, Y, R0)
    expected = (ALPHA * (Xo.T @ Mo @ Yo) + (BETA * Ro if acc else 0)).astype(_DT[dtype])
    block = _bil(bins["congruence"], "block", 128, N, P, Qd, acc, X, M, Y, R0.copy(), dtype)
    assert np.allclose(block, expected, **_TOL[dtype])
    for surf, th in [("cgrps", 128), ("warp", 32)]:
        r = _bil(bins["congruence"], surf, th, N, P, Qd, acc, X, M, Y, R0.copy(), dtype)
        assert np.allclose(r, block, **_TOL[dtype]), f"{surf} disagrees with block"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N,P,Qd", [(14, 7, 21), (33, 4, 6)])
def test_bilinear_thread_invariance(bins, N, P, Qd, dtype):
    X = _RNG[dtype].random((N, P)).astype(np.float32)
    M = _RNG[dtype].random((N, N)).astype(np.float32)
    Y = _RNG[dtype].random((N, Qd)).astype(np.float32)
    R0 = _RNG[dtype].random((P, Qd)).astype(np.float32)
    outs = [_bil(bins["congruence"], "block", t, N, P, Qd, True, X, M, Y, R0.copy(), dtype) for t in THREADS_SWEEP]
    for t, r in zip(THREADS_SWEEP[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"


# ─── congruence_accum: C = alpha G M Gᵀ + beta C  (G is P×Q; GATO B·R⁻¹·Bᵀ) ───
CACC = [(5, 3), (14, 7), (7, 7), (8, 4), (6, 5), (3, 3)]


def _cacc(binary, surf, th, P, Q, acc, G, M, C, dtype="f32"):
    return _run(binary, ["cacc", surf, str(th), str(P), str(Q), str(int(acc)), str(ALPHA), str(BETA)],
                [G, M, C], P, P, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("P,Q", CACC)
@pytest.mark.parametrize("acc", [False, True])
def test_congruence_accum(bins, P, Q, acc, dtype):
    G = _RNG[dtype].random((P, Q)).astype(np.float32)
    M = _sym(Q, _RNG[dtype])
    C0 = _sym(P, _RNG[dtype])
    Go, Mo, Co = _wide(dtype, G, M, C0)
    expected = (ALPHA * (Go @ Mo @ Go.T) + (BETA * Co if acc else 0)).astype(_DT[dtype])
    block = _cacc(bins["congruence"], "block", 128, P, Q, acc, G, M, C0.copy(), dtype)
    assert np.allclose(block, expected, **_TOL[dtype]), f"\n{block}\nvs\n{expected}"
    assert np.allclose(block, block.T, **_SYM_TOL[dtype]), "C not symmetric"
    r = _cacc(bins["congruence"], "warp", 32, P, Q, acc, G, M, C0.copy(), dtype)
    assert np.allclose(r, block, **_TOL[dtype]), "warp disagrees with block"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("P,Q", [(14, 7), (8, 4), (5, 3)])
def test_congruence_accum_thread_invariance(bins, P, Q, dtype):
    G = _RNG[dtype].random((P, Q)).astype(np.float32)
    M = _sym(Q, _RNG[dtype])
    C0 = _sym(P, _RNG[dtype])
    outs = [_cacc(bins["congruence"], "block", t, P, Q, True, G, M, C0.copy(), dtype) for t in THREADS_SWEEP]
    for t, r in zip(THREADS_SWEEP[1:], outs[1:]):
        assert np.array_equal(outs[0], r), f"thread-count non-invariance at {t}"
