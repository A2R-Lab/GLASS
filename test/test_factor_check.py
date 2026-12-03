"""CHECK flag on glass::potrf (block/warp/cgrps) and glass::ldlt.

The off-path (CHECK=false) byte-identity is covered by the existing test_l3
(chol) / test_ldlt suites still passing — this file exercises the new reporting:
a PD matrix factors with fail=0 and the correct L; a non-PD matrix sets fail=1;
ldlt reports the inertia (pivot-sign counts, == eigenvalue signs by Sylvester)
and flags a zero-pivot breakdown.
"""

import os
import subprocess
from conftest import RUN_TIMEOUT
import tempfile

import numpy as np
import pytest

from conftest import DTYPES, f32exact
from test_ldlt import _split_LD, _split_LD_bk, _perm_from_piv

RNG = np.random.default_rng(31)
RTOL, ATOL = 1e-2, 1e-3
# The f64 bound sits far below what a float factorization reaches, so a double
# instantiation that narrows to float anywhere cannot pass.
_TOL = {"f32": dict(rtol=RTOL, atol=ATOL), "f64": dict(rtol=1e-11, atol=1e-11)}


def _sw(dtype):
    return ["--f64"] if dtype == "f64" else []

CHOL_N = [1, 3, 4, 5, 7, 8, 14]
LDLT_N = [3, 4, 5, 7, 8]


def _w(a):
    f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    a.astype(np.float32).ravel(order="F").tofile(f)
    f.close()
    return f.name


def _cholchk(binary, surf, th, n, A, dtype="f32"):
    f = _w(A)
    try:
        r = subprocess.run([str(binary)] + _sw(dtype) + ["cholchk", surf, str(th), str(n), f],
                           capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        lines = r.stdout.strip().split("\n")
        return int(lines[0]), np.fromstring(lines[1], sep=" ").reshape(n, n, order="F")
    finally:
        os.unlink(f)


def _ldltchk(binary, th, n, A, pivot=0, dtype="f32"):
    f = _w(A)
    try:
        r = subprocess.run([str(binary)] + _sw(dtype) + ["ldltchk", str(th), str(n), f, str(pivot)],
                           capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        lines = r.stdout.strip().split("\n")
        sc = [int(x) for x in lines[0].split()]
        LD = np.fromstring(lines[1], sep=" ").reshape(n, n, order="F")
        if pivot:
            return sc, (LD, np.array([int(x) for x in lines[2].split()]))
        return sc, LD
    finally:
        os.unlink(f)


def _recon_ok(LD, S, dtype, piv=None):
    """The CHECK instantiation must still produce a correct factor: L D Lᵀ ==
    A (non-pivoted) or == P A Pᵀ (Bunch-Kaufman), against the float32-rounded
    operand the device read."""
    n = S.shape[0]
    S = f32exact(S)
    if piv is None:
        L, D = _split_LD(LD.ravel(order="F"), n)
        D = np.diag(D)
    else:
        L, D = _split_LD_bk(LD.ravel(order="F"), n, piv)
        perm = _perm_from_piv(piv)
        S = S[np.ix_(perm, perm)]
    return np.allclose(L @ D @ L.T, S, **_TOL[dtype])


def _spd(n):
    M = RNG.random((n, n)).astype(np.float32)
    return (M @ M.T + n * np.eye(n)).astype(np.float32)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", CHOL_N)
@pytest.mark.parametrize("surf,th", [("block", 128), ("block", 33), ("block", 7), ("cgrps", 96), ("warp", 32)])
def test_chol_check_pd(bins, n, surf, th, dtype):
    P = _spd(n)
    fail, L = _cholchk(bins["factor_check"], surf, th, n, P.copy(), dtype)
    assert fail == 0, "PD matrix should not flag"
    Lr = np.tril(L)
    assert np.allclose(Lr @ Lr.T, f32exact(P), **_TOL[dtype]), "L L^T != A"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", CHOL_N)
@pytest.mark.parametrize("surf,th", [("block", 128), ("block", 33), ("block", 7), ("cgrps", 96), ("warp", 32)])
def test_chol_check_non_pd(bins, n, surf, th, dtype):
    ND = (-_spd(n)).astype(np.float32)      # negative-definite => first pivot <= 0
    fail, _ = _cholchk(bins["factor_check"], surf, th, n, ND.copy(), dtype)
    assert fail == 1, "non-PD matrix must set fail=1"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", LDLT_N)
def test_ldlt_check_inertia(bins, n, dtype):
    M = RNG.random((n, n)).astype(np.float64)
    S = M + M.T + np.diag(RNG.choice([-2.0, 2.0], size=n)) * n   # indefinite, nonsingular
    sc, out = _ldltchk(bins["factor_check"], 128, n, S.astype(np.float32).copy(), dtype=dtype)
    fail, npos, nneg, nzero = sc
    ev = np.linalg.eigvalsh(S)
    epos, eneg = int((ev > 1e-6).sum()), int((ev < -1e-6).sum())
    assert fail == 0 and nzero == 0, f"nonsingular should not flag: {sc}"
    assert (npos, nneg) == (epos, eneg), f"inertia {npos,nneg} != eig signs {epos,eneg}"
    assert _recon_ok(out, S, dtype), "L D L^T != A"


@pytest.mark.parametrize("dtype", DTYPES)
def test_ldlt_check_zero_pivot(bins, dtype):
    # leading zero diagonal => non-pivoted recurrence hits a zero pivot at step 0.
    Z = np.array([[0, 1, 0], [1, 2, 0], [0, 0, 3]], dtype=np.float32)
    sc, _ = _ldltchk(bins["factor_check"], 64, 3, Z.copy(), dtype=dtype)
    assert sc[0] == 1, "zero pivot must set fail=1"


# ─── pivoted (Bunch–Kaufman) CHECK reporting ──────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", LDLT_N)
@pytest.mark.parametrize("th", [1, 64, 128])
def test_ldlt_check_inertia_pivoted(bins, n, th, dtype):
    """Pivoted inertia == eigenvalue signs (a 2×2 block counts one +, one −)."""
    M = RNG.random((n, n)).astype(np.float64)
    S = M + M.T + np.diag(RNG.choice([-2.0, 2.0], size=n)) * n
    sc, out = _ldltchk(bins["factor_check"], th, n, S.astype(np.float32).copy(), pivot=1, dtype=dtype)
    fail, npos, nneg, nzero = sc
    ev = np.linalg.eigvalsh(S)
    epos, eneg = int((ev > 1e-6).sum()), int((ev < -1e-6).sum())
    assert fail == 0 and nzero == 0, f"nonsingular should not flag: {sc}"
    assert (npos, nneg) == (epos, eneg), f"inertia {npos,nneg} != eig signs {epos,eneg}"
    assert _recon_ok(out[0], S, dtype, piv=out[1]), "L D L^T != P A P^T"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [2, 4, 6])
def test_ldlt_check_inertia_pivoted_2x2(bins, n, dtype):
    """All-zero-diagonal (2×2 pivots mandatory): inertia still == eig signs."""
    while True:
        B = RNG.standard_normal((n, n))
        S = np.triu(B, 1) + np.triu(B, 1).T
        if np.linalg.svd(S, compute_uv=False)[-1] > 0.1:
            break
    sc, out = _ldltchk(bins["factor_check"], 96, n, S.astype(np.float32).copy(), pivot=1, dtype=dtype)
    fail, npos, nneg, nzero = sc
    ev = np.linalg.eigvalsh(S)
    epos, eneg = int((ev > 1e-6).sum()), int((ev < -1e-6).sum())
    assert fail == 0 and nzero == 0, f"nonsingular should not flag: {sc}"
    assert (npos, nneg) == (epos, eneg), f"inertia {npos,nneg} != eig signs {epos,eneg}"
    assert _recon_ok(out[0], S, dtype, piv=out[1]), "L D L^T != P A P^T"


@pytest.mark.parametrize("dtype", DTYPES)
def test_ldlt_check_pivoted_handles_zero_leading(bins, dtype):
    """The matrix that breaks the NON-pivoted path (zero leading diagonal)
    factors cleanly under Bunch–Kaufman: fail=0, correct inertia."""
    Z = np.array([[0, 1, 0], [1, 2, 0], [0, 0, 3]], dtype=np.float32)
    sc, out = _ldltchk(bins["factor_check"], 64, 3, Z.copy(), pivot=1, dtype=dtype)
    fail, npos, nneg, nzero = sc
    ev = np.linalg.eigvalsh(Z.astype(np.float64))
    assert fail == 0, f"pivoted path should not flag a nonsingular matrix: {sc}"
    assert (npos, nneg, nzero) == (int((ev > 0).sum()), int((ev < 0).sum()), 0)
    assert _recon_ok(out[0], Z, dtype, piv=out[1]), "L D L^T != P A P^T"


@pytest.mark.parametrize("dtype", DTYPES)
def test_ldlt_check_pivoted_singular_flags(bins, dtype):
    """A singular matrix (zero working column) sets fail=1 under the pivoted path."""
    S = np.zeros((3, 3), dtype=np.float32)
    S[0, 0] = 1.0                     # rank-1: steps 1,2 hit all-zero columns
    sc, _ = _ldltchk(bins["factor_check"], 64, 3, S.copy(), pivot=1, dtype=dtype)
    assert sc[0] == 1, f"singular matrix must set fail=1: {sc}"
