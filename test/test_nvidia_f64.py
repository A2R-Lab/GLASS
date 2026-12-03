"""Double-precision validation of the glass::nvidia cuSOLVERDx/cuBLASDx wrappers.

Exercises the fp64 path added to the nvidia macros (posv = chol+trsm, gemm, gemv).
The CUDA runner (test_nvidia_f64.cu) builds a DETERMINISTIC problem; we rebuild the
identical problem here in float64 numpy and compare. Tolerances are tight (double).

Skipped unless MATHDX_ROOT + cuSOLVERDx are available (the binary won't compile
otherwise — see the bin_nvidia_f64 fixture in conftest.py).
"""
import subprocess
from conftest import RUN_TIMEOUT
import numpy as np
import pytest


def _problem(N):
    """Mirror test_nvidia_f64.cu's build() exactly (column-major logical matrices)."""
    i = np.arange(N).reshape(-1, 1)
    j = np.arange(N).reshape(1, -1)
    M = ((i + 2 * j) % 5) * 0.1                      # M[i,j]
    A = M @ M.T + N * np.eye(N)                      # SPD
    B = ((i + 3 * j) % 4) * 0.1                      # gemm RHS
    b = 1.0 + 0.1 * np.arange(N)                     # posv/gemv RHS
    return A, B, b


def _run(binary, op, N):
    out = subprocess.run([str(binary), op, str(N)], capture_output=True, text=True, timeout=RUN_TIMEOUT)
    if out.returncode != 0:
        raise RuntimeError(f"runner failed ({op} N={N}):\n{out.stderr}")
    return np.array([float(x) for x in out.stdout.split()], dtype=np.float64)


@pytest.mark.parametrize("N", [8, 16, 32])
def test_posv_f64(bin_nvidia_f64, N):
    A, _, b = _problem(N)
    x = _run(bin_nvidia_f64, "posv", N)
    assert x.shape == (N,)
    ref = np.linalg.solve(A, b)
    # SPD, well-conditioned (diag-dominant) → expect near machine precision.
    assert np.allclose(x, ref, rtol=1e-10, atol=1e-10), f"max err {np.max(np.abs(x-ref)):.2e}"
    # residual is the strongest end-to-end check (chol + 2 trsv in double)
    assert np.max(np.abs(A @ x - b)) < 1e-10


@pytest.mark.parametrize("N", [8, 16, 32])
def test_gemm_f64(bin_nvidia_f64, N):
    A, B, _ = _problem(N)
    C = _run(bin_nvidia_f64, "gemm", N)
    assert C.shape == (N * N,)
    ref = (A @ B).flatten("F")                       # runner prints column-major storage
    assert np.allclose(C, ref, rtol=1e-11, atol=1e-11), f"max err {np.max(np.abs(C-ref)):.2e}"


@pytest.mark.parametrize("N", [8, 16, 32])
def test_gemv_f64(bin_nvidia_f64, N):
    A, _, b = _problem(N)
    y = _run(bin_nvidia_f64, "gemv", N)
    assert y.shape == (N,)
    ref = A @ b
    assert np.allclose(y, ref, rtol=1e-11, atol=1e-11), f"max err {np.max(np.abs(y-ref)):.2e}"


# ─── float LAPACK tail (getrf/getrs/gesv no-pivot, geqrf, gels) ──────────────

def _lapack_A():
    A = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            A[i, j] = ((i + 3*j) % 5)*0.1 + (8.0 if i == j else 0.0)
    return A


def _lapack_b():
    return np.array([1.0 + 0.1*i for i in range(8)])


def _run_tail(nvidia_bin, op):
    out = subprocess.run([str(nvidia_bin), op, "8"], capture_output=True, text=True, timeout=RUN_TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert "LAUNCH_FAIL" not in out.stdout, f"{op}: launch failed"
    return np.array([float(t) for t in out.stdout.split()])


def test_gesv_no_pivot(bin_nvidia_f64):
    x = _run_tail(bin_nvidia_f64, "gesv")
    want = np.linalg.solve(_lapack_A(), _lapack_b())
    np.testing.assert_allclose(x, want, rtol=1e-4, atol=1e-5)


def test_getrf_getrs_no_pivot(bin_nvidia_f64):
    x = _run_tail(bin_nvidia_f64, "lu_solve")
    want = np.linalg.solve(_lapack_A(), _lapack_b())
    np.testing.assert_allclose(x, want, rtol=1e-4, atol=1e-5)


def test_geqrf(bin_nvidia_f64):
    out = _run_tail(bin_nvidia_f64, "geqrf").reshape(8, 4, order="F")
    R = np.triu(out[:4, :4])
    _, Rref = np.linalg.qr(_lapack_A()[:, :4])
    np.testing.assert_allclose(np.abs(R), np.abs(Rref), rtol=1e-4, atol=1e-4)


def test_gels(bin_nvidia_f64):
    x = _run_tail(bin_nvidia_f64, "gels")
    want, *_ = np.linalg.lstsq(_lapack_A()[:, :4], _lapack_b(), rcond=None)
    np.testing.assert_allclose(x, want, rtol=1e-4, atol=1e-4)


# ─── Cholesky family (potrf / trsm in both precisions, potrs float only) ──────
# Same SPD problem as test_posv_f64. The driver pins one DEFINEd shape per
# precision: float N=8, double N=16. trsm solves L X = alpha b with alpha = 2.
# The LAPACK tail below (gesv/getrf/getrs no-pivot, geqrf, gels) and potrs are
# float only: the library has no double specialization for them.

CHOL_N = {"f32": 8, "f64": 16}
CHOL_TRSM_ALPHA = 2.0


def _run_chol(nvidia_bin, op, dtype):
    out = subprocess.run([str(nvidia_bin), f"{op}_{dtype}", str(CHOL_N[dtype])],
                         capture_output=True, text=True, timeout=RUN_TIMEOUT)
    assert out.returncode == 0, f"{op}_{dtype} rc={out.returncode}: {out.stderr}"
    assert "LAUNCH_FAIL" not in out.stdout, f"{op}_{dtype}: launch failed"
    return np.array([float(t) for t in out.stdout.split()], dtype=np.float64)


def _chol_tol(dtype):
    # double: near machine precision (well-conditioned, diag-dominant SPD);
    # a factor or solve that narrowed to float anywhere would miss by ~1e-7.
    return dict(rtol=1e-11, atol=1e-11) if dtype == "f64" else dict(rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_potrf(bin_nvidia_f64, dtype):
    N = CHOL_N[dtype]
    A, _, _ = _problem(N)
    L = np.tril(_run_chol(bin_nvidia_f64, "potrf", dtype).reshape(N, N, order="F"))
    np.testing.assert_allclose(L, np.linalg.cholesky(A), **_chol_tol(dtype))


@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_trsm(bin_nvidia_f64, dtype):
    N = CHOL_N[dtype]
    A, _, b = _problem(N)
    x = _run_chol(bin_nvidia_f64, "trsm", dtype)
    assert x.shape == (N,)
    want = np.linalg.solve(np.linalg.cholesky(A), CHOL_TRSM_ALPHA * b)
    np.testing.assert_allclose(x, want, **_chol_tol(dtype))


@pytest.mark.parametrize("dtype", ["f32"])
def test_potrs(bin_nvidia_f64, dtype):
    """Float only: the library has no double specialization of
    glass::nvidia::block::potrs (float by design)."""
    N = CHOL_N[dtype]
    A, _, b = _problem(N)
    x = _run_chol(bin_nvidia_f64, "potrs", dtype)
    assert x.shape == (N,)
    np.testing.assert_allclose(x, np.linalg.solve(A, b), **_chol_tol(dtype))
