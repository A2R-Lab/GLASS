"""test_pcg.py — glass::pcg::solve (block-wide PCG) vs numpy.linalg.solve.

Builds an SPD block-tridiagonal system in the [L|D|R] banded layout, a block-
Jacobi preconditioner (inverse of each diagonal block), solves it with the
single-block PCG, and checks the solution against the dense numpy solve plus a
residual bound and a warm-start early-out. Padded vector layout matches
glass::banded::bdmv (one state_size pad block on each end).
"""
import numpy as np
import pytest

from conftest import run_op, DTYPES, f32exact


def make_spd_banded(SS, KP, seed):
    """Return (dense S, banded S [L|D|R], banded block-Jacobi Pinv)."""
    rng = np.random.default_rng(seed)
    n = SS * KP
    Sd = np.zeros((n, n))
    for k in range(KP):                                   # SPD, diagonally dominant blocks
        M = rng.standard_normal((SS, SS))
        Sd[k * SS:(k + 1) * SS, k * SS:(k + 1) * SS] = M @ M.T + SS * np.eye(SS)
    for k in range(KP - 1):                               # small symmetric off-diagonals
        R = rng.standard_normal((SS, SS)) * 0.1
        Sd[k * SS:(k + 1) * SS, (k + 1) * SS:(k + 2) * SS] = R
        Sd[(k + 1) * SS:(k + 2) * SS, k * SS:(k + 1) * SS] = R.T
    Sd = 0.5 * (Sd + Sd.T)

    band = np.zeros((KP, SS, 3 * SS))
    pinv = np.zeros((KP, SS, 3 * SS))
    for k in range(KP):
        if k > 0:
            band[k, :, 0:SS] = Sd[k * SS:(k + 1) * SS, (k - 1) * SS:k * SS]        # L
        band[k, :, SS:2 * SS] = Sd[k * SS:(k + 1) * SS, k * SS:(k + 1) * SS]       # D
        if k < KP - 1:
            band[k, :, 2 * SS:3 * SS] = Sd[k * SS:(k + 1) * SS, (k + 1) * SS:(k + 2) * SS]  # R
        pinv[k, :, SS:2 * SS] = np.linalg.inv(Sd[k * SS:(k + 1) * SS, k * SS:(k + 1) * SS])
    return Sd, band, pinv


def dense_from_band(band, SS, KP):
    """Dense float64 matrix holding exactly what the device reads from the
    float32 [L|D|R] strips (the float64 reference for the f64 runs)."""
    band = f32exact(band).reshape(KP, SS, 3 * SS)
    n = SS * KP
    Sd = np.zeros((n, n))
    for k in range(KP):
        if k > 0:
            Sd[k * SS:(k + 1) * SS, (k - 1) * SS:k * SS] = band[k, :, 0:SS]
        Sd[k * SS:(k + 1) * SS, k * SS:(k + 1) * SS] = band[k, :, SS:2 * SS]
        if k < KP - 1:
            Sd[k * SS:(k + 1) * SS, (k + 1) * SS:(k + 2) * SS] = band[k, :, 2 * SS:3 * SS]
    return Sd


def to_padded(v, SS, KP):
    p = np.zeros((KP + 2) * SS)
    p[SS:(KP + 1) * SS] = v
    return p


def from_padded(p, SS, KP):
    return p[SS:(KP + 1) * SS]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("SS,KP", [(2, 3), (6, 4)])
# Any thread count is legal since the bounded-shuffle fold (2026-08-15):
# 7 exercises the sub-warp path (nw=1, k<32), 33 a ragged last warp, the
# multiples of 32 the historical full-warp fast path (bit-identical).
@pytest.mark.parametrize("threads", [7, 32, 33, 64, 128, 256])
def test_pcg_solve(bins, SS, KP, threads, dtype):
    _, band, pinv = make_spd_banded(SS, KP, seed=SS * 10 + KP)
    n = SS * KP
    Sd = dense_from_band(band, SS, KP)
    bvec = f32exact(np.random.default_rng(SS + KP).standard_normal(n))
    xref = np.linalg.solve(Sd, bvec)
    # The stop rule bounds rho = r.z, a squared residual, so 1e-24 asks for a
    # ~1e-12 residual: no float solve reaches it, and a path that narrowed to
    # float anywhere in the iteration cannot satisfy the bounds below.
    rel, abs_ = (1e-6, 1e-12) if dtype == "f32" else (1e-24, 1e-30)

    out = run_op(bins["pcg"], "solve", "simple",
                 [SS, KP, threads, 100, rel, abs_],
                 [band.ravel().astype(np.float32),
                  pinv.ravel().astype(np.float32),
                  to_padded(bvec, SS, KP).astype(np.float32)], dtype=dtype)
    assert isinstance(out, list) and len(out) == 2
    xgot = from_padded(out[0], SS, KP)
    iters = int(round(out[1][0]))

    if dtype == "f32":
        np.testing.assert_allclose(xgot, xref, rtol=1e-2, atol=1e-3)
        res_tol = 1e-2
    else:
        np.testing.assert_allclose(xgot, xref, rtol=1e-9, atol=1e-10)
        res_tol = 1e-10
    res = np.linalg.norm(Sd @ xgot - bvec)
    assert res < res_tol * (np.linalg.norm(bvec) + 1.0)
    assert 0 < iters <= 100


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("SS,KP", [(2, 3), (6, 4)])
def test_pcg_bdsv_shared_layout_contract(bins, SS, KP, dtype):
    """DECLARED OBLIGATION (linsys_layout_compatibility): glass::pcg and
    glass::bdsv consume bit-identical [L|D|R] strips and padded vectors. The
    SAME bytes are fed to both solvers and both must reach the dense oracle
    (and each other) — this contract is what makes a per-solve
    iterative<->direct hybrid a mode flag for consumers (GATO's linsys=auto),
    so it must never drift silently."""
    _, band, pinv = make_spd_banded(SS, KP, seed=SS * 7 + KP)
    Sd = dense_from_band(band, SS, KP)
    bvec = f32exact(np.random.default_rng(41 + SS + KP).standard_normal(SS * KP))
    xref = np.linalg.solve(Sd, bvec)
    band32 = band.ravel().astype(np.float32)
    b_pad = to_padded(bvec, SS, KP).astype(np.float32)
    rel, abs_ = (1e-7, 1e-12) if dtype == "f32" else (1e-24, 1e-30)

    out_pcg = run_op(bins["pcg"], "solve", "simple",
                     [SS, KP, 64, 200, rel, abs_],
                     [band32.copy(), pinv.ravel().astype(np.float32), b_pad.copy()],
                     dtype=dtype)
    x_pcg = from_padded(out_pcg[0], SS, KP)

    out_dir = run_op(bins["bdsv"], "bdsv", "simple", args=[SS, KP, 64],
                     inputs=[band32.copy(), b_pad.copy()], dtype=dtype)
    x_dir = from_padded(out_dir, SS, KP)

    if dtype == "f32":
        pcg_tol, dir_tol = dict(rtol=1e-2, atol=1e-3), dict(rtol=1e-3, atol=1e-3)
    else:
        pcg_tol, dir_tol = dict(rtol=1e-9, atol=1e-10), dict(rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(x_pcg, xref, **pcg_tol)
    np.testing.assert_allclose(x_dir, xref, **dir_tol)
    np.testing.assert_allclose(x_pcg, x_dir, **pcg_tol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pcg_warm_start_early_out(bins, dtype):
    """Seeding the exact solution should converge in 0 iterations."""
    SS, KP = 2, 3
    Sd, band, pinv = make_spd_banded(SS, KP, seed=123)
    # b = 0 with a zero initial guess => preconditioned residual is 0 at entry.
    out = run_op(bins["pcg"], "solve", "simple",
                 [SS, KP, 64, 100, 1e-6, 1e-9],
                 [band.ravel().astype(np.float32),
                  pinv.ravel().astype(np.float32),
                  np.zeros((KP + 2) * SS, dtype=np.float32)], dtype=dtype)
    iters = int(round(out[1][0]))
    assert iters == 0
    np.testing.assert_allclose(from_padded(out[0], SS, KP), np.zeros(SS * KP), atol=1e-5)
