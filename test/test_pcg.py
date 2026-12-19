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


def _checked_pair(bins, dtype, threads, cap, rel, abs_tol, S, P, b, x):
    """Launch a second identity system with b=e₀ beside the system under test."""
    eye = np.zeros((3, 2, 6))
    eye[:, :, 2:4] = np.eye(2)
    unit = np.zeros(10)
    unit[2] = 1
    inputs = [np.stack([a, neighbor]) for a, neighbor in
              [(S, eye), (P, eye), (b, unit), (x, np.zeros(10))]]
    out, report = run_op(bins["pcg"], "checked", "simple",
                         [2, 3, threads, cap, rel, abs_tol], inputs,
                         dtype=dtype, operands=dtype)
    result, neighbor = report.reshape(2, 2)
    np.testing.assert_array_equal(neighbor, [0, 1] if cap else [1, 0])
    np.testing.assert_array_equal(out[10:], unit if cap else np.zeros(10))
    return out[:10], result


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", [7, 33, 128])
@pytest.mark.parametrize("case", [
    "cancel", "negative", "zero_curvature", "negative_curvature", "nan_input",
    "inf_preconditioner", "alpha_overflow", "iterate_overflow", "rho_underflow",
    "late_breakdown", "zero_rhs",
    "exact_warm", "final_success", "initial_cap", "one_step_cap",
])
def test_checked_pcg_exit(bins, dtype, threads, case):
    # Status codes: converged, max_iters, nonpositive_preconditioner,
    # nonpositive_curvature, nonfinite. Check both count and returned iterate.
    S = np.zeros((3, 2, 6))
    S[:, :, 2:4] = np.eye(2)
    P = S.copy()
    x = np.zeros(10)
    b = x.copy()
    b[2:4] = 1
    want = x.copy()
    cap, abs_tol = 1, 0
    if case in ("cancel", "negative"):
        P[0, 1, 3] = -1 if case == "cancel" else -2
        abs_tol = 0.01
        expected = [2, 0]
        if case == "cancel":
            # Negative control: same bytes and tolerance on the original API.
            old_x, old_count = run_op(bins["pcg"], "solve", "simple",
                                      [2, 3, threads, cap, 0, abs_tol],
                                      [S, P, b], dtype=dtype)
            np.testing.assert_array_equal(old_count, [0])
            assert np.linalg.norm(b - old_x) == pytest.approx(np.sqrt(2))
    elif case in ("zero_curvature", "negative_curvature"):
        S[0, 1, 3] = -1 if case == "zero_curvature" else -2
        expected = [3, 0]
    elif case == "rho_underflow":
        b[2:4] = np.finfo(np.float32 if dtype == "f32" else np.float64).tiny
        abs_tol = 0.01
        expected = [2, 0]
    elif case in ("nan_input", "inf_preconditioner", "alpha_overflow", "iterate_overflow"):
        finfo = np.finfo(np.float32 if dtype == "f32" else np.float64)
        if case == "nan_input":
            b[2] = np.nan
        elif case == "inf_preconditioner":
            P[0, 1, 3] = np.inf
        elif case == "alpha_overflow":
            S[0, :, 2:4] *= finfo.tiny/8
        else:
            # Finite curvature and alpha; the candidate solution alone overflows.
            S[0, 0, 2] = finfo.tiny
            x[2] = want[2] = 0.75 * float(finfo.max)
            b[2:4] = [5, 0]
        expected = [4, 0]
    elif case == "late_breakdown":
        S[0, 1, 3], P[0, 1, 3] = 2, -0.25
        want[2:4] = [2/3, -1/6]
        expected = [2, 1]
    elif case in ("zero_rhs", "exact_warm"):
        if case == "zero_rhs":
            b[:] = 0
        x[:] = want[:] = b
        expected = [0, 0]
    elif case == "final_success":
        want[:] = b
        expected = [0, 1]
    elif case == "initial_cap":
        cap = 0
        expected = [1, 0]
    else:
        S[0, 1, 3] = 2
        want[2:4] = 2/3
        expected = [1, 1]
    got, result = _checked_pair(bins, dtype, threads, cap, 0, abs_tol, S, P, b, x)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_allclose(got, want, atol=0, rtol=1e-6 if dtype == "f32" else 1e-14)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", [7, 33, 128])
def test_checked_pcg_matches_healthy_legacy(bins, dtype, threads):
    _, S, P = make_spd_banded(2, 3, seed=23)
    S, P = f32exact(S), f32exact(P)
    b = to_padded(f32exact(np.arange(6) - 1.5), 2, 3)
    rel, abs_tol = (1e-6, 1e-12) if dtype == "f32" else (1e-24, 1e-30)
    old, iters = run_op(bins["pcg"], "solve", "simple",
                        [2, 3, threads, 100, rel, abs_tol], [S, P, b], dtype=dtype)
    got, result = _checked_pair(bins, dtype, threads, 100, rel, abs_tol,
                                S, P, b, np.zeros(10))
    np.testing.assert_array_equal(result, [0, iters[0]])
    np.testing.assert_array_equal(got, old)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("threads", [7, 33, 128])
def test_checked_pcg_pad_sentinels(bins, dtype, exact, threads):
    # Absent edge blocks are zero. Nonzero finite padding is storage, not
    # part of the active equations, the solution update or the zero test.
    S = np.zeros((3, 2, 6))
    P = S.copy()
    P[:, :, 2:4] = np.eye(2)
    for k in range(3):
        S[k, :, 2:4] = (k + 1) * np.eye(2)
    x = np.array([7., -8, 0, 0, 0, 0, 0, 0, 9, -10])
    b = np.array([2., 3, 1, 1, 2, 2, 3, 3, 4, 5])
    if exact:
        x[2:-2] = 1
    rel, abs_tol = 1e-12, 1e-15
    old, iters = run_op(bins["pcg"], "solve", "simple",
                        [2, 3, threads, 20, rel, abs_tol], [S, P, b, x], dtype=dtype)
    got, result = _checked_pair(bins, dtype, threads, 20, rel, abs_tol, S, P, b, x)
    assert iters[0] == (0 if exact else 3)
    np.testing.assert_array_equal(result, [0, iters[0]])
    np.testing.assert_array_equal(got, old)
    np.testing.assert_array_equal(got[[0, 1, -2, -1]], x[[0, 1, -2, -1]])
