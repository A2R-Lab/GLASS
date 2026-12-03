"""test_bdsv.py — glass::bdsv (direct block-tridiagonal SPD solve) vs numpy.

Reuses test_pcg's banded builders: SPD block-tridiagonal system in the [L|D|R]
strip layout + padded vectors. Covers the fused bdsv, factor-once/solve-twice
reuse, the THREAD_SWEEP invariance rule, and the CHECK non-SPD net.
"""
import numpy as np
import pytest

from conftest import run_op, THREAD_SWEEP, DTYPES, f32exact
from test_pcg import make_spd_banded, to_padded, from_padded, dense_from_band

RNG = np.random.default_rng(7)

SHAPES = [(2, 3), (6, 4), (3, 1), (1, 5), (4, 7)]   # (SS, KP); KP=1 and SS=1 edges


# The f64 bound sits several orders below anything a float solve reaches, so a
# double instantiation that narrows to float anywhere cannot pass.
_TOL = {"f32": dict(rtol=1e-3, atol=1e-3), "f64": dict(rtol=1e-11, atol=1e-12)}


def _run(bins, op, SS, KP, threads, band, vecs, dtype="f32"):
    inputs = [band.ravel().astype(np.float32)] + [v.astype(np.float32) for v in vecs]
    return run_op(bins["bdsv"], op, "simple", args=[SS, KP, threads], inputs=inputs,
                  dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("SS,KP", SHAPES)
def test_bdsv_vs_dense(bins, SS, KP, dtype):
    _, band, _ = make_spd_banded(SS, KP, seed=SS * 13 + KP)
    Sd = dense_from_band(band, SS, KP)
    b = f32exact(RNG.standard_normal(SS * KP))
    xref = np.linalg.solve(Sd, b)
    out = _run(bins, "bdsv", SS, KP, 128, band, [to_padded(b, SS, KP)], dtype)
    x = from_padded(out, SS, KP)
    assert np.allclose(x, xref, **_TOL[dtype]), f"SS={SS} KP={KP} {dtype}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("SS,KP", [(2, 3), (6, 4)])
def test_bdsv_thread_invariance(bins, SS, KP, dtype):
    _, band, _ = make_spd_banded(SS, KP, seed=99)
    b = np.random.default_rng(100).standard_normal(SS * KP)
    ref = None
    for th in THREAD_SWEEP:
        out = _run(bins, "bdsv", SS, KP, th, band, [to_padded(b, SS, KP)], dtype)
        if ref is None:
            ref = out
        else:
            assert np.array_equal(out, ref), f"non-invariant at threads={th}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("SS,KP", [(2, 3), (4, 7)])
def test_bdsv_factor_reuse_two_rhs(bins, SS, KP, dtype):
    _, band, _ = make_spd_banded(SS, KP, seed=SS + 31 * KP)
    Sd = dense_from_band(band, SS, KP)
    rng = np.random.default_rng(5)
    b1, b2 = f32exact(rng.standard_normal(SS * KP)), f32exact(rng.standard_normal(SS * KP))
    out = _run(bins, "two_rhs", SS, KP, 64, band,
               [to_padded(b1, SS, KP), to_padded(b2, SS, KP)], dtype)
    x1, x2 = from_padded(out[0], SS, KP), from_padded(out[1], SS, KP)
    assert np.allclose(x1, np.linalg.solve(Sd, b1), **_TOL[dtype])
    assert np.allclose(x2, np.linalg.solve(Sd, b2), **_TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
def test_bdsv_check_non_spd(bins, dtype):
    SS, KP = 6, 4
    _, band, _ = make_spd_banded(SS, KP, seed=17)
    band[2, :, SS:2 * SS] = -np.eye(SS)          # knot 2 diagonal block ← -I (non-SPD)
    b = np.zeros(SS * KP)
    out = _run(bins, "check", SS, KP, 64, band, [to_padded(b, SS, KP)], dtype)
    fail = int(out[0][0])
    assert fail == 1, "CHECK failed to flag a non-SPD knot"


@pytest.mark.parametrize("dtype", DTYPES)
def test_bdsv_check_good_spd(bins, dtype):
    SS, KP = 2, 3
    _, band, _ = make_spd_banded(SS, KP, seed=23)
    Sd = dense_from_band(band, SS, KP)
    b = f32exact(RNG.standard_normal(SS * KP))
    out = _run(bins, "check", SS, KP, 64, band, [to_padded(b, SS, KP)], dtype)
    fail, x = int(out[0][0]), from_padded(out[1], SS, KP)
    assert fail == 0
    assert np.allclose(x, np.linalg.solve(Sd, b), **_TOL[dtype])
