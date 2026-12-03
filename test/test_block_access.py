"""store_block / load_block — dense d×d ↔ [L|D|R] strip movers (Phase F).

Replaces GATO's hand-rolled Schur remap loops. The index map (verified against
bdmv.cuh's row-major strip and GATO schur_linsys.cuh):
    strip[y*band_width + slot*d + x] = scale * src[(TRANSPOSE? x*d+y : y*d+x)]
with band_width = 3*d, slots LEFT=0 / MAIN=1 / RIGHT=2.

Each (y,x) is written once (no reduction) → byte-identical across the full thread
sweep. Warp forms validated at one 32-lane warp.
"""

import os
import subprocess
from conftest import RUN_TIMEOUT
import tempfile

import numpy as np
import pytest

from conftest import THREAD_SWEEP, DTYPES, f32exact, below_float

_DT = {"f32": np.float32, "f64": np.float64}
# These movers do one multiply per entry (no accumulation). The float bounds
# cover the %.8g text round trip; in f64 the print is exact and a single
# multiply is correctly rounded, so the result must match to the last ulp.
_TOL = {"f32": dict(atol=1e-6), "f64": dict(rtol=1e-15, atol=0.0)}
_CLOSE = {"f32": dict(rtol=1e-6, atol=1e-7), "f64": dict(rtol=1e-15, atol=0.0)}

WARP = 32
DIMS = [3, 6, 7]
SLOTS = [0, 1, 2]  # LEFT, MAIN, RIGHT


def _write(arr, file_dtype=np.float32):
    f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    np.asarray(arr, dtype=file_dtype).tofile(f)
    f.close()
    return f.name


def _run(bins, args, dtype="f32", operands="f32"):
    """operands='f64' (with dtype='f64') passes `--f64x`: the operand file is
    native float64 (write it with _write(arr, np.float64))."""
    switch = [] if dtype == "f32" else ["--f64x"] if operands == "f64" else ["--f64"]
    cmd = ([str(bins["block_access"])] + switch
           + [str(a) for a in args])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    if res.returncode != 0:
        raise RuntimeError(f"runner failed:\n{res.stderr}")
    return np.fromstring(res.stdout.strip(), sep=" ").astype(_DT[dtype])


def _expected_strip(src, d, slot, transpose, scale, dtype="f32"):
    bw = 3 * d
    if dtype == "f64":   # the driver widens src exactly and parses scale as double
        src = f32exact(src)
    out = np.zeros((d, bw), dtype=_DT[dtype])
    for k in range(d * d):
        x, y = k % d, k // d
        out[y, slot * d + x] = scale * src[(x * d + y) if transpose else (y * d + x)]
    return out.ravel()


def _expected_dense(strip, d, slot, transpose, scale, dtype="f32"):
    bw = 3 * d
    if dtype == "f64":
        strip = f32exact(strip)
    s = strip.reshape(d, bw)
    out = np.zeros(d * d, dtype=_DT[dtype])
    for k in range(d * d):
        x, y = k % d, k // d
        out[(x * d + y) if transpose else (y * d + x)] = scale * s[y, slot * d + x]
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("transpose", [0, 1])
@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_store_block_sweep(bins, d, slot, transpose, scale, dtype):
    """store_block matches the index-map oracle and is byte-identical across the sweep."""
    src = (np.arange(d * d, dtype=np.float32) + 1.0)
    sf = _write(src)
    try:
        expected = _expected_strip(src, d, slot, transpose, scale, dtype)
        ref = None
        for t in THREAD_SWEEP:
            out = _run(bins, ["store", t, d, slot, transpose, scale, sf], dtype)
            assert np.allclose(out, expected, **_TOL[dtype]), f"d={d} slot={slot} tr={transpose} t={t}"
            if ref is None:
                ref = out
            else:
                assert np.array_equal(out, ref), f"d={d} t={t}: non-invariant"
    finally:
        os.unlink(sf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("transpose", [0, 1])
def test_load_block_sweep(bins, d, slot, transpose, dtype):
    """load_block (strip → dense) matches the oracle, byte-identical across the sweep."""
    bw = 3 * d
    rng = np.random.default_rng(d * 10 + slot)
    strip = rng.standard_normal(d * bw).astype(np.float32)
    sf = _write(strip)
    scale = -1.0 if (slot == 1) else 1.0
    try:
        expected = _expected_dense(strip, d, slot, transpose, scale, dtype)
        ref = None
        for t in THREAD_SWEEP:
            out = _run(bins, ["load", t, d, slot, transpose, scale, sf], dtype)
            assert np.allclose(out, expected, **_TOL[dtype]), f"d={d} slot={slot} tr={transpose} t={t}"
            if ref is None:
                ref = out
            else:
                assert np.array_equal(out, ref), f"d={d} t={t}: non-invariant"
    finally:
        os.unlink(sf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("slot", SLOTS)
def test_roundtrip_identity(bins, d, slot, dtype):
    """load_block ∘ store_block == identity (same TRANSPOSE, scale 1)."""
    src = np.random.default_rng(d).standard_normal(d * d).astype(np.float32)
    sf = _write(src)
    try:
        strip = _run(bins, ["store", 64, d, slot, 0, 1.0, sf], dtype)
        stf = _write(strip)
        try:
            back = _run(bins, ["load", 64, d, slot, 0, 1.0, stf], dtype)
            assert np.allclose(back, src, **_TOL[dtype])
        finally:
            os.unlink(stf)
    finally:
        os.unlink(sf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("transpose", [0, 1])
@pytest.mark.parametrize("op", ["store", "load"])
def test_warp_matches_block(bins, op, d, slot, transpose, dtype):
    """Warp store/load_block == block form at one warp."""
    bw = 3 * d
    rng = np.random.default_rng(100 + d + slot)
    n_in = d * bw if op == "load" else d * d
    src = rng.standard_normal(n_in).astype(np.float32)
    sf = _write(src)
    scale = -1.0
    try:
        block = _run(bins, [op, 64, d, slot, transpose, scale, sf], dtype)
        warp = _run(bins, [op + "_warp", WARP, d, slot, transpose, scale, sf], dtype)
        assert np.array_equal(block, warp), f"{op} d={d} slot={slot} tr={transpose}: warp != block"
    finally:
        os.unlink(sf)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gato_schur_patterns(bins, dtype):
    """The exact GATO patterns: phi_kᵀ (direct), phi_k (transpose), theta negate.
    d=STATE_SIZE arbitrary here (7); mirrors schur_linsys.cuh's three writes."""
    d = 7
    src = np.random.default_rng(0).standard_normal(d * d).astype(np.float32)
    sf = _write(src)
    try:
        # phi_kᵀ → RIGHT slot, direct
        right = _run(bins, ["store", 33, d, 2, 0, 1.0, sf], dtype).reshape(d, 3 * d)
        # phi_k → LEFT slot, transpose
        left = _run(bins, ["store", 33, d, 0, 1, 1.0, sf], dtype).reshape(d, 3 * d)
        # -theta → MAIN slot, transpose + negate
        main = _run(bins, ["store", 33, d, 1, 1, -1.0, sf], dtype).reshape(d, 3 * d)
        # rtol covers the harness's %.8g text round-trip (device values are exact).
        for y in range(d):
            for x in range(d):
                assert np.isclose(right[y, 2 * d + x], src[y * d + x], **_CLOSE[dtype])
                assert np.isclose(left[y, x], src[x * d + y], **_CLOSE[dtype])
                assert np.isclose(main[y, d + x], -src[x * d + y], **_CLOSE[dtype])
    finally:
        os.unlink(sf)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("transpose", [0, 1])
@pytest.mark.parametrize("op", ["store", "load", "store_warp", "load_warp"])
def test_scale_in_working_precision(bins, op, d, transpose, dtype):
    """A scale that float cannot represent (0.1): the product must be formed in
    the working precision, so a double path that narrowed the scale or the data
    to float is off by ~1e-9 relative and fails the f64 bound."""
    slot, scale = 1, 0.1
    load = op.startswith("load")
    src = np.random.default_rng(200 + d).standard_normal(d * 3 * d if load else d * d).astype(np.float32)
    sf = _write(src)
    try:
        out = _run(bins, [op, WARP if op.endswith("_warp") else 64, d, slot, transpose, scale, sf], dtype)
    finally:
        os.unlink(sf)
    # the driver parses scale as T: float(0.1) in f32, the double 0.1 in f64
    s = np.float32(scale) if dtype == "f32" else scale
    expected = (_expected_dense if load else _expected_strip)(src, d, slot, transpose, s, dtype)
    assert np.allclose(out, expected, **_CLOSE[dtype]), f"{op} d={d} tr={transpose} {dtype}"


# Native double operands: every entry rounds to 1.0f, so a mover that narrows
# to float writes a constant block and the exact check fails.
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("transpose", [0, 1])
@pytest.mark.parametrize("scale", [1.0, -1.0])
@pytest.mark.parametrize("op", ["store", "load", "store_warp", "load_warp"])
def test_block_movers_preserve_double_operands(bins, op, d, slot, transpose, scale):
    load = op.startswith("load")
    src = below_float(d * 3 * d if load else d * d, seed=300 + d + slot)
    assert len(set(src.astype(np.float32))) == 1, "operands must collapse in float"
    # the index map of the module docstring, on the float64 values as given
    expected = np.zeros(d * d if load else d * 3 * d)
    for k in range(d * d):
        x, y = k % d, k // d
        dense, strip = (x * d + y) if transpose else (y * d + x), y * 3 * d + slot * d + x
        if load:
            expected[dense] = scale * src[strip]
        else:
            expected[strip] = scale * src[dense]
    sf = _write(src, np.float64)
    try:
        out = _run(bins, [op, WARP if op.endswith("_warp") else 33, d, slot, transpose, scale, sf],
                   "f64", operands="f64")
    finally:
        os.unlink(sf)
    assert np.array_equal(out, expected)
