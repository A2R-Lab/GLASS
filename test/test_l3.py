"""L3 GLASS function tests — compare GPU results to NumPy/SciPy reference.

GEMM uses the standard BLAS convention: C is M×N, contraction K;
op(A) is M×K (TRANSPOSE_A ⇒ A stored K×M), op(B) is K×N (TRANSPOSE_B ⇒ B stored
N×K), ROW_MAJOR_C selects row-major output. The test net is deliberately wide:
non-square + all-distinct M,N,K (the contraction→last-dim convention swap is
SILENT on square matrices), all four transpose combos, ROW_MAJOR_C, an
alpha/beta grid, the beta=0 no-read (NaN-poison) overload, a row-major==transpose
equivalence check, a hand-written triple-loop reference, and the thread sweep.

Every test runs in float and in double (`dtype`; the driver's leading `--f64`).
The double reference is computed in float64 from the float32-rounded operands
the driver reads and is held to near machine precision, so a routine that
narrows to float anywhere fails. The double sweep covers the same shape, layout,
transpose and stride grid as the float sweep.
"""

import numpy as np
import pytest
from conftest import run_op, THREAD_SWEEP, THREAD_SWEEP_CORE, DTYPES, f32exact, dtype_tol
from conftest import make_spd, make_lower_triangular  # shared; pass rng=RNG for varied draws


RNG = np.random.default_rng(42)
# Double runs draw from their own stream so the float tests keep the exact
# inputs they had before the precision sweep was added.
RNG64 = np.random.default_rng(4242)

ATOL = 1e-3
RTOL = 1e-3

DT = {"f32": np.float32, "f64": np.float64}
# f64 product bound: the largest contraction here (K=64, unit-scale entries)
# carries ~1e-14 of rounding; 1e-12 is five orders below any float result.
_TOL = {"f32": dict(rtol=RTOL, atol=ATOL), "f64": dict(rtol=1e-12, atol=1e-12)}
# Inverses / factors of the well-conditioned draws (cond <~ 1e2).
_FACT_TOL = {"f32": dict(rtol=1e-2, atol=1e-3), "f64": dict(rtol=1e-11, atol=1e-12)}


def _tol(dtype):
    return _TOL[dtype]


def _rng(dtype):
    return RNG64 if dtype == "f64" else RNG


def _w(a, dtype):
    """Operand as the driver sees it: unchanged float32 for f32, the exactly
    widened float64 copy for f64 (so the reference is computed in float64)."""
    return f32exact(a) if dtype == "f64" else a

CG_SIMPLE = ["cg", "simple"]

# ─── gemm shapes: deliberately non-square + all-distinct M,N,K + edge rows/cols ──
GEMM_SHAPES = [
    (1, 1, 1), (2, 3, 4), (4, 2, 3), (3, 4, 2), (5, 7, 3), (7, 5, 6),
    (8, 1, 5), (1, 8, 5), (5, 8, 1), (6, 6, 6), (9, 4, 7), (16, 16, 16),
]
# Compile-time shape ids in test_l3.cu's ct_shape_dims() table.
GEMM_CT_IDS = {0: (1, 1, 1), 1: (2, 3, 4), 2: (4, 2, 3), 3: (5, 7, 3),
               4: (8, 1, 5), 5: (9, 4, 7), 6: (7, 5, 6), 7: (16, 16, 16)}
TRANSPOSE_COMBOS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def _gemm_storage(m, n, k, ta, tb, seed, dtype="f32"):
    """Return (opA, opB, A_flat, B_flat): the LOGICAL op(A) (m×k) and op(B) (k×n)
    plus the PHYSICAL column-major storage the kernel reads. A row-major operand
    is a transposed column-major operand, so TRANSPOSE stores op(_)ᵀ col-major."""
    rng = np.random.default_rng(seed)
    opA = _w(rng.standard_normal((m, k)).astype(np.float32), dtype)
    opB = _w(rng.standard_normal((k, n)).astype(np.float32), dtype)
    A_phys = opA.T if ta else opA          # (k×m) when transposed, else (m×k)
    B_phys = opB.T if tb else opB          # (n×k) when transposed, else (k×n)
    A_flat = np.asfortranarray(A_phys).ravel(order='F')
    B_flat = np.asfortranarray(B_phys).ravel(order='F')
    return opA, opB, A_flat, B_flat


def _c_flat(C0, rmc):
    return np.ascontiguousarray(C0).ravel() if rmc else np.asfortranarray(C0).ravel(order='F')


def _decode(result, m, n, rmc):
    return result.reshape(m, n) if rmc else result.reshape(m, n, order='F')


def _gemm_ref_triple(alpha, opA, opB, beta, C0, dtype="f32"):
    """Hand-written triple-loop reference, independent of numpy `@` — the
    migration-safety net that would catch a wrong dim mapping even if `@` and the
    kernel shared a bug."""
    m, k = opA.shape
    _, n = opB.shape
    out = np.array(C0, dtype=np.float64)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += float(opA[i, t]) * float(opB[t, j])
            out[i, j] = alpha * s + beta * float(C0[i, j])
    return out.astype(DT[dtype])


# ─── gemm: runtime, full shape × transpose × ROW_MAJOR_C matrix ────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", GEMM_SHAPES)
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
@pytest.mark.parametrize("rmc", [0, 1])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_gemm_rt(bins, m, n, k, ta, tb, rmc, version, dtype):
    """Runtime gemm across non-square shapes, all 4 transpose combos, both C
    layouts, oracle = alpha*op(A)@op(B)+beta*C. Thread-invariant (byte-identical)
    over the core sweep."""
    alpha, beta = 1.5, 0.3
    seed = 1000 + m * 100 + n * 10 + k + ta * 3 + tb * 7 + rmc * 11
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed, dtype=dtype)
    C0 = _w(np.random.default_rng(seed + 1).standard_normal((m, n)).astype(np.float32), dtype)
    expected = (alpha * (opA @ opB) + beta * C0).astype(DT[dtype])
    ref = None
    for th in THREAD_SWEEP_CORE:
        result = run_op(bins["l3"], "gemm_rt", version,
                        args=[th, m, n, k, ta, tb, rmc, 0, alpha, beta],
                        inputs=[A_flat, B_flat, _c_flat(C0, rmc)], dtype=dtype)
        got = _decode(result, m, n, rmc)
        assert np.allclose(got, expected, **_tol(dtype)), \
            f"m,n,k={m},{n},{k} ta,tb={ta},{tb} rmc={rmc} th={th}"
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), \
                f"non-invariant: m,n,k={m},{n},{k} ta,tb={ta},{tb} rmc={rmc} th={th}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", [(5, 7, 3), (7, 5, 6), (8, 1, 5), (9, 4, 7)])
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
def test_gemm_rt_full_sweep(bins, m, n, k, ta, tb, dtype):
    """Dedicated thread-invariance over the FULL sweep (1,7,31,32,33,57,64,96,128,256)
    at representative non-square shapes — byte-identical at every block size."""
    alpha, beta = -1.25, 0.5
    seed = 2000 + m * 13 + n * 5 + k + ta + tb
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed, dtype=dtype)
    C0 = _w(np.random.default_rng(seed + 1).standard_normal((m, n)).astype(np.float32), dtype)
    expected = (alpha * (opA @ opB) + beta * C0).astype(DT[dtype])
    ref = None
    for th in THREAD_SWEEP:
        result = run_op(bins["l3"], "gemm_rt", "simple",
                        args=[th, m, n, k, ta, tb, 0, 0, alpha, beta],
                        inputs=[A_flat, B_flat, _c_flat(C0, 0)], dtype=dtype)
        assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), f"non-invariant th={th}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("alpha,beta", [(1, 0), (1, 1), (0, 1), (1.5, 0.3), (-1.25, 0.5), (0, 0)])
def test_gemm_rt_alpha_beta(bins, alpha, beta, dtype):
    """alpha/beta grid at a non-square shape (beta!=0 reads C)."""
    m, n, k = 5, 7, 3
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, 0, 0, seed=77, dtype=dtype)
    C0 = _w(np.random.default_rng(78).standard_normal((m, n)).astype(np.float32), dtype)
    expected = (alpha * (opA @ opB) + beta * C0).astype(DT[dtype])
    result = run_op(bins["l3"], "gemm_rt", "simple",
                    args=[64, m, n, k, 0, 0, 0, 0, alpha, beta],
                    inputs=[A_flat, B_flat, _c_flat(C0, 0)], dtype=dtype)
    assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", [(5, 7, 3), (8, 1, 5), (6, 6, 6)])
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
def test_gemm_rt_beta0_no_read(bins, m, n, k, ta, tb, dtype):
    """The no-beta overload (nb=1) must OVERWRITE C and never read it: a
    NaN-poisoned C must not contaminate the result."""
    alpha = 1.5
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed=303, dtype=dtype)
    C_poison = np.full((m, n), np.nan, dtype=np.float32)
    expected = (alpha * (opA @ opB)).astype(DT[dtype])
    result = run_op(bins["l3"], "gemm_rt", "simple",
                    args=[64, m, n, k, ta, tb, 0, 1, alpha, 0.0],
                    inputs=[A_flat, B_flat, _c_flat(C_poison, 0)], dtype=dtype)
    assert not np.any(np.isnan(result)), "beta=0 no-read overload read the NaN-poisoned C"
    assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", [(5, 7, 3), (8, 1, 5), (6, 6, 6), (16, 4, 8)])
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
def test_gemm_rt_betaform_beta0_no_read(bins, m, n, k, ta, tb, dtype):
    """BLAS beta==0 semantics: the BETA overload (nb=0) called with beta=0 must
    also treat C as write-only — 0*NaN must not poison the result. Regression
    for the GRiD s_vaf uninit-smem NaN (2026-07-08); the (16,4,8) shape takes
    the tile4 fast path."""
    alpha = 1.5
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed=304, dtype=dtype)
    C_poison = np.full((m, n), np.nan, dtype=np.float32)
    expected = (alpha * (opA @ opB)).astype(DT[dtype])
    result = run_op(bins["l3"], "gemm_rt", "simple",
                    args=[64, m, n, k, ta, tb, 0, 0, alpha, 0.0],
                    inputs=[A_flat, B_flat, _c_flat(C_poison, 0)], dtype=dtype)
    assert not np.any(np.isnan(result)), "beta form at beta=0 read the NaN-poisoned C"
    assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", [(5, 7, 3), (8, 1, 5), (9, 4, 7)])
def test_gemm_rowmajor_is_transpose(bins, m, n, k, dtype):
    """Row-major == transpose, bit-for-bit: feeding op(A) as a row-major M×K buffer
    (read with TRANSPOSE_A over its col-major K×M view) yields output IDENTICAL to
    the plain col-major NN call. Proves pruning per-operand ROW_MAJOR is loss-free."""
    rng = np.random.default_rng(404)
    opA = _w(rng.standard_normal((m, k)).astype(np.float32), dtype)
    opB = _w(rng.standard_normal((k, n)).astype(np.float32), dtype)
    C0 = _w(rng.standard_normal((m, n)).astype(np.float32), dtype)
    alpha, beta = 1.3, 0.4
    # Path 1: NN — A stored col-major (m×k).
    A_nn = np.asfortranarray(opA).ravel(order='F')
    r_nn = run_op(bins["l3"], "gemm_rt", "simple",
                  args=[64, m, n, k, 0, 0, 0, 0, alpha, beta],
                  inputs=[A_nn, np.asfortranarray(opB).ravel(order='F'), _c_flat(C0, 0)], dtype=dtype)
    # Path 2: TA — same opA but stored row-major (== col-major (k×m)), read transposed.
    A_ta = np.ascontiguousarray(opA).ravel()        # row-major M×K bytes
    r_ta = run_op(bins["l3"], "gemm_rt", "simple",
                  args=[64, m, n, k, 1, 0, 0, 0, alpha, beta],
                  inputs=[A_ta, np.asfortranarray(opB).ravel(order='F'), _c_flat(C0, 0)], dtype=dtype)
    assert np.array_equal(r_nn, r_ta), "row-major-via-transpose differs from col-major NN"


# ─── gemm: compile-time (magic-multiply) path + hand-written reference ─────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape_id", list(GEMM_CT_IDS.keys()))
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
def test_gemm_ct(bins, shape_id, ta, tb, dtype):
    """Compile-time-size gemm across the non-square shape table, all transpose
    combos, vs a hand-written triple-loop reference; thread-invariant."""
    m, n, k = GEMM_CT_IDS[shape_id]
    alpha, beta = 1.5, 0.3
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed=500 + shape_id, dtype=dtype)
    C0 = _w(np.random.default_rng(600 + shape_id).standard_normal((m, n)).astype(np.float32), dtype)
    expected = _gemm_ref_triple(alpha, opA, opB, beta, C0, dtype=dtype)
    ref = None
    for th in THREAD_SWEEP_CORE:
        result = run_op(bins["l3"], "gemm_ct", "simple",
                        args=[th, shape_id, ta, tb, 0, 0, alpha, beta],
                        inputs=[A_flat, B_flat, _c_flat(C0, 0)], dtype=dtype)
        assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype)), \
            f"shape_id={shape_id} ({m},{n},{k}) ta,tb={ta},{tb} th={th}"
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), f"non-invariant shape_id={shape_id} th={th}"


# ─── gemm: single-warp (one warp, launched <<<1,32>>>) ────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape_id", [0, 1, 2, 3, 4, 5, 6])  # skip 16×16×16 (warp = 256 outputs serial-K, slow but fine)
@pytest.mark.parametrize("ta,tb", TRANSPOSE_COMBOS)
def test_gemm_warp(bins, shape_id, ta, tb, dtype):
    """Single-warp compile-time gemm == hand reference at one warp."""
    m, n, k = GEMM_CT_IDS[shape_id]
    alpha, beta = 1.5, 0.3
    opA, opB, A_flat, B_flat = _gemm_storage(m, n, k, ta, tb, seed=700 + shape_id, dtype=dtype)
    C0 = _w(np.random.default_rng(800 + shape_id).standard_normal((m, n)).astype(np.float32), dtype)
    expected = _gemm_ref_triple(alpha, opA, opB, beta, C0, dtype=dtype)
    result = run_op(bins["l3"], "gemm_warp", "warp",
                    args=[0, shape_id, ta, tb, 0, 0, alpha, beta],
                    inputs=[A_flat, B_flat, _c_flat(C0, 0)], dtype=dtype)
    assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))


# ─── gemm_tiled (no transpose; A m×k, B k×n, C m×n) ──────────────────────────

# gemm_tiled is one-output-per-thread by contract (blockDim >= m*n; the auto
# dispatcher only selects it when that holds) — so the invariance sweep runs
# over VALID counts: exact m*n, a ragged m*n+13, and the dispatch-typical 256.
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tcase", ["exact", "ragged", "256"])
@pytest.mark.parametrize("m,n,k", [(4, 6, 5), (8, 8, 8), (12, 4, 6), (6, 10, 7), (4, 3, 4)])
def test_gemm_tiled(bins, m, n, k, tcase, dtype):
    threads = {"exact": m * n, "ragged": m * n + 13, "256": 256}[tcase]
    alpha, beta = 1.5, 0.3
    A = _w(_rng(dtype).random((m, k)).astype(np.float32), dtype)   # A is m×k
    B = _w(_rng(dtype).random((k, n)).astype(np.float32), dtype)   # B is k×n
    C = _w(_rng(dtype).random((m, n)).astype(np.float32), dtype)
    C0 = C.copy()
    result = run_op(bins["l3"], "gemm_tiled", "simple",
                    args=[threads, m, n, k, alpha, beta],
                    inputs=[np.asfortranarray(A).ravel(order='F'),
                            np.asfortranarray(B).ravel(order='F'),
                            np.asfortranarray(C).ravel(order='F')], dtype=dtype)
    expected = (alpha * A @ B + beta * C0).astype(DT[dtype])
    mat = result.reshape(m, n, order='F')
    assert np.allclose(mat, expected, **_tol(dtype))


# ─── gemm_strided (standard convention, explicit leading dims) ────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("alpha,beta", [(1.5, 0.3), (1.0, 0.0)])
@pytest.mark.parametrize("op,m,n,k,a_rs,b_rs", [
    ("rsgemm_6x6x6_6_6", 6, 6, 6, 6, 6),
    ("rsgemm_6x6x6_8_8", 6, 6, 6, 8, 8),
    ("rsgemm_4x4x4_4_4", 4, 4, 4, 4, 4),
    ("rsgemm_4x4x4_6_6", 4, 4, 4, 6, 6),
    ("rsgemm_5x7x3_8_6", 5, 7, 3, 8, 6),
])
def test_gemm_strided(bins, op, m, n, k, a_rs, b_rs, alpha, beta, dtype):
    # A is M×K, lead A_RS: A[m][k] = A_flat[m + k*a_rs].
    # B is K×N, lead B_RS: B[k][n] = B_flat[k + n*b_rs].  C standard col-major.
    A_storage = np.zeros((a_rs, k), dtype=DT[dtype])
    A_storage[:m, :] = _rng(dtype).random((m, k)).astype(np.float32)
    B_storage = np.zeros((b_rs, n), dtype=DT[dtype])
    B_storage[:k, :] = _rng(dtype).random((k, n)).astype(np.float32)
    C = _w(_rng(dtype).random((m, n)).astype(np.float32), dtype)
    C0 = C.copy()
    A_flat = np.asfortranarray(A_storage).ravel(order='F')
    B_flat = np.asfortranarray(B_storage).ravel(order='F')
    C_flat = np.asfortranarray(C).ravel(order='F')
    ref = None
    for th in THREAD_SWEEP_CORE:
        result = run_op(bins["l3"], op, "simple",
                        args=[th, alpha, beta], inputs=[A_flat, B_flat, C_flat], dtype=dtype)
        expected = (alpha * A_storage[:m, :] @ B_storage[:k, :] + beta * C0).astype(DT[dtype])
        mat = result.reshape(m, n, order='F')
        assert np.allclose(mat, expected, **_tol(dtype)), f"{op} th={th}"
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), f"{op} non-invariant th={th}"


# ─── packed_gemm (compile-time 4×K) ───────────────────────────────────────────

def _make_packed_vec(size, case, dtype="f32"):
    rng = _rng(dtype)
    if case == "positive": return _w(rng.random(size).astype(np.float32), dtype)
    if case == "negative": return _w(-rng.random(size).astype(np.float32), dtype)
    if case == "mixed":    return _w((rng.random(size) - 0.5).astype(np.float32), dtype)
    if case == "zero":     return _w(np.zeros(size, dtype=np.float32), dtype)
    if case == "tiny":     return _w((rng.random(size) * 1e-6).astype(np.float32), dtype)
    raise ValueError(case)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("case", ["positive", "negative", "mixed", "zero", "tiny"])
@pytest.mark.parametrize("k", [16, 32, 48, 64])
def test_packed_gemm(bins, k, case, threads, dtype):
    # glass::gemm<float,4,4,K>: C(4×4) = alpha * A(4×K) * B(K×4) + beta * C(4×4).
    m, n = 4, 4
    alpha, beta = 1.5, 0.3
    A = _make_packed_vec(m * k, case, dtype=dtype).reshape(m, k)   # A is 4×K
    B = _make_packed_vec(k * n, case, dtype=dtype).reshape(k, n)   # B is K×4
    C = _make_packed_vec(m * n, case, dtype=dtype).reshape(m, n)
    C0 = C.copy()
    result = run_op(bins["l3"], f"packed_gemm_4x4x{k}", "simple",
                    args=[threads, alpha, beta],
                    inputs=[np.asfortranarray(A).ravel(order='F'),
                            np.asfortranarray(B).ravel(order='F'),
                            np.asfortranarray(C).ravel(order='F')], dtype=dtype)
    expected = (alpha * A @ B + beta * C0).astype(DT[dtype])
    mat = result.reshape(m, n, order='F')
    assert np.allclose(mat, expected, **_tol(dtype))




# ─── inv ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [3, 4, 6])
def test_inv_dense(bins, n, dtype):
    """inv_dense: out-of-place inverse (separate Ainv buffer), thread-swept
    byte-identical, vs np.linalg.inv."""
    A = _w(make_spd(n, seed=n + 7), dtype)
    A_col = np.asfortranarray(A).ravel(order='F')
    expected = np.linalg.inv(A).astype(DT[dtype])
    ref = None
    for threads in THREAD_SWEEP:
        result = run_op(bins["l3"], "inv_dense", "simple",
                        args=[threads, n], inputs=[A_col], dtype=dtype)
        Ainv = result.reshape(n, n, order='F')
        assert np.allclose(Ainv, expected, **_FACT_TOL[dtype]), \
            f"n={n} threads={threads}: mismatch vs np.linalg.inv"
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), f"threads={threads} not byte-identical"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [3, 4, 6])
@pytest.mark.parametrize("cond", [None, 1e4])  # well-conditioned + ill-conditioned
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_inv(bins, n, cond, version, dtype):
    """inv across the canonical thread sweep (incl. partial/odd/non-warp
    counts), two input conditionings. The augmented-row save loop must be
    grid-strided (`ind += size`); a non-strided `ind++` is a write-write race that
    compute-sanitizer racecheck flags even though every racing write stores the same
    value (so it is invisible at 32/256 — see test_hardening doc). Output must be
    byte-for-byte identical at every block size."""
    A = _w(make_spd(n, seed=n, cond=cond), dtype)
    # inv expects [A | I] layout (n*2n) column-major
    AI = np.hstack([A, np.eye(n, dtype=np.float32)])   # row layout (n x 2n)
    AI_col = np.asfortranarray(AI).ravel(order='F')
    expected = np.linalg.inv(A).astype(DT[dtype])
    rtol, atol = (1e-2, 1e-3) if cond is None else (5e-2, 5e-3)
    if dtype == "f64":
        # cond=1e4 costs about cond*eps ~ 1e-12 of forward error in double.
        rtol, atol = (1e-11, 1e-12) if cond is None else (1e-9, 1e-10)
    ref = None
    for threads in THREAD_SWEEP:
        result = run_op(bins["l3"], "inv", version, args=[threads, n], inputs=[AI_col], dtype=dtype)
        Ainv = result.reshape(n, n, order='F')
        assert np.allclose(Ainv, expected, rtol=rtol, atol=atol), \
            f"n={n} cond={cond} threads={threads}: mismatch vs np.linalg.inv"
        if ref is None:
            ref = result
        else:
            assert np.array_equal(result, ref), \
                f"n={n} cond={cond} threads={threads}: output differs from threads=1"


def _aug(M, d):
    # [M | I] column-major augmented buffer for inv
    return np.asfortranarray(np.hstack([M, np.eye(d, dtype=np.float32)])).ravel(order='F')


# ─── inv_pivot (robust partial-pivoting) ──────────────────────────────────────

def _run_inv_pivot(bins, A, n, threads, dtype="f32"):
    """Run the partial-pivoting inverse on A (n x n) with a given block size."""
    AI = np.hstack([A, np.eye(n, dtype=np.float32)])      # row layout (n x 2n)
    AI_col = np.asfortranarray(AI).ravel(order='F')
    result = run_op(bins["l3"], "inv_pivot", "simple",
                    args=[threads, n], inputs=[AI_col], dtype=dtype)
    return result.reshape(n, n, order='F')


def _near_singular_leading(n, rng=RNG):
    """Invertible matrix whose UNPIVOTED Gauss-Jordan hits a tiny/zero leading
    pivot: a tiny A[0,0] with a large entry lower in column 0 (the partial-pivot
    path swaps it up; the plain path divides by ~0)."""
    A = make_spd(n, rng=rng)
    A[0, 0] = 1e-7                 # tiny leading pivot
    A[n - 1, 0] = 5.0             # large later entry in column 0 → must pivot up
    A[0, n - 1] = 5.0            # keep it reasonably conditioned / nonsymmetric
    return A.astype(np.float32)


def _zero_diagonal_perm(n, rng=RNG):
    """Invertible matrix with a literal ZERO on the (0,0) diagonal — the plain
    path divides by exactly 0; partial pivoting swaps a nonzero row up."""
    A = make_spd(n, rng=rng)
    # Swap rows 0 and 1 of an SPD matrix then zero the (0,0) entry: still
    # invertible, but A[0,0] == 0 breaks the unpivoted divide.
    A[[0, 1], :] = A[[1, 0], :]
    A[0, 0] = 0.0
    return A.astype(np.float32)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [2, 3, 4, 6, 8])
def test_inv_pivot(bins, n, dtype):
    """Robust partial-pivoting inverse matches np.linalg.inv on well-conditioned
    SPD matrices, across a thread-count sweep (1, 7, 33, 256) with identical
    output at every block size."""
    A = _w(make_spd(n, rng=_rng(dtype)), dtype)
    expected = np.linalg.inv(A).astype(DT[dtype])
    ref = None
    for threads in (1, 7, 33, 256):
        Ainv = _run_inv_pivot(bins, A, n, threads, dtype=dtype)
        assert np.allclose(Ainv, expected, **_FACT_TOL[dtype]), \
            f"n={n} threads={threads}: mismatch vs np.linalg.inv"
        if ref is None:
            ref = Ainv
        else:
            # Thread-count invariance: byte-for-byte identical across block sizes.
            assert np.array_equal(Ainv, ref), \
                f"n={n} threads={threads}: output differs from threads=1"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("maker", [_near_singular_leading, _zero_diagonal_perm])
def test_inv_pivot_near_singular(bins, n, maker, dtype):
    """Partial pivoting is CORRECT on matrices whose leading pivot is tiny or
    exactly zero (the unpivoted path would divide by ~0 / produce garbage).
    Same thread-count sweep, identical output across block sizes."""
    A = _w(maker(n, _rng(dtype)), dtype)
    expected = np.linalg.inv(A).astype(DT[dtype])
    ref = None
    for threads in (1, 7, 33, 256):
        Ainv = _run_inv_pivot(bins, A, n, threads, dtype=dtype)
        assert np.allclose(Ainv, expected, **_FACT_TOL[dtype]), \
            f"n={n} threads={threads} maker={maker.__name__}: mismatch vs np.linalg.inv"
        if ref is None:
            ref = Ainv
        else:
            assert np.array_equal(Ainv, ref), \
                f"n={n} threads={threads} maker={maker.__name__}: output differs from threads=1"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("dimA,dimB", [(4, 4), (6, 4), (3, 6)])
def test_inv2(bins, dimA, dimB, threads, dtype):
    # fused 2-matrix invert: same augmented [A|I] convention, interleaved sweep
    A = _w(make_spd(dimA, rng=_rng(dtype)), dtype); B = _w(make_spd(dimB, rng=_rng(dtype)), dtype)
    res = run_op(bins["l3"], "inv2", "simple", args=[threads, dimA, dimB, max(dimA, dimB)],
                 inputs=[_aug(A, dimA), _aug(B, dimB)], dtype=dtype)
    assert np.allclose(res[0].reshape(dimA, dimA, order='F'), np.linalg.inv(A), **_FACT_TOL[dtype])
    assert np.allclose(res[1].reshape(dimB, dimB, order='F'), np.linalg.inv(B), **_FACT_TOL[dtype])


# (12,12,6) mirrors GATO's Schur fused-3 (STATE_SIZE=12, CONTROL_SIZE=6 for indy7)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("dimA,dimB,dimC", [(12, 12, 6), (6, 6, 6), (4, 6, 3)])
def test_inv3(bins, dimA, dimB, dimC, threads, dtype):
    A = _w(make_spd(dimA, rng=_rng(dtype)), dtype); B = _w(make_spd(dimB, rng=_rng(dtype)), dtype); C = _w(make_spd(dimC, rng=_rng(dtype)), dtype)
    res = run_op(bins["l3"], "inv3", "simple", args=[threads, dimA, dimB, dimC, max(dimA, dimB, dimC)],
                 inputs=[_aug(A, dimA), _aug(B, dimB), _aug(C, dimC)], dtype=dtype)
    for M, d, r in [(A, dimA, res[0]), (B, dimB, res[1]), (C, dimC, res[2])]:
        assert np.allclose(r.reshape(d, d, order='F'), np.linalg.inv(M), **_FACT_TOL[dtype])


# ─── dimm (diagonal-matrix multiply, cuBLAS dgmm analogue) ───────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("m,n", [(4, 6), (8, 8), (5, 3), (12, 7)])
def test_dimm(bins, m, n, right, threads, dtype):
    alpha = 1.5
    d = _w(_rng(dtype).standard_normal(n if right else m).astype(np.float32), dtype)
    B = _w(_rng(dtype).standard_normal((m, n)).astype(np.float32), dtype)
    result = run_op(bins["l3"], "dimm", "simple",
                    args=[threads, m, n, int(right), alpha],
                    inputs=[d, np.asfortranarray(B).ravel(order='F')], dtype=dtype)
    expected = (alpha * (B @ np.diag(d)) if right else alpha * (np.diag(d) @ B)).astype(DT[dtype])
    assert np.allclose(result.reshape(m, n, order='F'), expected, **_tol(dtype))


# ─── chol ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("n", [3, 4, 6])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_chol(bins, n, version, threads, dtype):
    A = _w(make_spd(n, rng=_rng(dtype)), dtype)
    A_col = np.asfortranarray(A).ravel(order='F')
    result = run_op(bins["l3"], "chol", version, args=[threads, n], inputs=[A_col], dtype=dtype)
    L_gpu = result.reshape(n, n, order='F')
    # Extract lower triangle
    L_gpu = np.tril(L_gpu)
    L_ref = np.linalg.cholesky(A).astype(DT[dtype])
    assert np.allclose(L_gpu, L_ref, **_FACT_TOL[dtype])


# ─── trsm ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("threads", THREAD_SWEEP_CORE)
@pytest.mark.parametrize("n", [3, 4, 6, 8])
@pytest.mark.parametrize("nrhs", [1, 3])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("version", CG_SIMPLE)
def test_trsm(bins, n, nrhs, transpose, version, threads, dtype):
    L = _w(make_lower_triangular(n, rng=_rng(dtype)), dtype)
    B = _w(_rng(dtype).random((n, nrhs)).astype(np.float32), dtype)
    L_col = np.asfortranarray(L).ravel(order='F')
    B_col = np.asfortranarray(B).ravel(order='F')
    result = run_op(bins["l3"], "trsm", version,
                    args=[threads, n, nrhs, int(transpose)], inputs=[L_col, B_col], dtype=dtype)
    X = result.reshape(n, nrhs, order='F')
    # Verify op(L) @ X == B (residual check avoids scipy dependency)
    opL = L.T if transpose else L
    residual = opL.astype(np.float64) @ X.astype(np.float64) - B.astype(np.float64)
    assert np.allclose(residual, 0, atol=dtype_tol(dtype, 1e-3, 1e-11))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transpose", [False, True])
def test_trsm_warp_7_3(bins, transpose, dtype):
    # Single-warp multi-RHS trsm (compile-time N=7, NRHS=3), forward + transpose.
    n, nrhs = 7, 3
    L = _w(make_lower_triangular(n, rng=_rng(dtype)), dtype)
    B = _w(_rng(dtype).random((n, nrhs)).astype(np.float32), dtype)
    L_col = np.asfortranarray(L).ravel(order='F')
    B_col = np.asfortranarray(B).ravel(order='F')
    result = run_op(bins["l3"], "trsm_warp", "warp",
                    args=[int(transpose)], inputs=[L_col, B_col], dtype=dtype)
    X = result.reshape(n, nrhs, order='F')
    opL = L.T if transpose else L
    residual = opL.astype(np.float64) @ X.astype(np.float64) - B.astype(np.float64)
    assert np.allclose(residual, 0, atol=dtype_tol(dtype, 1e-3, 1e-11))


# ─── warp:: (single warp, launched <<<1,32>>>) ────────────────────────────────


@pytest.mark.parametrize("dtype", DTYPES)
def test_posv_warp_7(bins, dtype):
    # Single-warp SPD solve A x = b via warp:: potrf + trsv forward/back (N=7).
    n = 7
    A = _w(make_spd(n, rng=_rng(dtype)), dtype)
    b = _w(_rng(dtype).random(n).astype(np.float32), dtype)
    A_col = np.asfortranarray(A).ravel(order='F')
    result = run_op(bins["l3"], "posv_warp", "warp", args=[n], inputs=[A_col, b], dtype=dtype)
    residual = A.astype(np.float64) @ result.astype(np.float64) - b.astype(np.float64)
    assert np.allclose(residual, 0, atol=dtype_tol(dtype, 1e-3, 1e-11))


# ─── scale + conditioning hardening (2026-08-11) ──────────────────────────────
# The standard draws above are unit-scale and well-conditioned; these sweeps
# assert the tolerances are genuinely RELATIVE (same relative accuracy at 1e∓3
# input scale) and that the factor/solve chain is backward-stable on cond≈1e6
# spectra. Ill-conditioned checks are residual-based on purpose: the FORWARD
# error ||x − x*|| may legitimately reach cond·eps in f32; the backward
# residual may not.

SCALES = [1e-3, 1e3]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("s", SCALES)
@pytest.mark.parametrize("m,n,k", [(5, 7, 3), (16, 16, 16)])
def test_gemm_rt_scale(bins, s, m, n, k, dtype):
    """gemm at 1e∓3 input scale: dividing the s² output scale back out must
    reproduce the (quantized-input) oracle at the standard relative tolerance."""
    _, _, A_flat, B_flat = _gemm_storage(m, n, k, 0, 0, seed=4242 + m, dtype=dtype)
    As = _w((A_flat * s).astype(np.float32), dtype)
    Bs = _w((B_flat * s).astype(np.float32), dtype)
    result = run_op(bins["l3"], "gemm_rt", "simple",
                    args=[64, m, n, k, 0, 0, 0, 0, 1.0, 0.0],
                    inputs=[As, Bs, np.zeros(m * n, np.float32)], dtype=dtype)
    got = result.reshape(m, n, order='F').astype(np.float64) / (s * s)
    expected = (As.reshape(m, k, order='F').astype(np.float64)
                @ Bs.reshape(k, n, order='F').astype(np.float64)) / (s * s)
    assert np.allclose(got, expected, **_tol(dtype)), \
        f"gemm relative accuracy lost at scale {s} (m,n,k={m},{n},{k})"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("s", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("cond", [None, 1e6])
@pytest.mark.parametrize("n", [4, 8])
def test_chol_scale_conditioning(bins, s, cond, n, dtype):
    """Cholesky is backward-stable: the relative factorization residual
    ||LLᵀ − A||_F/||A||_F stays at f32 machine levels regardless of the s²
    input scale or a cond≈1e6 spectrum."""
    A = _w(((s * s) * make_spd(n, seed=310 + n, cond=cond).astype(np.float64))
           .astype(np.float32), dtype)
    result = run_op(bins["l3"], "chol", "simple", args=[256, n],
                    inputs=[np.asfortranarray(A).ravel(order='F')], dtype=dtype)
    L = np.tril(result.reshape(n, n, order='F')).astype(np.float64)
    rel = np.linalg.norm(L @ L.T - A, 'fro') / np.linalg.norm(A, 'fro')
    assert rel < dtype_tol(dtype, 5e-6, 5e-14), f"chol residual {rel:.2e} (s={s}, cond={cond}, n={n})"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("transpose", [False, True])
def test_trsm_conditioning(bins, transpose, dtype):
    """Triangular solve with a geometric diagonal spanning 1e3..1e-3
    (cond(L) ≈ 1e6): normalized backward residual stays at f32 levels."""
    n, nrhs = 8, 3
    L = _w(np.tril(np.random.default_rng(55).standard_normal((n, n))).astype(np.float32), dtype)
    np.fill_diagonal(L, np.geomspace(1e3, 1e-3, n).astype(np.float32))
    B = _w(np.random.default_rng(56).standard_normal((n, nrhs)).astype(np.float32), dtype)
    result = run_op(bins["l3"], "trsm", "simple",
                    args=[256, n, nrhs, int(transpose)],
                    inputs=[np.asfortranarray(L).ravel(order='F'),
                            np.asfortranarray(B).ravel(order='F')], dtype=dtype)
    X = result.reshape(n, nrhs, order='F').astype(np.float64)
    opL = (L.T if transpose else L).astype(np.float64)
    rel = np.linalg.norm(opL @ X - B) / (np.linalg.norm(opL) * np.linalg.norm(X) + 1e-300)
    assert rel < dtype_tol(dtype, 5e-6, 5e-14), f"trsm backward residual {rel:.2e} (transpose={transpose})"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cond", [1e4, 1e6])
def test_posv_warp_7_conditioning(bins, cond, dtype):
    """warp:: SPD solve on an ill-conditioned spectrum — residual-based."""
    n = 7
    A = _w(make_spd(n, seed=99, cond=cond), dtype)
    b = _w(np.random.default_rng(98).standard_normal(n).astype(np.float32), dtype)
    x = run_op(bins["l3"], "posv_warp", "warp", args=[n],
               inputs=[np.asfortranarray(A).ravel(order='F'), b], dtype=dtype).astype(np.float64)
    rel = np.linalg.norm(A.astype(np.float64) @ x - b) / (
        np.linalg.norm(A) * np.linalg.norm(x) + 1e-300)
    assert rel < dtype_tol(dtype, 5e-6, 5e-14), f"posv_warp residual {rel:.2e} at cond={cond}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n,k", [(4, 4, 4), (16, 16, 16), (32, 32, 32)])
def test_gemm_dispatch(bins, m, n, k, dtype):
    """gemm_dispatch (auto tiled-vs-plain) + the host glass_gemm_dispatch_smem
    sizing helper: whichever path the dispatch picks must match numpy, at every
    swept thread count (the smem helper decides per (m, n, threads))."""
    rng = np.random.default_rng(97 + m)
    A = _w(rng.standard_normal((m, k)).astype(np.float32), dtype)
    B = _w(rng.standard_normal((k, n)).astype(np.float32), dtype)
    expected = (A.astype(np.float64) @ B.astype(np.float64)).astype(DT[dtype])
    for th in (32, 128, 256):
        result = run_op(bins["l3"], "gemm_dispatch", "simple",
                        args=[th, m, n, k, 1.0, 0.0],
                        inputs=[np.asfortranarray(A).ravel(order='F'),
                                np.asfortranarray(B).ravel(order='F'),
                                np.zeros(m * n, np.float32)], dtype=dtype)
        assert np.allclose(result.reshape(m, n, order='F'), expected,
                           **_tol(dtype)), f"m,n,k={m},{n},{k} th={th}"
