#pragma once
#include <cstdint>

/**
 * @file solve.cuh
 * @brief Block-wide preconditioned conjugate gradient (`glass::pcg`).
 *
 * Solves a single block-tridiagonal SPD system `S x = b` inside ONE CUDA block,
 * with a block-tridiagonal preconditioner `Pinv` applied as `z = Pinv r`. This
 * is the single-block (one-block-per-problem) PCG — launch one block per
 * independent solve. It uses only `__syncthreads()` (no cooperative groups);
 * for the cooperative grid-wide variant see the backlog `glass::cgrps::grid`.
 *
 * Layouts (see `glass::bdmv`): `S` and `Pinv` are block-tridiagonal
 * `[L|D|R]` row-major strips; all vectors use the padded layout
 * `(knot_points + 2) * state_size` (one `state_size` pad block on each end).
 * The caller seeds `x` with an initial guess (zeros are fine).
 *
 * Convergence is tested on the preconditioned residual `rho = rᵀ z`:
 * `|rho| < abs_tol + rel_tol * |rho_init|`.
 *
 * Allocate `pcg_scratch_bytes<T,state_size,knot_points>(threads)` bytes of
 * dynamic shared memory and pass its base as `s_mem` (5 padded vectors + the
 * warp-dot scratch). Five scalars live in static `__shared__`. Any launch
 * thread count is legal (the warp-dot reduction bounds its shuffle mask to
 * the active lanes of a ragged last warp); multiples of 32 keep the best
 * throughput and are bit-identical to the historical results. Like `dot_fast`
 * itself, results are reduction-order-dependent across DIFFERENT thread
 * counts (each count is individually deterministic).
 */

/**
 * @brief Dynamic shared-memory byte count needed by `glass::pcg`.
 *
 * Host- or device-callable. Pass the return value directly as the kernel's
 * dynamic-shared-memory byte count. It covers the 5 padded work vectors plus
 * the warp-dot scratch (`ceil(threads/32)`); the 5 scalars are static
 * `__shared__`.
 *
 * @tparam T            Scalar type.
 * @tparam state_size   Block dimension.
 * @tparam knot_points  Number of block-rows.
 * @param threads  Launch thread count (`blockDim.x`).
 * @return Bytes of dynamic shared memory required.
 */
template <typename T, uint32_t state_size, uint32_t knot_points>
__host__ __device__ inline constexpr std::size_t pcg_scratch_bytes(uint32_t threads)
{
    return (static_cast<std::size_t>(5u * ((knot_points + 2u) * state_size)) + ((threads + 31u) / 32u)) * sizeof(T);
}

/**
 * @brief Solve `S x = b` by preconditioned conjugate gradient, one block (`glass::pcg`).
 *
 * @tparam T            Scalar type (e.g. `float`, `double`).
 * @tparam state_size   Block dimension (= `BlockSize` of the banded layout).
 * @tparam knot_points  Number of block-rows.
 * @param x          In/out padded solution, length `(knot_points+2)*state_size`
 *                   (seed with an initial guess; result written back here).
 * @param S          Block-tridiagonal SPD system, `[L|D|R]` row-major strips.
 * @param Pinv       Block-tridiagonal preconditioner, `[L|D|R]` row-major strips.
 * @param b          Padded right-hand side.
 * @param s_mem      Base of a dynamic-shared allocation of
 *                   `pcg_scratch_bytes<T,...>(blockDim.x)` bytes.
 * @param max_iters  Maximum CG iterations.
 * @param rel_tol    Relative tolerance on the preconditioned residual.
 * @param abs_tol    Absolute tolerance on the preconditioned residual.
 * @param iters      Output: iteration count written by thread 0 (may be null-safe
 *                   only if the caller guarantees a valid pointer; pass a valid
 *                   device address).
 */
template <typename T, uint32_t state_size, uint32_t knot_points, bool TRAILING_SYNC = true>
__device__ void pcg(T *x, T *S, T *Pinv, T *b, T *s_mem,
                    uint32_t max_iters, T rel_tol, T abs_tol, uint32_t *iters)
{
    constexpr uint32_t VEC = (knot_points + 2) * state_size;

    T *s_Ap  = s_mem;
    T *s_x   = s_Ap + VEC;
    T *s_r   = s_x  + VEC;
    T *s_z   = s_r  + VEC;
    T *s_p   = s_z  + VEC;
    T *s_scr = s_p  + VEC;            // warp-dot scratch: ceil(blockDim/32) elems
    __shared__ T s_rho, s_rho_new, s_alpha, s_beta, s_rho_init;

    uint32_t rank = flat_rank();

    set_const<T, 5 * VEC, /*TRAILING_SYNC=*/false>(static_cast<T>(0), s_mem);   // zero the 5 vectors incl. pads
    __syncthreads();

    copy<T, VEC, /*TRAILING_SYNC=*/false>(x, s_x);      // s_x = x (initial guess)
    __syncthreads();

    bdmv<T, knot_points, state_size, /*TRAILING_SYNC=*/false>(s_r, S, s_x);             // r = S x
    __syncthreads();
    axpby<T, VEC, /*TRAILING_SYNC=*/false>(static_cast<T>(1), b, static_cast<T>(-1), s_r, s_r); // r = b - S x
    __syncthreads();

    bdmv<T, knot_points, state_size, /*TRAILING_SYNC=*/false>(s_z, s_p, Pinv, s_r);     // z = p = Pinv r
    __syncthreads();

    dot_fast<T, VEC, /*TRAILING_SYNC=*/false>(s_r, s_z, &s_rho, s_scr); // rho = rᵀ z
    __syncthreads();

    T arho = (s_rho < static_cast<T>(0)) ? -s_rho : s_rho;
    if (arho < abs_tol) {
        if (rank == 0) *iters = 0;
        copy<T, VEC, /*TRAILING_SYNC=*/false>(s_x, x);
        if constexpr (TRAILING_SYNC) __syncthreads();
        return;
    }
    __syncthreads();  // scalar-bank reads above complete before rank 0 writes s_rho_init
    if (rank == 0) s_rho_init = arho;
    __syncthreads();

    uint32_t it = 0;
    for (uint32_t i = 0; i < max_iters; i++) {
        it = i + 1;

        bdmv<T, knot_points, state_size, /*TRAILING_SYNC=*/false>(s_Ap, S, s_p);        // Ap = S p
        __syncthreads();

        dot_fast<T, VEC, /*TRAILING_SYNC=*/false>(s_p, s_Ap, &s_alpha, s_scr); // pᵀ Ap
        __syncthreads();
        if (rank == 0) s_alpha = s_rho / s_alpha;                      // alpha
        __syncthreads();

        axpy<T, VEC, /*TRAILING_SYNC=*/false>(s_alpha, s_p, s_x);    // x += alpha p
        axpy<T, VEC, /*TRAILING_SYNC=*/false>(-s_alpha, s_Ap, s_r);  // r -= alpha Ap
        __syncthreads();

        bdmv<T, knot_points, state_size, /*TRAILING_SYNC=*/false>(s_z, Pinv, s_r);     // z = Pinv r
        __syncthreads();

        dot_fast<T, VEC, /*TRAILING_SYNC=*/false>(s_r, s_z, &s_rho_new, s_scr); // rho_new = rᵀ z
        __syncthreads();

        T arho_new = (s_rho_new < static_cast<T>(0)) ? -s_rho_new : s_rho_new;
        if (arho_new < abs_tol + rel_tol * s_rho_init) break;
        __syncthreads();  // scalar-bank reads above complete before rank 0 rewrites s_beta/s_rho

        if (rank == 0) { s_beta = s_rho_new / s_rho; s_rho = s_rho_new; }
        __syncthreads();

        axpby<T, VEC, /*TRAILING_SYNC=*/false>(static_cast<T>(1), s_z, s_beta, s_p, s_p); // p = z + beta p
        __syncthreads();
    }

    if (rank == 0) *iters = it;
    copy<T, VEC, /*TRAILING_SYNC=*/false>(s_x, x);                     // write solution back
    if constexpr (TRAILING_SYNC) __syncthreads();
}

/// Per-problem outcome for the positive-definite convention of pcg_checked.
enum class pcg_status : uint32_t {
    converged, max_iters, nonpositive_preconditioner, nonpositive_curvature, nonfinite
};

struct pcg_result {
    pcg_status status;
    uint32_t iterations;  ///< Number of finite x/r updates committed.
};

/**
 * @brief Checked block PCG for SPD S and Pinv; returns the same result in every lane.
 *
 * Layout, padding, dynamic allocation (pcg_scratch_bytes) and reduction order
 * match pcg. Tolerances must be nonnegative. For positive rho = rᵀPinv r,
 * use rho < abs_tol at entry and rho < abs_tol + rel_tol*rho_initial thereafter.
 * Exactly zero recursive residual also succeeds, even at zero tolerance.
 * Otherwise nonpositive rho or pᵀSp is breakdown, not convergence. Nonfinite
 * recurrence values are errors. This is not a true-residual or SPD certificate.
 *
 * x receives the last committed iterate (the input guess if iterations == 0).
 * A finite x/r update counts even when its subsequent preconditioner check
 * fails. A nonfinite candidate update is discarded. The final allowed update
 * is checked for convergence before reporting max_iters.
 */
template <typename T, uint32_t state_size, uint32_t knot_points, bool TRAILING_SYNC = true>
__device__ pcg_result pcg_checked(T *x, const T *S, const T *Pinv, const T *b, T *s_mem,
                                  uint32_t max_iters, T rel_tol, T abs_tol)
{
    constexpr uint32_t V = (knot_points + 2) * state_size;
    constexpr uint32_t active = knot_points * state_size;
    T *Ap = s_mem, *sx = Ap + V, *r = sx + V, *z = r + V, *p = z + V, *scratch = p + V;
    __shared__ T dot_value;
    const uint32_t rank = flat_rank(), stride = flat_size();
    set_const<T, 5 * V>(T(0), s_mem);
    copy<T, V>(x, sx);
    bdmv<T, knot_points, state_size>(r, S, sx);
    for (uint32_t j = state_size + rank; j < state_size + active; j += stride)
        r[j] = b[j] - r[j];  // pad slots are not equations; r pads stay zero
    __syncthreads();

    uint32_t count = 0;
    pcg_status status = pcg_status::nonfinite;
    T initial = 0, previous = 0;
    while (isfinite(abs_tol) && isfinite(rel_tol)) {
        bdmv<T, knot_points, state_size>(z, Pinv, r);
        dot_fast<T, V>(r, z, &dot_value, scratch);
        const T rho = dot_value;
        if (!isfinite(rho)) break;
        if (rho <= 0) {
            // Do not square r: even a representably nonzero r can have rᵀr == 0.
            bool nonzero = false;
            for (uint32_t j = rank; j < V; j += stride) nonzero |= r[j] != 0;
            status = __syncthreads_or(nonzero) ? pcg_status::nonpositive_preconditioner
                                                : pcg_status::converged;
            break;
        }
        if (count == 0) initial = rho;
        const T tol = count == 0 ? abs_tol : abs_tol + rel_tol * initial;
        if (!isfinite(tol)) break;
        if (rho < tol) { status = pcg_status::converged; break; }
        if (count == max_iters) { status = pcg_status::max_iters; break; }

        if (count == 0) {
            copy<T, V>(z, p);
        } else {
            const T beta = rho / previous;
            if (!isfinite(beta)) break;
            axpby<T, V>(T(1), z, beta, p, p);
        }
        bdmv<T, knot_points, state_size>(Ap, S, p);
        dot_fast<T, V>(p, Ap, &dot_value, scratch);
        const T curvature = dot_value;
        if (!isfinite(curvature)) break;
        if (curvature <= 0) { status = pcg_status::nonpositive_curvature; break; }
        const T alpha = rho / curvature;
        if (!isfinite(alpha)) break;
        // z is dead until the next preconditioner application: stage x there
        // so even a late vector overflow cannot partially overwrite the answer.
        bool bad = false;
        for (uint32_t j = state_size + rank; j < state_size + active; j += stride) {
            z[j] = alpha * p[j] + sx[j];
            r[j] = -alpha * Ap[j] + r[j];
            bad |= !isfinite(z[j]) || !isfinite(r[j]);
        }
        if (__syncthreads_or(bad)) break;
        copy<T, active>(z + state_size, sx + state_size);  // never stage x pads in z
        previous = rho;
        ++count;
    }
    copy<T, V, TRAILING_SYNC>(sx, x);
    return {status, count};
}
