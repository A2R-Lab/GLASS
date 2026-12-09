// 07_pcg_solve.cu — block-tridiagonal solves: iterative glass::pcg and direct
// glass::bdsv on the same system, pure SIMT.
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 07_pcg_solve.cu -o pcg && ./pcg
//
// Solves an SPD block-tridiagonal system S x = b in ONE CUDA block with
// preconditioned conjugate gradient, using a block-Jacobi preconditioner Pinv
// (inverse of each diagonal block). The matrix is stored as KP row-major
// [L | D | R] strips and the vectors use the padded (KP+2)*SS layout. The
// same strips and padded right-hand side then go to the direct block-Cholesky
// solver bdsv, which needs no preconditioner and overwrites both in place. See
// docs/source/user_guide/concepts/block_tridiagonal.rst.

#include "glass.cuh"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int SS  = 2;                 // state_size (block dimension)
constexpr int KP  = 3;                 // knot_points (number of block-rows)
constexpr int BRL = 3 * SS;            // columns per strip: [L|D|R]
constexpr int N   = SS * KP;           // unpadded system size
constexpr int VEC = (KP + 2) * SS;     // padded vector length

__global__ void pcg_kernel(float *x, float *S, float *Pinv, float *b,
                           unsigned max_iters, float rel_tol, float abs_tol,
                           unsigned *iters) {
    extern __shared__ float s_mem[];
    glass::block::pcg<float, SS, KP>(x, S, Pinv, b, s_mem,
                                     max_iters, rel_tol, abs_tol, iters);
}

// Direct solve on the same strips. bdsv takes <T, block-rows, block size>,
// the reverse of pcg's <T, block size, block-rows>. It factors S in place and
// overwrites the interior of the padded vector with x.
__global__ void bdsv_kernel(float *S, float *v) {
    extern __shared__ float s_mem[];
    glass::block::bdsv<float, KP, SS>(S, v, s_mem);
}

// Residual ||S x - b||_inf, read straight from the [L|D|R] strips: row r of
// block k multiplies the padded x starting at block k-1.
static float residual(const float *S, const float *x, const float *b) {
    float res = 0.f;
    for (int k = 0; k < KP; ++k)
        for (int r = 0; r < SS; ++r) {
            double acc = -(double)b[SS + k * SS + r];
            for (int c = 0; c < BRL; ++c)
                acc += (double)S[k * BRL * SS + r * BRL + c] * (double)x[k * SS + c];
            res = nan_max(res, (float)fabs(acc));
        }
    return res;
}

// Write a 2x2 block into strip k at column offset `coloff` (0=L, SS=D, 2SS=R).
static void put2x2(float *M, int k, int coloff,
                   float a, float b, float c, float d) {
    float *strip = M + k * BRL * SS;   // SS rows x BRL cols, row-major
    strip[0 * BRL + coloff + 0] = a; strip[0 * BRL + coloff + 1] = b;
    strip[1 * BRL + coloff + 0] = c; strip[1 * BRL + coloff + 1] = d;
}

int main() {
    // Diagonally-dominant SPD blocks: D = [[4,1],[1,4]], off-diagonals 0.1*I.
    float S[KP * BRL * SS]    = {0};
    float Pinv[KP * BRL * SS] = {0};
    for (int k = 0; k < KP; ++k) {
        put2x2(S, k, SS, 4, 1, 1, 4);                       // D
        if (k > 0)      put2x2(S, k, 0,      0.1f, 0, 0, 0.1f);   // L
        if (k < KP - 1) put2x2(S, k, 2 * SS, 0.1f, 0, 0, 0.1f);  // R
        // Block-Jacobi preconditioner: inv(D) = (1/15)[[4,-1],[-1,4]].
        put2x2(Pinv, k, SS, 4.f / 15, -1.f / 15, -1.f / 15, 4.f / 15);
    }

    // Padded RHS (b = 1 on the real entries, zeros in the pads) and zero guess.
    float b[VEC] = {0}, x[VEC] = {0};
    for (int i = 0; i < N; ++i) b[SS + i] = 1.0f;

    float *dS, *dPinv, *db, *dx; unsigned *diters;
    CUDA_OK(cudaMalloc(&dS, sizeof(S)));      CUDA_OK(cudaMalloc(&dPinv, sizeof(Pinv)));
    CUDA_OK(cudaMalloc(&db, sizeof(b)));      CUDA_OK(cudaMalloc(&dx, sizeof(x)));
    CUDA_OK(cudaMalloc(&diters, sizeof(unsigned)));
    CUDA_OK(cudaMemcpy(dS, S, sizeof(S), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dPinv, Pinv, sizeof(Pinv), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice));

    const int threads = 32;            // any count is legal; multiples of 32 are the fast path
    size_t smem = glass::block::pcg_scratch_bytes<float, SS, KP>(threads);
    pcg_kernel<<<1, threads, smem>>>(dx, dS, dPinv, db, 100, 1e-6f, 1e-12f, diters);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

    unsigned iters;
    CUDA_OK(cudaMemcpy(x, dx, sizeof(x), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&iters, diters, sizeof(unsigned), cudaMemcpyDeviceToHost));

    printf("PCG converged in %u iters; x =", iters);
    for (int i = 0; i < N; ++i) printf(" %.4f", x[SS + i]);   // strip the pads
    printf("\n");

    float res = residual(S, x, b);
    bool ok = res < 1e-5f;
    printf("PCG  residual ||S x - b||_inf = %.1e  %s\n", res, ok ? "OK" : "FAIL");

    // Direct solve. bdsv overwrites its inputs, so it gets fresh device copies.
    float *dS2, *dv; float xd[VEC];
    CUDA_OK(cudaMalloc(&dS2, sizeof(S))); CUDA_OK(cudaMalloc(&dv, sizeof(b)));
    CUDA_OK(cudaMemcpy(dS2, S, sizeof(S), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dv, b, sizeof(b), cudaMemcpyHostToDevice));
    bdsv_kernel<<<1, threads, glass::block::bdsv_scratch_bytes<float, SS>()>>>(dS2, dv);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(xd, dv, sizeof(xd), cudaMemcpyDeviceToHost));

    float res_d = residual(S, xd, b), gap = 0.f;
    for (int i = 0; i < N; ++i) gap = nan_max(gap, fabsf(xd[SS + i] - x[SS + i]));
    const bool ok_d = res_d < 1e-5f && gap < 1e-5f;
    printf("bdsv residual ||S x - b||_inf = %.1e, max |x_bdsv - x_pcg| = %.1e  %s\n",
           res_d, gap, ok_d ? "OK" : "FAIL");
    ok = ok && ok_d;

    cudaFree(dS2); cudaFree(dv);
    cudaFree(dS); cudaFree(dPinv); cudaFree(db); cudaFree(dx); cudaFree(diters);
    return ok ? 0 : 1;
}
