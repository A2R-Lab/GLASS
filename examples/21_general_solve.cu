// 21_general_solve.cu — solve general (non-symmetric) systems with pivoted LU (glass::gesv).
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 21_general_solve.cu -o gesv && ./gesv
//
// posv needs a symmetric positive definite matrix and ldlt a symmetric one.
// gesv only needs the matrix to be invertible: it factors with partial
// pivoting, so a zero on the diagonal is not a problem. Every matrix here has
// a zero leading entry, which an unpivoted factorization cannot handle.
// One block per system; A is overwritten by its LU factors and b by x.
//
// Check: the residual ||A x - b||_inf against the original A and b, and the
// CHECK flag, which must stay 0 for these invertible systems.

#include "glass.cuh"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int N = 5;          // system size
constexpr int NPROB = 512;    // independent systems

__global__ void gesv_kernel(float *A, uint32_t *piv, float *b, int *fail) {
    const int p = blockIdx.x;
    glass::block::gesv<float, N, 1, /*CHECK=*/true>(A + p * N * N, piv + p * N, b + p * N, fail + p);
}

int main() {
    static float hA[NPROB * N * N], hb[NPROB * N], hx[NPROB * N];
    static int hfail[NPROB];
    for (int p = 0; p < NPROB; ++p) {
        float *A = hA + p * N * N;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)   // non-symmetric, diagonally dominant after a row swap
                A[i + j * N] = ((p + 3 * i + 5 * j) % 7) / 7.f - 0.4f + (i == (j + 1) % N ? 4.f : 0.f);
        A[0] = 0.f;                       // zero leading pivot
        for (int i = 0; i < N; ++i) hb[p * N + i] = 1.f + 0.25f * ((p + i) % 5);
    }

    float *dA, *db; uint32_t *dpiv; int *dfail;
    CUDA_OK(cudaMalloc(&dA, sizeof(hA)));   CUDA_OK(cudaMalloc(&db, sizeof(hb)));
    CUDA_OK(cudaMalloc(&dpiv, NPROB * N * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&dfail, sizeof(hfail)));
    CUDA_OK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(db, hb, sizeof(hb), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dfail, 0xFF, sizeof(hfail)));   // gesv must write 0 itself
    gesv_kernel<<<NPROB, 64>>>(dA, dpiv, db, dfail);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(hx, db, sizeof(hx), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hfail, dfail, sizeof(hfail), cudaMemcpyDeviceToHost));

    float res = 0.f; int flagged = 0;
    for (int p = 0; p < NPROB; ++p) {
        flagged += hfail[p] != 0;
        for (int i = 0; i < N; ++i) {
            double r = -(double)hb[p * N + i];
            for (int j = 0; j < N; ++j) r += (double)hA[p * N * N + i + j * N] * (double)hx[p * N + j];
            res = nan_max(res, (float)fabs(r));
        }
    }
    const bool ok = res < 1e-4f && flagged == 0;
    printf("%d systems with a zero leading pivot: max ||A x - b||_inf = %.1e, flagged = %d  %s\n",
           NPROB, res, flagged, ok ? "OK" : "FAIL");

    cudaFree(dA); cudaFree(db); cudaFree(dpiv); cudaFree(dfail);
    return ok ? 0 : 1;
}
