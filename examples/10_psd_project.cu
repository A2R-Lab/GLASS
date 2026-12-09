// 10_psd_project.cu — make indefinite Hessians positive definite (glass::psd_project).
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 10_psd_project.cu -o psd && ./psd
//
// A Newton or SQP step needs a positive definite Hessian. psd_project replaces
// A = V diag(w) V^T by V diag(max(w, eps)) V^T in place, one block per matrix,
// with a fixed number of Jacobi sweeps so every block does the same work.
//
// Check: each test matrix is built on the host as Q diag(w) Q^T from a known
// orthogonal Q (a Householder reflector) and known eigenvalues, some negative,
// so the expected result Q diag(max(w, eps)) Q^T is known in closed form.

#include "glass.cuh"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int N = 6;          // Hessian dimension
constexpr int NPROB = 256;    // independent Hessians
constexpr float EPS = 1e-3f;  // eigenvalue floor

__global__ void psd_kernel(float *A) {
    extern __shared__ float s_mem[];
    glass::block::psd_project<float, N>(A + blockIdx.x * N * N, EPS, s_mem);
}

// A = Q diag(w) Q^T with Q = I - 2 u u^T / (u^T u), column-major.
static void build(const double *u, const double *w, float *A) {
    double uu = 0, Q[N][N];
    for (int i = 0; i < N; ++i) uu += u[i] * u[i];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) Q[i][j] = (i == j) - 2.0 * u[i] * u[j] / uu;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            double s = 0;
            for (int k = 0; k < N; ++k) s += Q[i][k] * w[k] * Q[j][k];
            A[i + j * N] = (float)s;
        }
}

int main() {
    static float hA[NPROB * N * N], ref[NPROB * N * N], out[NPROB * N * N];
    int negative = 0;
    for (int p = 0; p < NPROB; ++p) {
        double u[N], w[N], wc[N];
        for (int i = 0; i < N; ++i) {
            u[i]  = 0.3 + ((p * 7 + i * 13) % 17) / 10.0;
            w[i]  = ((p * 5 + i * 11) % 23) / 4.0 - 2.0;      // in [-2, 3.5]
            wc[i] = w[i] > EPS ? w[i] : EPS;
            negative += w[i] < 0;
        }
        build(u, w,  hA  + p * N * N);
        build(u, wc, ref + p * N * N);
    }

    float *dA;
    CUDA_OK(cudaMalloc(&dA, sizeof(hA)));
    CUDA_OK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    psd_kernel<<<NPROB, 64, glass::block::psd_project_scratch_bytes<float, N>()>>>(dA);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(out, dA, sizeof(out), cudaMemcpyDeviceToHost));

    float err = 0.f; int asym = 0;
    for (int p = 0; p < NPROB; ++p)
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                const int k = p * N * N + i + j * N;
                err = nan_max(err, fabsf(out[k] - ref[k]));
                asym += !(out[k] == out[p * N * N + j + i * N]);   // symmetric bit for bit
            }
    const bool ok = err < 1e-4f && asym == 0 && negative > 0;
    printf("%d Hessians, %d negative eigenvalues clipped to %.0e\n", NPROB, negative, EPS);
    printf("max |A - expected| = %.1e, asymmetric entries = %d  %s\n", err, asym, ok ? "OK" : "FAIL");

    cudaFree(dA);
    return ok ? 0 : 1;
}
