// 13_gauss_newton_fit.cu — batched nonlinear least squares with glass::warp::gn_step.
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 13_gauss_newton_fit.cu -o gn && ./gn
//
// Each problem fits a sphere (center c, radius R) to M points: minimize
// sum_i (|p_i - c| - R)^2 over x = [c; R]. One warp owns one problem. Every
// iteration the lanes fill one row each of the Jacobian J and the residual r,
// then gn_step forms and solves (J^T J) dx = J^T r inside the warp and the
// estimate moves to x - dx. This is the loop of a Gauss-Newton IK or
// calibration solver with the model swapped for a small one.
//
// Check: the points lie exactly on a known sphere, so the fit must recover its
// center and radius, and the rank flag must stay 0.

#include "glass.cuh"
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int M = 12;         // points per problem (residual length)
constexpr int NX = 4;         // unknowns: center (3) and radius
constexpr int ITERS = 10;
constexpr int NPROB = 1024;

__global__ void fit_kernel(const float *pts, float *x, int *fail) {
    __shared__ float J[M * NX], r[M], dx[NX], A[NX * NX], est[NX];
    __shared__ int bad;
    const int p = blockIdx.x, lane = threadIdx.x;
    const float *P = pts + p * M * 3;
    if (lane < NX) est[lane] = x[p * NX + lane];          // initial guess
    if (lane == 0) bad = 0;
    __syncwarp();
    for (int it = 0; it < ITERS; ++it) {
        if (lane < M) {                                    // one row of J and r per lane
            const float d0 = P[3*lane] - est[0], d1 = P[3*lane + 1] - est[1], d2 = P[3*lane + 2] - est[2];
            const float d = sqrtf(d0*d0 + d1*d1 + d2*d2);
            r[lane] = d - est[3];
            J[lane + 0*M] = -d0 / d;  J[lane + 1*M] = -d1 / d;     // column-major M x NX
            J[lane + 2*M] = -d2 / d;  J[lane + 3*M] = -1.f;
        }
        __syncwarp();
        int step_fail = 0;
        glass::warp::gn_step<float, M, NX>(J, r, 0.f, dx, A, &step_fail);
        if (lane == 0 && step_fail) bad = 1;
        if (lane < NX) est[lane] -= dx[lane];
        __syncwarp();
    }
    if (lane < NX) x[p * NX + lane] = est[lane];
    if (lane == 0) fail[p] = bad;
}

int main() {
    static float pts[NPROB * M * 3], x[NPROB * NX], truth[NPROB * NX];
    static int fail[NPROB];
    for (int p = 0; p < NPROB; ++p) {
        float *t = truth + p * NX;
        t[0] = 0.1f * (p % 7) - 0.3f;  t[1] = 0.05f * (p % 11);  t[2] = 0.2f - 0.04f * (p % 5);
        t[3] = 0.5f + 0.02f * (p % 13);
        for (int i = 0; i < M; ++i) {                      // points spread over the sphere
            const double th = 0.4 + 2.3 * i / M + 0.01 * (p % 3), ph = 0.9 * i + 0.3 * (p % 4);
            pts[(p * M + i) * 3 + 0] = t[0] + t[3] * (float)(sin(th) * cos(ph));
            pts[(p * M + i) * 3 + 1] = t[1] + t[3] * (float)(sin(th) * sin(ph));
            pts[(p * M + i) * 3 + 2] = t[2] + t[3] * (float)cos(th);
        }
        for (int k = 0; k < 3; ++k) x[p * NX + k] = t[k] + 0.15f;   // start off the answer
        x[p * NX + 3] = t[3] * 1.4f;
    }

    float *dpts, *dx; int *dfail;
    CUDA_OK(cudaMalloc(&dpts, sizeof(pts)));  CUDA_OK(cudaMalloc(&dx, sizeof(x)));
    CUDA_OK(cudaMalloc(&dfail, sizeof(fail)));
    CUDA_OK(cudaMemcpy(dpts, pts, sizeof(pts), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dfail, 0xFF, sizeof(fail)));
    fit_kernel<<<NPROB, 32>>>(dpts, dx, dfail);            // one warp per problem
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(x, dx, sizeof(x), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(fail, dfail, sizeof(fail), cudaMemcpyDeviceToHost));

    float err = 0.f; int flagged = 0;
    for (int p = 0; p < NPROB; ++p) {
        flagged += fail[p] != 0;
        for (int k = 0; k < NX; ++k) err = nan_max(err, fabsf(x[p * NX + k] - truth[p * NX + k]));
    }
    const bool ok = err < 1e-4f && flagged == 0;
    printf("%d sphere fits, %d Gauss-Newton steps each: max parameter error = %.1e, flagged = %d  %s\n",
           NPROB, ITERS, err, flagged, ok ? "OK" : "FAIL");

    cudaFree(dpts); cudaFree(dx); cudaFree(dfail);
    return ok ? 0 : 1;
}
