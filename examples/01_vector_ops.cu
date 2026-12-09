// 01_vector_ops.cu — vector operations inside one block: axpy, the two
// reductions, and the 2-norm at block and warp scope.
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 01_vector_ops.cu -o reductions && ./reductions
//
//   axpy(a, x, y):  y = a x + y        (runtime length: every thread strides over n)
//   reduce(x):      x[0] = sum(x)      (in place, destructive)
//   nrm2(x)      =  sqrt(sum(x^2))     NumPy: np.linalg.norm(x); Eigen: x.norm()
//
// The `_fast` suffix names the warp-shuffle reduction, which needs one scratch
// slot per warp (size it with `reduce_fast_scratch_bytes<T>(blockDim)`).
// `glass::warp::nrm2` is the warp-scope form and returns its value in a register.

#include "glass.cuh"
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "example_checks.h"

static constexpr int N = 8;

__global__ void k_axpy(float *x, float *y, int n) {
    glass::block::axpy(static_cast<uint32_t>(n), 1.5f, x, y);     // y = 1.5 x + y
}
__global__ void k_reduce(float *x, int n) {
    glass::block::reduce(static_cast<uint32_t>(n), x);           // x[0] = sum(x)
}
__global__ void k_reduce_fast(float *x, int n) {
    extern __shared__ float scratch[];                            // one float per warp
    glass::block::reduce_fast(static_cast<uint32_t>(n), x, scratch);
}
__global__ void k_nrm2_block(float* x, float* scratch) {
    // nrm2_fast<T, N> — compile-time length, warp-reduced, DESTRUCTIVE (x[0] gets the result).
    glass::block::nrm2_fast<float, N>(x, scratch);
}
__global__ void k_nrm2_warp(uint32_t n, const float* x, float* out) {
    float r = glass::warp::nrm2<float>(n, x);   // value-returning, non-destructive
    if ((threadIdx.x & 31) == 0) *out = r;
}

int main() {
    float hx[N];
    for (int i = 0; i < N; ++i) hx[i] = static_cast<float>(i + 1);   // sum = 36
    float xn[N]; for (int i = 0; i < N; i++) xn[i] = 0.5f*i - 1.3f;
    double s = 0; for (int i = 0; i < N; i++) s += (double)xn[i]*xn[i];
    const float nrm_expected = (float)sqrt(s);

    float *dx, *dout, *dscr;
    CUDA_OK(cudaMalloc(&dx, N * sizeof(float)));
    CUDA_OK(cudaMalloc(&dout, sizeof(float)));
    CUDA_OK(cudaMalloc(&dscr, 8 * sizeof(float)));
    int bad = 0;
    float out;

    // axpy: y = 1.5 x + 1 with x = 1..8, exact in float
    float *dy, hy[N];
    for (int i = 0; i < N; ++i) hy[i] = 1.0f;
    CUDA_OK(cudaMalloc(&dy, N * sizeof(float)));
    CUDA_OK(cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dy, hy, sizeof(hy), cudaMemcpyHostToDevice));
    k_axpy<<<1, 256>>>(dx, dy, N); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(hy, dy, sizeof(hy), cudaMemcpyDeviceToHost));
    printf("  axpy         y[0] = %.1f, y[7] = %.1f (expect 2.5, 13.0)\n", hy[0], hy[7]);
    for (int i = 0; i < N; ++i) bad += !(hy[i] == 1.5f * hx[i] + 1.0f);

    CUDA_OK(cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice));
    k_reduce<<<1, 256>>>(dx, N); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&out, dx, sizeof(float), cudaMemcpyDeviceToHost));
    printf("  reduce       sum(1..8) = %.0f (expect 36)\n", out);
    bad += (out != 36.f);

    CUDA_OK(cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice));
    const int threads = 256;
    size_t smem = glass::reduce_fast_scratch_bytes<float>(threads);
    k_reduce_fast<<<1, threads, smem>>>(dx, N); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&out, dx, sizeof(float), cudaMemcpyDeviceToHost));
    printf("  reduce_fast  sum(1..8) = %.0f (expect 36)\n", out);
    bad += (out != 36.f);

    float block_r, warp_r;
    CUDA_OK(cudaMemcpy(dx, xn, sizeof(xn), cudaMemcpyHostToDevice));
    k_nrm2_block<<<1, 64>>>(dx, dscr); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&block_r, dx, sizeof(float), cudaMemcpyDeviceToHost));   // result in x[0]
    CUDA_OK(cudaMemcpy(dx, xn, sizeof(xn), cudaMemcpyHostToDevice));            // restore (destructive)
    k_nrm2_warp<<<1, 32>>>(N, dx, dout); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(&warp_r, dout, sizeof(float), cudaMemcpyDeviceToHost));
    printf("  nrm2 block=%.6f  warp=%.6f  expected=%.6f\n", block_r, warp_r, nrm_expected);
    bad += !(fabsf(block_r - nrm_expected) < 1e-5) + !(fabsf(warp_r - nrm_expected) < 1e-5);

    cudaFree(dx); cudaFree(dy); cudaFree(dout); cudaFree(dscr);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
