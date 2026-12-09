// 01_axpy_simt.cu — basic L1 op (AXPY, runtime size), pure SIMT (no MathDx).
//
// Build (from this examples/ dir):
//   nvcc -std=c++17 -arch=sm_75 -I.. 01_axpy_simt.cu -o axpy && ./axpy
//
// Computes y = alpha*x + y for a length-n vector inside a single block.

#include "glass.cuh"
#include <cstdio>
#include <cuda_runtime.h>

// Stop with a message if a CUDA call fails.
#define CUDA_OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

__global__ void axpy_kernel(float *x, float *y, int n) {
    // Runtime size: every thread in the block strides over the n elements.
    glass::block::axpy(static_cast<uint32_t>(n), 1.5f, x, y);   // y = 1.5*x + y
}

int main() {
    const int n = 8;
    float hx[n], hy[n];
    for (int i = 0; i < n; ++i) { hx[i] = static_cast<float>(i); hy[i] = 1.0f; }

    float *dx, *dy;
    CUDA_OK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_OK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_OK(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));

    // One block per independent data item (here: a single vector).
    axpy_kernel<<<1, 256>>>(dx, dy, n);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

    CUDA_OK(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));

    printf("y = 1.5*x + 1  ->");
    for (int i = 0; i < n; ++i) printf(" %.1f", hy[i]);   // expect 1.0 2.5 4.0 ...
    printf("\n");

    bool ok = true;
    for (int i = 0; i < n; ++i) ok = ok && (hy[i] == 1.5f * i + 1.0f);   // exact in float
    printf("%s\n", ok ? "OK" : "FAIL");

    cudaFree(dx); cudaFree(dy);
    return ok ? 0 : 1;
}
