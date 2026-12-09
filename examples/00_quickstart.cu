// 00_quickstart.cu — a complete first program: batched 4x4 matrix products.
//
// Build and run (from this examples/ dir; set -arch to your GPU):
//   nvcc -std=c++17 -arch=sm_75 -I.. 00_quickstart.cu -o quickstart && ./quickstart
//
// Each problem is C = A*B on column-major 4x4 matrices. The program solves the
// batch twice, once with one CUDA block per problem and once with one warp per
// problem, and checks both against a host reference. It exits non-zero on a
// mismatch.

#include "glass.cuh"
#include <cstdio>
#include <cuda_runtime.h>

// Stop with a message if a CUDA call fails.
#define CUDA_OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

constexpr int N = 4;          // matrices are N x N
constexpr int NPROB = 1000;   // independent problems

// Block scope: every thread of the block cooperates on one problem.
__global__ void block_kernel(const float *A, const float *B, float *C) {
    const int p = blockIdx.x;                       // one block per problem
    glass::block::gemm<float, N, N, N>(1.f, A + p*N*N, B + p*N*N, 0.f, C + p*N*N);
}

// Warp scope: one full 32-lane warp owns one problem. Here each block is one
// warp; examples/13_thread_pack.cu and 08_backend_picker.cu show denser packing.
__global__ void warp_kernel(const float *A, const float *B, float *C) {
    const int p = blockIdx.x;                       // one 32-thread block = one warp
    glass::warp::gemm<float, N, N, N>(1.f, A + p*N*N, B + p*N*N, 0.f, C + p*N*N);
}

int main() {
    const int len = NPROB * N * N;
    float *hA = new float[len], *hB = new float[len], *hC = new float[len], *ref = new float[len];
    for (int i = 0; i < len; ++i) {
        hA[i] = static_cast<float>((i * 7) % 11) - 5.f;
        hB[i] = static_cast<float>((i * 3) % 13) - 6.f;
    }
    // Host reference, column-major: C(i,j) = sum_k A(i,k) * B(k,j).
    for (int p = 0; p < NPROB; ++p)
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                float s = 0.f;
                for (int k = 0; k < N; ++k) s += hA[p*N*N + i + k*N] * hB[p*N*N + k + j*N];
                ref[p*N*N + i + j*N] = s;
            }

    float *dA, *dB, *dC;
    CUDA_OK(cudaMalloc(&dA, len * sizeof(float)));
    CUDA_OK(cudaMalloc(&dB, len * sizeof(float)));
    CUDA_OK(cudaMalloc(&dC, len * sizeof(float)));
    CUDA_OK(cudaMemcpy(dA, hA, len * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dB, hB, len * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    for (int scope = 0; scope < 2; ++scope) {
        CUDA_OK(cudaMemset(dC, 0, len * sizeof(float)));
        if (scope == 0) block_kernel<<<NPROB, 64>>>(dA, dB, dC);   // any thread count is legal
        else            warp_kernel<<<NPROB, 32>>>(dA, dB, dC);    // exactly one warp
        CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(hC, dC, len * sizeof(float), cudaMemcpyDeviceToHost));

        // The inputs are small integers, so every product and sum is exact in
        // float and the result must equal the reference element for element.
        int wrong = 0;
        for (int i = 0; i < len; ++i) wrong += !(hC[i] == ref[i]);
        const bool pass = wrong == 0;
        printf("%s scope: %d problems, %d wrong entries  %s\n",
               scope == 0 ? "block" : "warp ", NPROB, wrong, pass ? "OK" : "FAIL");
        ok = ok && pass;
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    delete[] hA; delete[] hB; delete[] hC; delete[] ref;
    return ok ? 0 : 1;
}
