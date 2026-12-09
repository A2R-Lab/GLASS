// example_checks.h — result and status checks shared by the examples.
// This is not part of GLASS; the examples include it so that a failed CUDA
// call or a non-finite result makes the program exit non-zero.
#pragma once

#include <cstdio>
#include <cuda_runtime.h>

// Print the failing call and return 1 from the enclosing function.
#define CUDA_OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

// A maximum that keeps a NaN, so a non-finite result cannot pass a "< tol" check.
__host__ __device__ inline float nan_max(float a, float b) {
    if (a != a) return a;
    if (b != b) return b;
    return a > b ? a : b;
}
__host__ __device__ inline double nan_max(double a, double b) {
    if (a != a) return a;
    if (b != b) return b;
    return a > b ? a : b;
}
