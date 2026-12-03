// test_factor_check.cu — exercise the CHECK flag on glass::potrf
// (block / warp / cgrps) and glass::ldlt (block, + inertia). Prints a scalar
// line then the factored matrix.
//
// Usage (a leading --f64 selects double; operand files stay float32):
//   cholchk <block|warp|cgrps> <THREADS> <N> <A.bin>   -> "<fail>\n<L (N*N)>"
//   ldltchk <THREADS> <N> <A.bin> [pivot]              -> "<fail> <npos> <nneg> <nzero>\n<LD (N*N)>"
//                                                         (+ "\n<piv (N ints)>" when pivot != 0)
//     [pivot] optional (default 0): 1 = Bunch-Kaufman pivoted factorization
//     (inertia then counts 2x2 blocks as one positive + one negative).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

template <typename T>
__global__ void k_cholchk_block(int n, T* A, int* fail) {
    extern __shared__ char s_raw[];
    T* s = reinterpret_cast<T*>(s_raw);
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) s[i] = A[i];
    __syncthreads();
    glass::block::potrf<T, true>((uint32_t)n, s, fail);
    __syncthreads();
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) A[i] = s[i];
}

template <typename T>
__global__ void k_cholchk_cgrps(int n, T* A, int* fail) {
    extern __shared__ char s_raw[];
    T* s = reinterpret_cast<T*>(s_raw);
    auto g = cooperative_groups::this_thread_block();
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) s[i] = A[i];
    __syncthreads();
    glass::cgrps::potrf<T, true>((uint32_t)n, s, g, fail);
    __syncthreads();
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) A[i] = s[i];
}

template <typename T, uint32_t N>
__global__ void k_cholchk_warp(T* A, int* fail) {
    extern __shared__ char s_raw[];
    T* s = reinterpret_cast<T*>(s_raw);
    for (uint32_t i = threadIdx.x; i < N*N; i += blockDim.x) s[i] = A[i];
    __syncthreads();
    glass::warp::potrf<T, N, true>(s, fail);   // launched with 32 threads
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < N*N; i += blockDim.x) A[i] = s[i];
}

template <typename T>
__global__ void k_ldltchk(int n, T* A, int* fail, int* inertia, int pivot, int32_t* piv) {
    extern __shared__ char s_raw[];
    T* s = reinterpret_cast<T*>(s_raw);
    T* sA = s; T* st = s + n*n;
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) sA[i] = A[i];
    __syncthreads();
    glass::block::ldlt<T, true>((uint32_t)n, sA, st, pivot != 0,
                             pivot != 0 ? piv : nullptr, fail, inertia);
    __syncthreads();
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) A[i] = sA[i];
}

#define WARP_NS(_) _(1) _(2) _(3) _(4) _(5) _(6) _(7) _(8) _(12) _(14)

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: <op> ...\n"); return 1; }
    const char* op = argv[1];

    if (strcmp(op, "ldltchk") == 0) {
        int th = atoi(argv[2]); int n = atoi(argv[3]);
        int pivot = (argc > 5) ? atoi(argv[5]) : 0;
        T* dA = read_device_vec_as<T>(argv[4], n*n);
        int *dFail, *dIn; cudaMalloc(&dFail, sizeof(int)); cudaMalloc(&dIn, 3*sizeof(int));
        int32_t* dPiv; cudaMalloc(&dPiv, n*sizeof(int32_t));
        int smem = (n*n + n + 1) * sizeof(T);
        k_ldltchk<T><<<1, th, smem>>>(n, dA, dFail, dIn, pivot, dPiv);
        cudaDeviceSynchronize();
        int fail, in[3];
        cudaMemcpy(&fail, dFail, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(in, dIn, 3*sizeof(int), cudaMemcpyDeviceToHost);
        printf("%d %d %d %d\n", fail, in[0], in[1], in[2]);
        print_device_vec_as<T>(dA, n*n);
        if (pivot) {   // recorded Bunch-Kaufman pivots (ints), for the reconstruction check
            int32_t* hp = (int32_t*)malloc(n*sizeof(int32_t));
            cudaMemcpy(hp, dPiv, n*sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; i++) printf(i < n-1 ? "%d " : "%d\n", hp[i]);
            free(hp);
        }
        return 0;
    }

    // cholchk
    int surf = (strcmp(argv[2], "block")==0) ? 0 : (strcmp(argv[2], "warp")==0) ? 1 : 2;
    int th = atoi(argv[3]); int n = atoi(argv[4]);
    T* dA = read_device_vec_as<T>(argv[5], n*n);
    int* dFail; cudaMalloc(&dFail, sizeof(int));
    int smem = n*n*sizeof(T);
    if (surf == 0)      k_cholchk_block<T><<<1, th, smem>>>(n, dA, dFail);
    else if (surf == 2) k_cholchk_cgrps<T><<<1, th, smem>>>(n, dA, dFail);
    else {
        bool ok = false;
        #define WCASE(NN) if (!ok && n==NN) { k_cholchk_warp<T, NN><<<1, 32, smem>>>(dA, dFail); ok=true; }
        WARP_NS(WCASE)
        #undef WCASE
        if (!ok) { fprintf(stderr, "warp N=%d not instantiated\n", n); return 1; }
    }
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "kernel err: %s\n", cudaGetErrorString(e)); return 1; }
    int fail; cudaMemcpy(&fail, dFail, sizeof(int), cudaMemcpyDeviceToHost);
    printf("%d\n", fail);
    print_device_vec_as<T>(dA, n*n);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
