// test_syrk.cu — dispatch glass::syrk / glass::syr2k and print C.
//
// Usage:
//   ./test_syrk [--f64] <op> <THREADS> <n> <k> <FILL> <TRANSPOSE> <ROW_MAJOR> <alpha> <beta> <A.bin> [<B.bin>] <C.bin>
//     --f64     : run in double (operand files stay float32; alpha/beta parsed as T)
//     op        : syrk | syr2k | syrk_warp | syr2k_warp (warp: n x k in {4x6, 6x4, 7x6})
//     THREADS   : block thread count (launched as <<<1, THREADS>>>)
//     FILL      : 0=Lower 1=Upper 2=Full
//     TRANSPOSE     : 0 | 1
//     ROW_MAJOR : 0 | 1
//   syrk  : A is n*k (TRANSPOSE=0) or k*n (TRANSPOSE=1); C is n*n. files: A C
//   syr2k : same shapes for A and B; C is n*n.       files: A B C
//
// Prints C (n*n) on one line.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

// ─── syrk kernel (runtime n,k; flags as template params) ─────────────────────
template <typename T, glass::block::FillMode FILL, bool TRANSPOSE, bool ROW_MAJOR>
__global__ void k_syrk(uint32_t n, uint32_t k, T alpha, T* A, T beta, T* C) {
    glass::block::syrk<T, FILL, TRANSPOSE, ROW_MAJOR>(n, k, alpha, A, beta, C);
}

template <typename T, glass::block::FillMode FILL, bool TRANSPOSE, bool ROW_MAJOR>
__global__ void k_syr2k(uint32_t n, uint32_t k, T alpha, T* A, T* B, T beta, T* C) {
    glass::block::syr2k<T, FILL, TRANSPOSE, ROW_MAJOR>(n, k, alpha, A, B, beta, C);
}

// ─── warp forms (compile-time N,K; one 32-lane warp) ─────────────────────────
template <typename T, uint32_t N, uint32_t K, glass::block::FillMode FILL, bool TRANSPOSE, bool ROW_MAJOR>
__global__ void k_syrk_warp(T alpha, T* A, T beta, T* C) {
    glass::warp::syrk<T, N, K, FILL, TRANSPOSE, ROW_MAJOR>(alpha, A, beta, C);
}
template <typename T, uint32_t N, uint32_t K, glass::block::FillMode FILL, bool TRANSPOSE, bool ROW_MAJOR>
__global__ void k_syr2k_warp(T alpha, T* A, T* B, T beta, T* C) {
    glass::warp::syr2k<T, N, K, FILL, TRANSPOSE, ROW_MAJOR>(alpha, A, B, beta, C);
}

// ─── flag dispatch: select template instantiation from runtime ints ──────────
static glass::block::FillMode fill_of(int f) {
    return (f == 0) ? glass::block::FillMode::Lower : (f == 1) ? glass::block::FillMode::Upper : glass::block::FillMode::Full;
}

#define SYRK_CASE(FE, TR, RM)                                                       \
    if (fill == FE && trans == (TR) && rowmajor == (RM)) {                         \
        k_syrk<T, FE, TR, RM><<<1, THREADS>>>(n, k, alpha, dA, beta, dC);             \
        dispatched = true;                                                         \
    }
#define SYR2K_CASE(FE, TR, RM)                                                      \
    if (fill == FE && trans == (TR) && rowmajor == (RM)) {                         \
        k_syr2k<T, FE, TR, RM><<<1, THREADS>>>(n, k, alpha, dA, dB, beta, dC);        \
        dispatched = true;                                                         \
    }

#define FOR_ALL_FLAGS(MACRO)                                                       \
    MACRO(glass::block::FillMode::Lower, false, false) MACRO(glass::block::FillMode::Lower, false, true)        \
    MACRO(glass::block::FillMode::Lower, true,  false) MACRO(glass::block::FillMode::Lower, true,  true)        \
    MACRO(glass::block::FillMode::Upper, false, false) MACRO(glass::block::FillMode::Upper, false, true)        \
    MACRO(glass::block::FillMode::Upper, true,  false) MACRO(glass::block::FillMode::Upper, true,  true)        \
    MACRO(glass::block::FillMode::Full,  false, false) MACRO(glass::block::FillMode::Full,  false, true)        \
    MACRO(glass::block::FillMode::Full,  true,  false) MACRO(glass::block::FillMode::Full,  true,  true)

// warp dispatch: compile-time (N,K) from a fixed set, always one 32-lane warp.
#define WSHAPES(KER, FE, TR, RM, ...)                                              \
    if      (n==4 && k==6) KER<T,4,6,FE,TR,RM><<<1,32>>>(__VA_ARGS__);               \
    else if (n==6 && k==4) KER<T,6,4,FE,TR,RM><<<1,32>>>(__VA_ARGS__);               \
    else if (n==7 && k==6) KER<T,7,6,FE,TR,RM><<<1,32>>>(__VA_ARGS__);               \
    else { fprintf(stderr,"warp shape n=%u k=%u unsupported (use 4x6,6x4,7x6)\n",n,k); return 1; }
#define SYRKW_CASE(FE, TR, RM)                                                      \
    if (fill==FE && trans==(TR) && rowmajor==(RM)) { WSHAPES(k_syrk_warp,FE,TR,RM,alpha,dA,beta,dC);  dispatched=true; }
#define SYR2KW_CASE(FE, TR, RM)                                                     \
    if (fill==FE && trans==(TR) && rowmajor==(RM)) { WSHAPES(k_syr2k_warp,FE,TR,RM,alpha,dA,dB,beta,dC); dispatched=true; }

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 11) {
        fprintf(stderr,
            "Usage: %s <syrk|syr2k> <THREADS> <n> <k> <FILL> <TRANSPOSE> <ROW_MAJOR> "
            "<alpha> <beta> <A.bin> [<B.bin>] <C.bin>\n", argv[0]);
        return 1;
    }
    const char* op = argv[1];
    int THREADS    = atoi(argv[2]);
    uint32_t n     = (uint32_t)atoi(argv[3]);
    uint32_t k     = (uint32_t)atoi(argv[4]);
    glass::block::FillMode fill  = fill_of(atoi(argv[5]));
    bool trans     = atoi(argv[6]) != 0;
    bool rowmajor  = atoi(argv[7]) != 0;
    T alpha    = (T)atof(argv[8]);
    T beta     = (T)atof(argv[9]);

    bool is2  = (strcmp(op, "syr2k") == 0 || strcmp(op, "syr2k_warp") == 0);
    bool warp = (strstr(op, "_warp") != nullptr);
    bool dispatched = false;

    if (!is2) {
        T* dA = read_device_vec_as<T>(argv[10], n * k);
        T* dC = read_device_vec_as<T>(argv[11], n * n);
        if (warp) { FOR_ALL_FLAGS(SYRKW_CASE) } else { FOR_ALL_FLAGS(SYRK_CASE) }
        if (!dispatched) { fprintf(stderr, "bad flags\n"); return 1; }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, n * n);
    } else {
        T* dA = read_device_vec_as<T>(argv[10], n * k);
        T* dB = read_device_vec_as<T>(argv[11], n * k);
        T* dC = read_device_vec_as<T>(argv[12], n * n);
        if (warp) { FOR_ALL_FLAGS(SYR2KW_CASE) } else { FOR_ALL_FLAGS(SYR2K_CASE) }
        if (!dispatched) { fprintf(stderr, "bad flags\n"); return 1; }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, n * n);
    }
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
