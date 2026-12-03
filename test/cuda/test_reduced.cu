// test_reduced.cu — dispatch glass::gemm_reduced (block / warp / cgrps) and
// print C. Validates the contraction-parallel engine vs the serial gemm
// oracle and across thread counts.
//
// Standard BLAS convention: C is M×N, contraction K; op(A) is M×K (TRANSPOSE_A ⇒
// A stored K×M), op(B) is K×N (TRANSPOSE_B ⇒ B stored N×K).
//
// Usage:
//   ./test_reduced [--f64] <surface> <THREADS> <M> <N> <K> <TRANSPOSE_A> <TRANSPOSE_B>
//                  <alpha> <beta> <A.bin> <B.bin> <C.bin>
//     --f64   : run in double (operand files stay float32; alpha/beta parsed as T)
//     surface : block | warp | cgrps
//     THREADS : block thread count (launched as <<<1, THREADS>>>)
//     M,N,K   : C is M×N, contraction K (lanes split K — long K exercises the
//               multi-iteration lane loop + the sub-warp register fallback)
//
// Prints C (M * N) on one line.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"   // pulls glass.cuh (block+warp) + glass::cgrps

enum { SURF_BLOCK = 0, SURF_WARP = 1, SURF_CGRPS = 2 };

// has_beta selects the overload at runtime: true -> 4-arg (reads C, C = a*AB +
// beta*C); false -> 3-arg (overwrites C, never reads it). The python harness
// passes has_beta = (beta != 0) so beta=0 genuinely exercises the skip-C path.
template <typename T, int SURF, uint32_t M, uint32_t N, uint32_t K, bool TA, bool TB>
__global__ void k_reduced(T alpha, T* A, T* B, T beta, T* C, bool has_beta) {
    if (SURF == SURF_BLOCK) {
        if (has_beta) glass::block::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, beta, C);
        else          glass::block::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, C);
    } else if (SURF == SURF_WARP) {
        if (has_beta) glass::warp::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, beta, C);
        else          glass::warp::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, C);
    } else {
        if (has_beta) glass::cgrps::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, beta, C);
        else          glass::cgrps::gemm_reduced<T, M, N, K, TA, TB>(alpha, A, B, C);
    }
}

template <typename T, uint32_t M, uint32_t N, uint32_t K, bool TA, bool TB>
static void launch(int surf, int threads, T alpha, T* dA, T* dB, T beta, T* dC, bool hb) {
    if      (surf == SURF_BLOCK) k_reduced<T, SURF_BLOCK, M, N, K, TA, TB><<<1, threads>>>(alpha, dA, dB, beta, dC, hb);
    else if (surf == SURF_WARP)  k_reduced<T, SURF_WARP,  M, N, K, TA, TB><<<1, threads>>>(alpha, dA, dB, beta, dC, hb);
    else                         k_reduced<T, SURF_CGRPS, M, N, K, TA, TB><<<1, threads>>>(alpha, dA, dB, beta, dC, hb);
}

template <typename T, uint32_t M, uint32_t N, uint32_t K>
static bool launch_flags(int surf, int threads, bool ta, bool tb,
                         T alpha, T* dA, T* dB, T beta, T* dC, bool hb) {
    if (!ta && !tb)      launch<T, M, N, K, false, false>(surf, threads, alpha, dA, dB, beta, dC, hb);
    else if (!ta && tb)  launch<T, M, N, K, false, true >(surf, threads, alpha, dA, dB, beta, dC, hb);
    else if (ta && !tb)  launch<T, M, N, K, true,  false>(surf, threads, alpha, dA, dB, beta, dC, hb);
    else                 launch<T, M, N, K, true,  true >(surf, threads, alpha, dA, dB, beta, dC, hb);
    return true;
}

// Compile-time shapes the runner understands. Includes consumer dims (14/7/21),
// partial-warp output counts, and CONTRACTION lengths spanning the 32 boundary
// (K = 33, 64) to exercise the multi-iteration lane loop + register fallback.
#define SHAPES(_) \
    _(1,1,1)   _(3,5,4)   _(5,3,6)   _(7,2,9)   _(8,8,8) \
    _(14,14,14) _(21,21,21) _(14,7,21) _(21,21,14) _(7,7,14) \
    _(2,2,33)  _(4,4,64)

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 13) {
        fprintf(stderr,
            "Usage: %s <block|warp|cgrps> <THREADS> <M> <N> <K> <TRANSPOSE_A> "
            "<TRANSPOSE_B> <alpha> <beta> <A.bin> <B.bin> <C.bin>\n", argv[0]);
        return 1;
    }
    const char* surf_s = argv[1];
    int surf = (strcmp(surf_s, "warp") == 0) ? SURF_WARP
             : (strcmp(surf_s, "cgrps") == 0) ? SURF_CGRPS : SURF_BLOCK;
    int threads  = atoi(argv[2]);
    uint32_t M   = (uint32_t)atoi(argv[3]);
    uint32_t N   = (uint32_t)atoi(argv[4]);
    uint32_t K   = (uint32_t)atoi(argv[5]);
    bool ta      = atoi(argv[6]) != 0;
    bool tb      = atoi(argv[7]) != 0;
    T alpha  = (T)atof(argv[8]);
    T beta   = (T)atof(argv[9]);

    T* dA = read_device_vec_as<T>(argv[10], M * K);   // op(A) is M×K
    T* dB = read_device_vec_as<T>(argv[11], K * N);   // op(B) is K×N
    T* dC = read_device_vec_as<T>(argv[12], M * N);

    bool has_beta = (beta != T(0));
    bool ok = false;
    #define DISPATCH(MM,NN,KK) \
        if (!ok && M==MM && N==NN && K==KK) \
            ok = launch_flags<T,MM,NN,KK>(surf, threads, ta, tb, alpha, dA, dB, beta, dC, has_beta);
    SHAPES(DISPATCH)
    #undef DISPATCH

    if (!ok) { fprintf(stderr, "unsupported shape %u %u %u\n", M, N, K); return 1; }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "kernel error: %s\n", cudaGetErrorString(err)); return 1; }
    print_device_vec_as<T>(dC, M * N);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
