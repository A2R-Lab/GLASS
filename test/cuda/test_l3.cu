// test_l3.cu — dispatch L3 GLASS operations and print the results to stdout
// Usage: ./test_l3 [--f64] <op> <cg|simple> <m> [n] [k] [args...] [files...]
//
// A leading --f64 runs every op in double (default float). Operand files stay
// float32 and are widened exactly; float prints %.8g, double prints %.17g.
//
// Versions:
//   cg     — glass::cgrps:: (cooperative groups)
//   simple — glass::        (threadIdx, default)
//
// GEMM uses the standard BLAS convention: C is M×N, contraction K;
// op(A) is M×K (TRANSPOSE_A ⇒ A is K×M), op(B) is K×N (TRANSPOSE_B ⇒ B is N×K),
// ROW_MAJOR_C selects row-major output. The gemm_rt / gemm_ct ops below take the
// three layout flags as 0/1 ints so the Python side can sweep the full matrix.

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

// Read n float32 values from a .bin, round to int, upload to device int array.
static int* read_device_ivec(const char* path, int n) {
    float* h = read_host_vec(path, n);
    int* hi = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) hi[i] = (int)lroundf(h[i]);
    int* d; cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, hi, n * sizeof(int), cudaMemcpyHostToDevice);
    free(h); free(hi);
    return d;
}

// ─── gemm_batched_indexed kernel (DIM=4) ─────────────────────────────────────
template <typename T>
__global__ void k_indexed_bgemm_4(uint32_t pairs, int* a_idx, int* b_idx, int* c_idx,
                                   T* A, T* B, T* C) {
    glass::block::gemm_batched_indexed<T, 4>(pairs, a_idx, b_idx, c_idx, A, B, C);
}

// ─── gemm_batched_indexed: TRANSPOSE_A / TRANSPOSE_B / ATOMIC_C variants ──────
template <typename T>
__global__ void k_indexed_bgemm_4_ta(uint32_t pairs, int* a_idx, int* b_idx, int* c_idx,
                                      T* A, T* B, T* C) {
    glass::block::gemm_batched_indexed<T, 4, /*TA*/true, /*TB*/false, /*ATOMIC*/false>(
        pairs, a_idx, b_idx, c_idx, A, B, C);
}
template <typename T>
__global__ void k_indexed_bgemm_4_tb(uint32_t pairs, int* a_idx, int* b_idx, int* c_idx,
                                      T* A, T* B, T* C) {
    glass::block::gemm_batched_indexed<T, 4, /*TA*/false, /*TB*/true, /*ATOMIC*/false>(
        pairs, a_idx, b_idx, c_idx, A, B, C);
}
template <typename T>
__global__ void k_indexed_bgemm_4_atomic(uint32_t pairs, int* a_idx, int* b_idx, int* c_idx,
                                         T* A, T* B, T* C) {
    glass::block::gemm_batched_indexed<T, 4, /*TA*/false, /*TB*/false, /*ATOMIC*/true>(
        pairs, a_idx, b_idx, c_idx, A, B, C);
}
template <typename T>
__global__ void k_indexed_bgemm_4_ta_atomic(uint32_t pairs, int* a_idx, int* b_idx, int* c_idx,
                                            T* A, T* B, T* C) {
    glass::block::gemm_batched_indexed<T, 4, /*TA*/true, /*TB*/false, /*ATOMIC*/true>(
        pairs, a_idx, b_idx, c_idx, A, B, C);
}


// ─── dimm kernels (diag scale, left/right) ───────────────────────────────────
template <typename T>
__global__ void k_dimm(int m, int n, int right, T alpha, T* d, T* B, T* C) {
    if (right) glass::block::dimm<T, true >((uint32_t)m, (uint32_t)n, alpha, d, B, C);
    else       glass::block::dimm<T, false>((uint32_t)m, (uint32_t)n, alpha, d, B, C);
}

// ─── GEMM kernels (standard convention) ──────────────────────────────────────
// `nb` (no-beta): when 1, call the overload that overwrites C and never reads it
// (so a NaN-poisoned C must survive); when 0, the beta overload.
template <typename T, bool TA, bool TB, bool RMC>
__global__ void k_gemm_rt(int m, int n, int k, T alpha, T* A, T* B, T beta, T* C, int nb) {
    if (nb) glass::block::gemm<T, TA, TB, RMC>(m, n, k, alpha, A, B, C);
    else    glass::block::gemm<T, TA, TB, RMC>(m, n, k, alpha, A, B, beta, C);
}
template <typename T, bool TA, bool TB, bool RMC>
__global__ void k_gemm_rt_cg(int m, int n, int k, T alpha, T* A, T* B, T beta, T* C, int nb) {
    if (nb) glass::cgrps::gemm<T, TA, TB, RMC>(m, n, k, alpha, A, B, C);
    else    glass::cgrps::gemm<T, TA, TB, RMC>(m, n, k, alpha, A, B, beta, C);
}
// Compile-time-size (magic-multiply path).
template <typename T, int M, int N, int K, bool TA, bool TB, bool RMC>
__global__ void k_gemm_ct(T alpha, T* A, T* B, T beta, T* C, int nb) {
    if (nb) glass::block::gemm<T, M, N, K, TA, TB, RMC>(alpha, A, B, C);
    else    glass::block::gemm<T, M, N, K, TA, TB, RMC>(alpha, A, B, beta, C);
}
// Single-warp compile-time (run <<<1,32>>>).
template <typename T, int M, int N, int K, bool TA, bool TB, bool RMC>
__global__ void k_gemm_warp(T alpha, T* A, T* B, T beta, T* C, int nb) {
    if (nb) glass::warp::gemm<T, M, N, K, TA, TB, RMC>(alpha, A, B, C);
    else    glass::warp::gemm<T, M, N, K, TA, TB, RMC>(alpha, A, B, beta, C);
}

// Runtime flag dispatch (8 combos) for a launcher LAUNCH(TA,TB,RMC).
#define GEMM_FLAG_DISPATCH(ta, tb, rmc, LAUNCH)         \
    do {                                                \
        int _f = ((ta) << 2) | ((tb) << 1) | (rmc);     \
        switch (_f) {                                   \
            case 0: LAUNCH(false,false,false); break;   \
            case 1: LAUNCH(false,false,true ); break;   \
            case 2: LAUNCH(false,true ,false); break;   \
            case 3: LAUNCH(false,true ,true ); break;   \
            case 4: LAUNCH(true ,false,false); break;   \
            case 5: LAUNCH(true ,false,true ); break;   \
            case 6: LAUNCH(true ,true ,false); break;   \
            case 7: LAUNCH(true ,true ,true ); break;   \
        }                                               \
    } while (0)

// Compile-time shape table for gemm_ct / gemm_warp, selected by shape_id
// (deliberately includes non-square + all-distinct dims, plus M=1/N=1 edges).
static void ct_shape_dims(int id, int* M, int* N, int* K) {
    switch (id) {
        case 0: *M=1; *N=1; *K=1; break;
        case 1: *M=2; *N=3; *K=4; break;
        case 2: *M=4; *N=2; *K=3; break;
        case 3: *M=5; *N=7; *K=3; break;
        case 4: *M=8; *N=1; *K=5; break;
        case 5: *M=9; *N=4; *K=7; break;
        case 6: *M=7; *N=5; *K=6; break;
        default: *M=16; *N=16; *K=16; break;
    }
}

// Compile-time-size launcher: 8-way flag switch for a fixed (M,N,K).
template <typename T, int M, int N, int K>
static void launch_gemm_ct(bool warp, int th, int ta, int tb, int rmc, int nb,
                           T alpha, T* dA, T* dB, T beta, T* dC) {
    int f = (ta << 2) | (tb << 1) | rmc;
    #define _CT_DOIT(TA,TB,RMC)                                                          \
        do { if (warp) k_gemm_warp<T,M,N,K,TA,TB,RMC><<<1,32>>>(alpha,dA,dB,beta,dC,nb);   \
             else      k_gemm_ct<T,M,N,K,TA,TB,RMC><<<1,th>>>(alpha,dA,dB,beta,dC,nb); } while (0)
    switch (f) {
        case 0: _CT_DOIT(false,false,false); break;
        case 1: _CT_DOIT(false,false,true ); break;
        case 2: _CT_DOIT(false,true ,false); break;
        case 3: _CT_DOIT(false,true ,true ); break;
        case 4: _CT_DOIT(true ,false,false); break;
        case 5: _CT_DOIT(true ,false,true ); break;
        case 6: _CT_DOIT(true ,true ,false); break;
        case 7: _CT_DOIT(true ,true ,true ); break;
    }
    #undef _CT_DOIT
}

// ─── inv kernels ──────────────────────────────────────────────────────────────
template <typename T>
__global__ void k_inv_cg(int n, T* A, T* scratch) {
    glass::cgrps::inv(n, A, scratch);
}
template <typename T>
__global__ void k_inv_simple(int n, T* A, T* scratch) {
    glass::block::inv(n, A, scratch);
}
template <typename T>
__global__ void k_inv_dense(int n, T* A, T* Ainv, T* scr) { glass::block::inv_dense((uint32_t)n, A, Ainv, scr); }
template <typename T>
__global__ void k_inv_pivot_simple(int n, T* A, T* scratch) {
    glass::block::inv_pivoted(n, A, scratch);
}
template <typename T>
__global__ void k_inv2_simple(int dimA, int dimB, int maxd, T* A, T* B, T* scratch) {
    glass::block::inv(dimA, dimB, maxd, A, B, scratch);
}
template <typename T>
__global__ void k_inv3_simple(int dimA, int dimB, int dimC, int maxd, T* A, T* B, T* C, T* scratch) {
    glass::block::inv(dimA, dimB, dimC, maxd, A, B, C, scratch);
}

// ─── chol kernels ─────────────────────────────────────────────────────────────
template <typename T>
__global__ void k_chol_cg(int n, T* A) {
    glass::cgrps::potrf(n, A);
}
template <typename T>
__global__ void k_chol_simple(int n, T* A) {
    glass::block::potrf(n, A);
}

// ─── trsm kernels (multi-RHS, flagged) ────────────────────────────────────────
template <typename T>
__global__ void k_trsm_cg(int n, int nrhs, const T* A, T* B) {
    glass::cgrps::trsm(n, (uint32_t)nrhs, A, B);
}
template <typename T>
__global__ void k_trsm_cg_t(int n, int nrhs, const T* A, T* B) {
    // Transpose-flag instantiation: de-gates the 8 formerly-pinned cg skips.
    glass::cgrps::trsm<T, glass::block::FillMode::Lower, glass::block::Diag::NonUnit, true>(
        n, (uint32_t)nrhs, A, B);
}
template <typename T>
__global__ void k_trsm_simple(int n, int nrhs, const T* A, T* B) {
    glass::block::trsm<T>(n, nrhs, A, B);
}
template <typename T>
__global__ void k_trsm_simple_t(int n, int nrhs, const T* A, T* B) {
    glass::block::trsm<T, glass::block::FillMode::Lower, glass::block::Diag::NonUnit, true>(n, nrhs, A, B);
}
// warp multi-RHS trsm (compile-time N=7, NRHS=3), forward + transpose forms
template <typename T>
__global__ void k_trsm_warp_7_3(const T* A, T* B) {
    glass::warp::trsm<T, 7, 3>(A, B);
}
template <typename T>
__global__ void k_trsm_warp_7_3_t(const T* A, T* B) {
    glass::warp::trsm<T, 7, 3, glass::block::FillMode::Lower, glass::block::Diag::NonUnit, true>(A, B);
}

// ─── warp SPD solve (N=7) ─────────────────────────────────────────────────────
template <typename T>
__global__ void k_posv_warp_7(T* A, T* b) {
    glass::warp::potrf<T, 7>(A);
    glass::warp::trsv<T, 7>(A, b);                                                       // forward: L y = b
    glass::warp::trsv<T, 7, glass::block::FillMode::Lower, glass::block::Diag::NonUnit, true>(A, b);   // back:   Lᵀ x = y
}

// ─── gemm_strided kernels (standard convention: A M×K lead A_RS, B K×N lead B_RS) ──
template <typename T>
__global__ void k_rsgemm_6x6x6_6_6(T alpha, T* A, T* B, T beta, T* C) {
    glass::block::gemm_strided<T, 6, 6, 6, 6, 6>(alpha, A, B, beta, C);
}
template <typename T>
__global__ void k_rsgemm_6x6x6_8_8(T alpha, T* A, T* B, T beta, T* C) {
    glass::block::gemm_strided<T, 6, 6, 6, 8, 8>(alpha, A, B, beta, C);
}
template <typename T>
__global__ void k_rsgemm_4x4x4_4_4(T alpha, T* A, T* B, T beta, T* C) {
    glass::block::gemm_strided<T, 4, 4, 4, 4, 4>(alpha, A, B, beta, C);
}
template <typename T>
__global__ void k_rsgemm_4x4x4_6_6(T alpha, T* A, T* B, T beta, T* C) {
    glass::block::gemm_strided<T, 4, 4, 4, 6, 6>(alpha, A, B, beta, C);
}
// Non-square strided: C 5×7, contract 3; A 5×3 lead 8, B 3×7 lead 6.
template <typename T>
__global__ void k_rsgemm_5x7x3_8_6(T alpha, T* A, T* B, T beta, T* C) {
    glass::block::gemm_strided<T, 5, 7, 3, 8, 6>(alpha, A, B, beta, C);
}

// ─── packed GEMM CT kernels (4×4×{16,32,48,64}) ──────────────────────────────
#define DEFINE_PACKED_GEMM_KERNEL(M, N, K)                                              \
    template <typename T>                                                               \
    __global__ void k_packed_gemm_##M##x##N##x##K(                                     \
            T alpha, T* A, T* B, T beta, T* C) {                   \
        glass::block::gemm<T, M, N, K>(alpha, A, B, beta, C);                             \
    }
DEFINE_PACKED_GEMM_KERNEL(4, 4, 16)
DEFINE_PACKED_GEMM_KERNEL(4, 4, 32)
DEFINE_PACKED_GEMM_KERNEL(4, 4, 48)
DEFINE_PACKED_GEMM_KERNEL(4, 4, 64)

// ─── gemm_tiled kernel (no transpose; A m×k, B k×n, C m×n) ───────────────────
template <typename T>
__global__ void k_gemm_tiled(int m, int n, int k, T alpha, T* A, T* B, T beta, T* C) {
    extern __shared__ char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);
    T* s_A = smem;
    T* s_B = smem + m * 8;
    glass::block::gemm_tiled<T, 8>(m, n, k, alpha, A, B, beta, C, s_A, s_B);
}

template <typename T>
__global__ void k_gemm_dispatch(int m, int n, int k, T alpha, T* A, T* B,
                                T beta, T* C, int have_smem) {
    extern __shared__ char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);
    T* s_A = have_smem ? smem         : nullptr;
    T* s_B = have_smem ? smem + m * 8 : nullptr;
    glass::block::gemm_dispatch<T>((uint32_t)m, (uint32_t)n, (uint32_t)k,
                                       alpha, A, B, beta, C, s_A, s_B);
}

// ─── main ────────────────────────────────────────────────────────────────────

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s [--f64] <op> <cg|simple> <dims...> [args...] [files...]\n", argv[0]);
        return 1;
    }
    const char* op  = argv[1];
    const char* ver = argv[2];
    bool cg = (strcmp(ver, "cg") == 0);

    if (strcmp(op, "gemm_rt") == 0) {
        // gemm_rt <cg|simple> <threads> <m> <n> <k> <ta> <tb> <rmc> <nb> <alpha> <beta> <A> <B> <C>
        int th = atoi(argv[3]);
        int m = atoi(argv[4]), n = atoi(argv[5]), k = atoi(argv[6]);
        int ta = atoi(argv[7]), tb = atoi(argv[8]), rmc = atoi(argv[9]), nb = atoi(argv[10]);
        T alpha = (T)atof(argv[11]), beta = (T)atof(argv[12]);
        T* dA = read_device_vec_as<T>(argv[13], m * k);   // op(A) is m×k (MK either layout)
        T* dB = read_device_vec_as<T>(argv[14], k * n);   // op(B) is k×n (KN either layout)
        T* dC = read_device_vec_as<T>(argv[15], m * n);
        if (cg) {
            #define L_RT_CG(TA,TB,RMC) k_gemm_rt_cg<T,TA,TB,RMC><<<1,th>>>(m,n,k,alpha,dA,dB,beta,dC,nb)
            GEMM_FLAG_DISPATCH(ta, tb, rmc, L_RT_CG);
        } else {
            #define L_RT(TA,TB,RMC) k_gemm_rt<T,TA,TB,RMC><<<1,th>>>(m,n,k,alpha,dA,dB,beta,dC,nb)
            GEMM_FLAG_DISPATCH(ta, tb, rmc, L_RT);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, m * n);

    } else if (strcmp(op, "gemm_dispatch") == 0) {
        // gemm_dispatch <unused> <threads> <m> <n> <k> <alpha> <beta> <A> <B> <C>
        // exercises gemm_dispatch (auto tiled-vs-plain) + the host smem helper
        int th = atoi(argv[3]);
        int m = atoi(argv[4]), n = atoi(argv[5]), k = atoi(argv[6]);
        T alpha = (T)atof(argv[7]), beta = (T)atof(argv[8]);
        T* dA = read_device_vec_as<T>(argv[9], m * k);
        T* dB = read_device_vec_as<T>(argv[10], k * n);
        T* dC = read_device_vec_as<T>(argv[11], m * n);
        size_t smem = glass_gemm_dispatch_smem<T>((uint32_t)m, (uint32_t)n, (uint32_t)th);
        k_gemm_dispatch<T><<<1, th, smem>>>(m, n, k, alpha, dA, dB, beta, dC, smem > 0 ? 1 : 0);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, m * n);

    } else if (strcmp(op, "gemm_ct") == 0 || strcmp(op, "gemm_warp") == 0) {
        // gemm_ct|gemm_warp <unused> <threads> <shape_id> <ta> <tb> <rmc> <nb> <alpha> <beta> <A> <B> <C>
        bool warp = (strcmp(op, "gemm_warp") == 0);
        int th  = warp ? 32 : atoi(argv[3]);
        int id  = atoi(argv[4]);
        int ta  = atoi(argv[5]), tb = atoi(argv[6]), rmc = atoi(argv[7]), nb = atoi(argv[8]);
        T alpha = (T)atof(argv[9]), beta = (T)atof(argv[10]);
        int M, N, K; ct_shape_dims(id, &M, &N, &K);
        T* dA = read_device_vec_as<T>(argv[11], M * K);
        T* dB = read_device_vec_as<T>(argv[12], K * N);
        T* dC = read_device_vec_as<T>(argv[13], M * N);
        switch (id) {
            case 0: launch_gemm_ct<T, 1, 1, 1>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 1: launch_gemm_ct<T, 2, 3, 4>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 2: launch_gemm_ct<T, 4, 2, 3>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 3: launch_gemm_ct<T, 5, 7, 3>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 4: launch_gemm_ct<T, 8, 1, 5>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 5: launch_gemm_ct<T, 9, 4, 7>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            case 6: launch_gemm_ct<T, 7, 5, 6>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
            default:launch_gemm_ct<T,16,16,16>(warp,th,ta,tb,rmc,nb,alpha,dA,dB,beta,dC); break;
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, M * N);

    } else if (strcmp(op, "inv_dense") == 0) {
        int threads = atoi(argv[3]);
        int n = atoi(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], n * n);
        T* dAinv; cudaMalloc(&dAinv, n * n * sizeof(T));
        T* scratch; cudaMalloc(&scratch, glass::block::inv_dense_scratch_bytes<T>((uint32_t)n));
        k_inv_dense<T><<<1, threads>>>(n, dA, dAinv, scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dAinv, n * n);
        cudaFree(scratch); cudaFree(dAinv);

    } else if (strcmp(op, "inv") == 0) {
        int threads = atoi(argv[3]);
        int n = atoi(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], 2 * n * n);
        T* scratch; cudaMalloc(&scratch, (2 * n + 1) * sizeof(T));
        if (cg) k_inv_cg<T><<<1, threads>>>(n, dA, scratch);
        else    k_inv_simple<T><<<1, threads>>>(n, dA, scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA + n * n, n * n);
        cudaFree(scratch);

    } else if (strcmp(op, "inv_pivot") == 0) {
        int threads = atoi(argv[3]);
        int n = atoi(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], 2 * n * n);
        T* scratch; cudaMalloc(&scratch, (3 * n + 1) * sizeof(T));
        k_inv_pivot_simple<T><<<1, threads>>>(n, dA, scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA + n * n, n * n);
        cudaFree(scratch);

    } else if (strcmp(op, "inv2") == 0) {
        int th = atoi(argv[3]);
        int dimA = atoi(argv[4]); int dimB = atoi(argv[5]); int maxd = atoi(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], 2 * dimA * dimA);
        T* dB = read_device_vec_as<T>(argv[8], 2 * dimB * dimB);
        T* scratch; cudaMalloc(&scratch, (2*dimA + 2*dimB + 2) * sizeof(T));
        k_inv2_simple<T><<<1, th>>>(dimA, dimB, maxd, dA, dB, scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA + dimA * dimA, dimA * dimA);
        print_device_vec_as<T>(dB + dimB * dimB, dimB * dimB);
        cudaFree(scratch);

    } else if (strcmp(op, "inv3") == 0) {
        int th = atoi(argv[3]);
        int dimA = atoi(argv[4]); int dimB = atoi(argv[5]); int dimC = atoi(argv[6]); int maxd = atoi(argv[7]);
        T* dA = read_device_vec_as<T>(argv[8], 2 * dimA * dimA);
        T* dB = read_device_vec_as<T>(argv[9], 2 * dimB * dimB);
        T* dC = read_device_vec_as<T>(argv[10], 2 * dimC * dimC);
        T* scratch; cudaMalloc(&scratch, (2*dimA + 2*dimB + 2*dimC + 3) * sizeof(T));
        k_inv3_simple<T><<<1, th>>>(dimA, dimB, dimC, maxd, dA, dB, dC, scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA + dimA * dimA, dimA * dimA);
        print_device_vec_as<T>(dB + dimB * dimB, dimB * dimB);
        print_device_vec_as<T>(dC + dimC * dimC, dimC * dimC);
        cudaFree(scratch);

    } else if (strcmp(op, "dimm") == 0) {
        // dimm <cg|simple> <threads> <m> <n> <right> <alpha> <d> <B>
        int th = atoi(argv[3]);
        int m = atoi(argv[4]), n = atoi(argv[5]), right = atoi(argv[6]);
        T alpha = (T)atof(argv[7]);
        T* dd = read_device_vec_as<T>(argv[8], right ? n : m);
        T* dB = read_device_vec_as<T>(argv[9], m * n);
        T* dC; cudaMalloc(&dC, m * n * sizeof(T));
        k_dimm<T><<<1, th>>>(m, n, right, alpha, dd, dB, dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, m * n);

    } else if (strcmp(op, "chol") == 0) {
        int th = atoi(argv[3]);
        int n = atoi(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], n * n);
        if (cg) k_chol_cg<T><<<1, th>>>(n, dA);
        else    k_chol_simple<T><<<1, th>>>(n, dA);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);

    } else if (strcmp(op, "trsm") == 0) {
        int th = atoi(argv[3]);
        int n = atoi(argv[4]);
        int nrhs = atoi(argv[5]);
        int transpose = atoi(argv[6]);
        T* dL = read_device_vec_as<T>(argv[7], n * n);
        T* dB = read_device_vec_as<T>(argv[8], n * nrhs);
        if (cg && transpose)  k_trsm_cg_t<T><<<1, th>>>(n, nrhs, dL, dB);
        else if (cg)          k_trsm_cg<T><<<1, th>>>(n, nrhs, dL, dB);
        else if (transpose)   k_trsm_simple_t<T><<<1, th>>>(n, nrhs, dL, dB);
        else                  k_trsm_simple<T><<<1, th>>>(n, nrhs, dL, dB);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dB, n * nrhs);

    } else if (strcmp(op, "trsm_warp") == 0) {
        int transpose = atoi(argv[3]);
        T* dL = read_device_vec_as<T>(argv[4], 7 * 7);
        T* dB = read_device_vec_as<T>(argv[5], 7 * 3);
        if (transpose) k_trsm_warp_7_3_t<T><<<1, 32>>>(dL, dB);
        else           k_trsm_warp_7_3<T><<<1, 32>>>(dL, dB);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dB, 7 * 3);

    } else if (strcmp(op, "posv_warp") == 0) {
        int n = atoi(argv[3]);
        T* dA = read_device_vec_as<T>(argv[4], n * n);
        T* db = read_device_vec_as<T>(argv[5], n);
        k_posv_warp_7<T><<<1, 32>>>(dA, db);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(db, n);

    } else if (strcmp(op, "gemm_tiled") == 0) {
        // gemm_tiled <cg|simple> <threads> <m> <n> <k> <alpha> <beta> <A> <B> <C>
        int th = atoi(argv[3]);
        int m = atoi(argv[4]);
        int n = atoi(argv[5]);
        int k = atoi(argv[6]);
        T alpha = (T)atof(argv[7]);
        T beta  = (T)atof(argv[8]);
        T* dA = read_device_vec_as<T>(argv[9], m * k);    // A is m×k
        T* dB = read_device_vec_as<T>(argv[10], k * n);   // B is k×n
        T* dC = read_device_vec_as<T>(argv[11], m * n);
        int smem_bytes = (m * 8 + 8 * n) * sizeof(T);
        k_gemm_tiled<T><<<1, th, smem_bytes>>>(m, n, k, alpha, dA, dB, beta, dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, m * n);

    } else if (strncmp(op, "rsgemm_", 7) == 0) {
        // rsgemm_<MxNxK_ARSxBRS> <unused> <threads> <alpha> <beta> <A> <B> <C>
        int th = atoi(argv[3]);
        T alpha = (T)atof(argv[4]);
        T beta  = (T)atof(argv[5]);
        int M, N, K, ARS, BRS;
        if      (strcmp(op, "rsgemm_6x6x6_6_6") == 0) { M=6;N=6;K=6;ARS=6;BRS=6; }
        else if (strcmp(op, "rsgemm_6x6x6_8_8") == 0) { M=6;N=6;K=6;ARS=8;BRS=8; }
        else if (strcmp(op, "rsgemm_4x4x4_4_4") == 0) { M=4;N=4;K=4;ARS=4;BRS=4; }
        else if (strcmp(op, "rsgemm_4x4x4_6_6") == 0) { M=4;N=4;K=4;ARS=6;BRS=6; }
        else if (strcmp(op, "rsgemm_5x7x3_8_6") == 0) { M=5;N=7;K=3;ARS=8;BRS=6; }
        else { fprintf(stderr, "bad rsgemm op %s\n", op); return 1; }
        T* dA = read_device_vec_as<T>(argv[6], ARS * K);   // A is M×K, lead ARS
        T* dB = read_device_vec_as<T>(argv[7], BRS * N);   // B is K×N, lead BRS
        T* dC = read_device_vec_as<T>(argv[8], M * N);
        if      (strcmp(op, "rsgemm_6x6x6_6_6") == 0) k_rsgemm_6x6x6_6_6<T><<<1,th>>>(alpha,dA,dB,beta,dC);
        else if (strcmp(op, "rsgemm_6x6x6_8_8") == 0) k_rsgemm_6x6x6_8_8<T><<<1,th>>>(alpha,dA,dB,beta,dC);
        else if (strcmp(op, "rsgemm_4x4x4_4_4") == 0) k_rsgemm_4x4x4_4_4<T><<<1,th>>>(alpha,dA,dB,beta,dC);
        else if (strcmp(op, "rsgemm_4x4x4_6_6") == 0) k_rsgemm_4x4x4_6_6<T><<<1,th>>>(alpha,dA,dB,beta,dC);
        else                                          k_rsgemm_5x7x3_8_6<T><<<1,th>>>(alpha,dA,dB,beta,dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, M * N);

    } else if (strncmp(op, "packed_gemm_4x4x", 16) == 0) {
        int K = atoi(op + 16);   // 16/32/48/64
        int th = atoi(argv[3]);
        T alpha = (T)atof(argv[4]);
        T beta  = (T)atof(argv[5]);
        T* dA = read_device_vec_as<T>(argv[6], 4 * K);   // A is 4×K
        T* dB = read_device_vec_as<T>(argv[7], K * 4);   // B is K×4
        T* dC = read_device_vec_as<T>(argv[8], 4 * 4);
        if      (K == 16) k_packed_gemm_4x4x16<T><<<1, th>>>(alpha, dA, dB, beta, dC);
        else if (K == 32) k_packed_gemm_4x4x32<T><<<1, th>>>(alpha, dA, dB, beta, dC);
        else if (K == 48) k_packed_gemm_4x4x48<T><<<1, th>>>(alpha, dA, dB, beta, dC);
        else              k_packed_gemm_4x4x64<T><<<1, th>>>(alpha, dA, dB, beta, dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, 4 * 4);

    } else if (strcmp(op, "indexed_bgemm_4") == 0) {
        int th = atoi(argv[3]);   // argv[4..5] = DIM placeholders (compile-time 4)
        uint32_t pairs = (uint32_t)atoi(argv[6]);
        int A_mats = atoi(argv[7]);
        int B_mats = atoi(argv[8]);
        int C_mats = atoi(argv[9]);
        int MAT = 4 * 4;
        int* a_idx = read_device_ivec(argv[10], pairs);
        int* b_idx = read_device_ivec(argv[11], pairs);
        int* c_idx = read_device_ivec(argv[12], pairs);
        T* dA = read_device_vec_as<T>(argv[13], A_mats * MAT);
        T* dB = read_device_vec_as<T>(argv[14], B_mats * MAT);
        T* dC = alloc_device_vec_as<T>(C_mats * MAT);
        k_indexed_bgemm_4<T><<<1, th>>>(pairs, a_idx, b_idx, c_idx, dA, dB, dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, C_mats * MAT);

    } else if (strcmp(op, "indexed_bgemm_4_ta") == 0 ||
               strcmp(op, "indexed_bgemm_4_tb") == 0 ||
               strcmp(op, "indexed_bgemm_4_atomic") == 0 ||
               strcmp(op, "indexed_bgemm_4_ta_atomic") == 0) {
        int th = atoi(argv[3]);   // argv[4..5] = DIM placeholders (compile-time 4)
        uint32_t pairs = (uint32_t)atoi(argv[6]);
        int A_mats = atoi(argv[7]);
        int B_mats = atoi(argv[8]);
        int C_mats = atoi(argv[9]);
        int MAT = 4 * 4;
        int* a_idx = read_device_ivec(argv[10], pairs);
        int* b_idx = read_device_ivec(argv[11], pairs);
        int* c_idx = read_device_ivec(argv[12], pairs);
        T* dA = read_device_vec_as<T>(argv[13], A_mats * MAT);
        T* dB = read_device_vec_as<T>(argv[14], B_mats * MAT);
        T* dC = alloc_device_vec_as<T>(C_mats * MAT);
        if (strcmp(op, "indexed_bgemm_4_ta") == 0)
            k_indexed_bgemm_4_ta<T><<<1, th>>>(pairs, a_idx, b_idx, c_idx, dA, dB, dC);
        else if (strcmp(op, "indexed_bgemm_4_tb") == 0)
            k_indexed_bgemm_4_tb<T><<<1, th>>>(pairs, a_idx, b_idx, c_idx, dA, dB, dC);
        else if (strcmp(op, "indexed_bgemm_4_atomic") == 0)
            k_indexed_bgemm_4_atomic<T><<<1, th>>>(pairs, a_idx, b_idx, c_idx, dA, dB, dC);
        else
            k_indexed_bgemm_4_ta_atomic<T><<<1, th>>>(pairs, a_idx, b_idx, c_idx, dA, dB, dC);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dC, C_mats * MAT);

    } else {
        fprintf(stderr, "Unknown op: %s\n", op);
        return 1;
    }

    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
