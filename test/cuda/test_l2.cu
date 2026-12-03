// test_l2.cu — dispatch L2 GLASS operations and print the results to stdout
// Usage: ./test_l2 [--f64] <op> <cg|simple> <threads> <m> <n> [args...] [files...]
//
// A leading --f64 runs every op in double (default float). Operand files stay
// float32 and are widened exactly; float prints %.8g, double prints %.17g.
//
// <threads> is the RUNTIME block size (launched as <<<1, threads>>>) so the
// Python driver can sweep the canonical thread counts.
//
// Versions:
//   cg     — glass::cgrps:: (cooperative groups)
//   simple — glass::        (threadIdx, default)

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

static int THREADS = 256;   // overwritten from argv[3] in main()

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

// ─── gemv kernels ─────────────────────────────────────────────────────────────
template <typename T>
__global__ void k_gemv_cg(int m, int n, T alpha, T* A, T* x, T beta, T* y) {
    glass::cgrps::gemv(m, n, alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_simple(int m, int n, T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv(m, n, alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_t_cg(int m, int n, T alpha, T* A, T* x, T beta, T* y) {
    glass::cgrps::gemv<T, true>(m, n, alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_t_simple(int m, int n, T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv<T, true>(m, n, alpha, A, x, beta, y);
}

// ─── gemv row-major kernels ───────────────────────────────────────────────────
template <typename T>
__global__ void k_gemv_rowmajor(int m, int n, T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv<T, false, true>(m, n, alpha, A, x, beta, y);
}

// ─── gemv_strided kernels (compile-time M, N, ROW_STRIDE) ────────────────
// A has M*ROW_STRIDE elements; A[i][j] = A[i + j*ROW_STRIDE] (col-major, LDA=ROW_STRIDE)
template <typename T>
__global__ void k_gemv_strided_6x6_6(T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv_strided<T, 6, 6, 6>(alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_strided_6x6_8(T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv_strided<T, 6, 6, 8>(alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_strided_4x4_4(T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv_strided<T, 4, 4, 4>(alpha, A, x, beta, y);
}
template <typename T>
__global__ void k_gemv_strided_4x4_6(T alpha, T* A, T* x, T beta, T* y) {
    glass::block::gemv_strided<T, 4, 4, 6>(alpha, A, x, beta, y);
}

// ─── gemv_segmented kernels ──────────────────────────────────────
// Descriptor arrays arrive as float32 .bin; cast to int on host then upload.
template <typename T>
__global__ void k_seg_gemv_6x6_nofuse(uint32_t segs, int* a_off, int* x_off, int* y_off,
                                      T* A, T* x, T* y, T alpha, T beta) {
    glass::block::gemv_segmented<T, 6, 6, 6, false>(
        segs, a_off, x_off, y_off, A, x, y, alpha, beta);
}
template <typename T>
__global__ void k_seg_gemv_6x6_fuse(uint32_t segs, int* a_off, int* x_off, int* y_off,
                                     T* A, T* x, T* y, T alpha, T beta,
                                     int* s_off, T* S, T* scalar) {
    glass::block::gemv_segmented<T, 6, 6, 6, true>(
        segs, a_off, x_off, y_off, A, x, y, alpha, beta, s_off, S, scalar);
}

// ─── gemv_segmented: TRANSPOSE / ATOMIC_Y variants ───────────────
// TRANSPOSE: per segment y_seg(N) = alpha * Aᵀ_seg(N×M) * x_seg(M) + beta*y_seg.
// A_seg is M×N col-major LDA=ROW_STRIDE; here M=6,N=4,ROW_STRIDE=6.
template <typename T>
__global__ void k_seg_gemv_transpose(uint32_t segs, int* a_off, int* x_off, int* y_off,
                                     T* A, T* x, T* y, T alpha, T beta) {
    glass::block::gemv_segmented<T, 6, 4, 6,
        /*FUSE*/false, /*TRANSPOSE*/true, /*ATOMIC_Y*/false>(
        segs, a_off, x_off, y_off, A, x, y, alpha, beta);
}
// ATOMIC_Y (no transpose): per segment y_seg(M) += alpha * A_seg(M×N) * x_seg(N).
// Overlapping y ranges are summed atomically; caller pre-zeros/pre-scales y.
template <typename T>
__global__ void k_seg_gemv_atomic(uint32_t segs, int* a_off, int* x_off, int* y_off,
                                  T* A, T* x, T* y, T alpha) {
    glass::block::gemv_segmented<T, 6, 6, 6,
        /*FUSE*/false, /*TRANSPOSE*/false, /*ATOMIC_Y*/true>(
        segs, a_off, x_off, y_off, A, x, y, alpha);
}
// TRANSPOSE + ATOMIC_Y (the backward-pass case): children compute Xᵀ·f and
// atomically accumulate into shared parent y ranges. M=6,N=6,ROW_STRIDE=6.
template <typename T>
__global__ void k_seg_gemv_transpose_atomic(uint32_t segs, int* a_off, int* x_off, int* y_off,
                                            T* A, T* x, T* y, T alpha) {
    glass::block::gemv_segmented<T, 6, 6, 6,
        /*FUSE*/false, /*TRANSPOSE*/true, /*ATOMIC_Y*/true>(
        segs, a_off, x_off, y_off, A, x, y, alpha);
}

// ─── ger kernels ──────────────────────────────────────────────────────────────
template <typename T>
__global__ void k_ger_cg(int m, int n, T alpha, T* x, T* y, T* A) {
    glass::cgrps::ger(m, n, alpha, x, y, A);
}
template <typename T>
__global__ void k_ger_simple(int m, int n, T alpha, T* x, T* y, T* A) {
    glass::block::ger(m, n, alpha, x, y, A);
}
template <typename T>
__global__ void k_ger_ct_4x128(T alpha, T* x, T* y, T* A) {
    glass::block::ger<T, 4, 128>(alpha, x, y, A);
}
template <typename T>
__global__ void k_ger_ct_64x8(T alpha, T* x, T* y, T* A) {
    glass::block::ger<T, 64, 8>(alpha, x, y, A);
}

// ─── main ────────────────────────────────────────────────────────────────────

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s [--f64] <op> <cg|simple> <threads> <m> <n> [args...] [files...]\n", argv[0]);
        return 1;
    }
    const char* op  = argv[1];
    const char* ver = argv[2];
    // Runtime block size: argv[3] is <threads>. Splice it out of argv so every
    // op handler below keeps its historical argument indices (m at argv[3], ...).
    THREADS = atoi(argv[3]);
    if (THREADS < 1) { fprintf(stderr, "bad thread count %d\n", THREADS); return 1; }
    for (int i = 3; i + 1 < argc; i++) argv[i] = argv[i + 1];
    argc--;
    int m = atoi(argv[3]);
    int n = atoi(argv[4]);

    bool cg = (strcmp(ver, "cg") == 0);

    if (strcmp(op, "gemv") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], m * n);
        T* dx = read_device_vec_as<T>(argv[8], n);
        T* dy = read_device_vec_as<T>(argv[9], m);
        if (cg) k_gemv_cg<T><<<1, THREADS>>>(m, n, alpha, dA, dx, beta, dy);
        else    k_gemv_simple<T><<<1, THREADS>>>(m, n, alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, m);

    } else if (strcmp(op, "gemv_t") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], m * n);
        T* dx = read_device_vec_as<T>(argv[8], m);
        T* dy = read_device_vec_as<T>(argv[9], n);
        if (cg) k_gemv_t_cg<T><<<1, THREADS>>>(m, n, alpha, dA, dx, beta, dy);
        else    k_gemv_t_simple<T><<<1, THREADS>>>(m, n, alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, n);

    } else if (strcmp(op, "ger") == 0) {
        T alpha = (T)atof(argv[5]);
        T* dx = read_device_vec_as<T>(argv[6], m);
        T* dy = read_device_vec_as<T>(argv[7], n);
        T* dA = read_device_vec_as<T>(argv[8], m * n);
        if (cg) {
            k_ger_cg<T><<<1, THREADS>>>(m, n, alpha, dx, dy, dA);
        } else if (strcmp(ver, "ct") == 0 && m == 4 && n == 128) {
            k_ger_ct_4x128<T><<<1, THREADS>>>(alpha, dx, dy, dA);
        } else if (strcmp(ver, "ct") == 0 && m == 64 && n == 8) {
            k_ger_ct_64x8<T><<<1, THREADS>>>(alpha, dx, dy, dA);
        } else {
            k_ger_simple<T><<<1, THREADS>>>(m, n, alpha, dx, dy, dA);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, m * n);

    } else if (strcmp(op, "gemv_rowmajor") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], m * n);
        T* dx = read_device_vec_as<T>(argv[8], n);
        T* dy = read_device_vec_as<T>(argv[9], m);
        k_gemv_rowmajor<T><<<1, THREADS>>>(m, n, alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, m);

    } else if (strcmp(op, "gemv_strided_6x6_6") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], 6 * 6);
        T* dx = read_device_vec_as<T>(argv[8], 6);
        T* dy = read_device_vec_as<T>(argv[9], 6);
        k_gemv_strided_6x6_6<T><<<1, THREADS>>>(alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, 6);

    } else if (strcmp(op, "gemv_strided_6x6_8") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], 6 * 8);  // LDA=8
        T* dx = read_device_vec_as<T>(argv[8], 6);
        T* dy = read_device_vec_as<T>(argv[9], 6);
        k_gemv_strided_6x6_8<T><<<1, THREADS>>>(alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, 6);

    } else if (strcmp(op, "gemv_strided_4x4_4") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], 4 * 4);
        T* dx = read_device_vec_as<T>(argv[8], 4);
        T* dy = read_device_vec_as<T>(argv[9], 4);
        k_gemv_strided_4x4_4<T><<<1, THREADS>>>(alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, 4);

    } else if (strcmp(op, "gemv_strided_4x4_6") == 0) {
        T alpha = (T)atof(argv[5]);
        T beta  = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], 4 * 6);  // LDA=6
        T* dx = read_device_vec_as<T>(argv[8], 4);
        T* dy = read_device_vec_as<T>(argv[9], 4);
        k_gemv_strided_4x4_6<T><<<1, THREADS>>>(alpha, dA, dx, beta, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, 4);

    } else if (strcmp(op, "seg_gemv_6x6_nofuse") == 0) {
        // argv: m n segments alpha beta A_size x_size y_size  a_off x_off y_off A x y
        uint32_t segs = (uint32_t)atoi(argv[5]);
        T alpha = (T)atof(argv[6]);
        T beta  = (T)atof(argv[7]);
        int A_size = atoi(argv[8]);
        int x_size = atoi(argv[9]);
        int y_size = atoi(argv[10]);
        int* a_off = read_device_ivec(argv[11], segs);
        int* x_off = read_device_ivec(argv[12], segs);
        int* y_off = read_device_ivec(argv[13], segs);
        T* dA = read_device_vec_as<T>(argv[14], A_size);
        T* dx = read_device_vec_as<T>(argv[15], x_size);
        T* dy = read_device_vec_as<T>(argv[16], y_size);
        k_seg_gemv_6x6_nofuse<T><<<1, THREADS>>>(segs, a_off, x_off, y_off, dA, dx, dy, alpha, beta);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, y_size);

    } else if (strcmp(op, "seg_gemv_6x6_fuse") == 0) {
        // argv: m n segments alpha beta A_size x_size y_size S_size
        //       a_off x_off y_off A x y s_off S scalar
        uint32_t segs = (uint32_t)atoi(argv[5]);
        T alpha = (T)atof(argv[6]);
        T beta  = (T)atof(argv[7]);
        int A_size = atoi(argv[8]);
        int x_size = atoi(argv[9]);
        int y_size = atoi(argv[10]);
        int S_size = atoi(argv[11]);
        int* a_off = read_device_ivec(argv[12], segs);
        int* x_off = read_device_ivec(argv[13], segs);
        int* y_off = read_device_ivec(argv[14], segs);
        T* dA = read_device_vec_as<T>(argv[15], A_size);
        T* dx = read_device_vec_as<T>(argv[16], x_size);
        T* dy = read_device_vec_as<T>(argv[17], y_size);
        int* s_off = read_device_ivec(argv[18], segs);
        T* dS = read_device_vec_as<T>(argv[19], S_size);
        T* dscalar = read_device_vec_as<T>(argv[20], segs);
        k_seg_gemv_6x6_fuse<T><<<1, THREADS>>>(segs, a_off, x_off, y_off, dA, dx, dy,
                                            alpha, beta, s_off, dS, dscalar);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, y_size);

    } else if (strcmp(op, "seg_gemv_transpose") == 0) {
        // M=6,N=4,RS=6. argv: m n segments alpha beta A_size x_size y_size
        //                     a_off x_off y_off A x y
        uint32_t segs = (uint32_t)atoi(argv[5]);
        T alpha = (T)atof(argv[6]);
        T beta  = (T)atof(argv[7]);
        int A_size = atoi(argv[8]);
        int x_size = atoi(argv[9]);
        int y_size = atoi(argv[10]);
        int* a_off = read_device_ivec(argv[11], segs);
        int* x_off = read_device_ivec(argv[12], segs);
        int* y_off = read_device_ivec(argv[13], segs);
        T* dA = read_device_vec_as<T>(argv[14], A_size);
        T* dx = read_device_vec_as<T>(argv[15], x_size);
        T* dy = read_device_vec_as<T>(argv[16], y_size);
        k_seg_gemv_transpose<T><<<1, THREADS>>>(segs, a_off, x_off, y_off, dA, dx, dy, alpha, beta);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, y_size);

    } else if (strcmp(op, "seg_gemv_atomic") == 0) {
        // M=6,N=6,RS=6, no-beta (pure accumulate). argv: m n segments alpha
        //   A_size x_size y_size  a_off x_off y_off A x y
        uint32_t segs = (uint32_t)atoi(argv[5]);
        T alpha = (T)atof(argv[6]);
        int A_size = atoi(argv[7]);
        int x_size = atoi(argv[8]);
        int y_size = atoi(argv[9]);
        int* a_off = read_device_ivec(argv[10], segs);
        int* x_off = read_device_ivec(argv[11], segs);
        int* y_off = read_device_ivec(argv[12], segs);
        T* dA = read_device_vec_as<T>(argv[13], A_size);
        T* dx = read_device_vec_as<T>(argv[14], x_size);
        T* dy = read_device_vec_as<T>(argv[15], y_size);
        k_seg_gemv_atomic<T><<<1, THREADS>>>(segs, a_off, x_off, y_off, dA, dx, dy, alpha);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, y_size);

    } else if (strcmp(op, "seg_gemv_transpose_atomic") == 0) {
        // M=6,N=6,RS=6, transpose + atomic accumulate (no beta).
        // argv: m n segments alpha A_size x_size y_size a_off x_off y_off A x y
        uint32_t segs = (uint32_t)atoi(argv[5]);
        T alpha = (T)atof(argv[6]);
        int A_size = atoi(argv[7]);
        int x_size = atoi(argv[8]);
        int y_size = atoi(argv[9]);
        int* a_off = read_device_ivec(argv[10], segs);
        int* x_off = read_device_ivec(argv[11], segs);
        int* y_off = read_device_ivec(argv[12], segs);
        T* dA = read_device_vec_as<T>(argv[13], A_size);
        T* dx = read_device_vec_as<T>(argv[14], x_size);
        T* dy = read_device_vec_as<T>(argv[15], y_size);
        k_seg_gemv_transpose_atomic<T><<<1, THREADS>>>(segs, a_off, x_off, y_off, dA, dx, dy, alpha);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, y_size);

    } else {
        fprintf(stderr, "Unknown op: %s\n", op);
        return 1;
    }

    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
