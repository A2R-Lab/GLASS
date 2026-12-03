// test_l1.cu — dispatch L1 GLASS operations and print the results to stdout
// Usage: ./test_l1 [--f64] <op> <cg|simple|simple_lm|simple_hs|warp> <threads> <n> [extra args] [input.bin ...]
//
// A leading --f64 instantiates every kernel in double and prints %.17g; without
// it the kernels are float and print %.8g. Operand files stay float32 (widened
// exactly). Scalar arguments (alpha, beta, ...) are parsed with atof and
// converted to T.
//
// <threads> is the RUNTIME block size (launched as <<<1, threads>>>) so the
// Python driver can sweep the canonical thread counts. warp:: ops ignore it
// and always launch one 32-lane warp.
//
// Versions:
//   cg        — glass::cgrps:: (cooperative groups)
//   simple    — glass::        (threadIdx, default)
//   simple_lm — glass::*_lowmem
//   simple_hs — glass::*_fast
//   warp      — glass::warp::  (single 32-lane warp)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

// ─── kernel wrappers ─────────────────────────────────────────────────────────

template <typename T> __global__ void k_axpy_cg(int n, T alpha, T* x, T* y) {
    glass::cgrps::axpy(n, alpha, x, y);
}
template <typename T> __global__ void k_axpy_simple(int n, T alpha, T* x, T* y) {
    glass::block::axpy(n, alpha, x, y);
}
template <typename T> __global__ void k_axpy3_cg(int n, T alpha, T* x, T* y, T* z) {
    glass::cgrps::axpy(n, alpha, x, y, z);
}
template <typename T> __global__ void k_axpy3_simple(int n, T alpha, T* x, T* y, T* z) {
    glass::block::axpy(n, alpha, x, y, z);
}
template <typename T> __global__ void k_axpby_cg(int n, T alpha, T* x, T beta, T* y, T* z) {
    glass::cgrps::axpby(n, alpha, x, beta, y, z);
}
template <typename T> __global__ void k_axpby_simple(int n, T alpha, T* x, T beta, T* y, T* z) {
    glass::block::axpby(n, alpha, x, beta, y, z);
}

template <typename T> __global__ void k_copy_cg(int n, T* x, T* y) { glass::cgrps::copy(n, x, y); }
template <typename T> __global__ void k_copy_simple(int n, T* x, T* y) { glass::block::copy(n, x, y); }

template <typename T> __global__ void k_scal_cg(int n, T alpha, T* x) { glass::cgrps::scal(n, alpha, x); }
template <typename T> __global__ void k_scal_simple(int n, T alpha, T* x) { glass::block::scal(n, alpha, x); }

template <typename T> __global__ void k_swap_cg(int n, T* x, T* y) { glass::cgrps::swap(n, x, y); }
template <typename T> __global__ void k_swap_simple(int n, T* x, T* y) { glass::block::swap(n, x, y); }

template <typename T> __global__ void k_dot_cg(int n, T* x, T* y) {
    glass::cgrps::dot(n, x, y);
}
template <typename T> __global__ void k_dot_simple_lm(int n, T* x, T* y, T* out) {
    glass::block::dot_lowmem(n, x, y, out);
}
template <typename T> __global__ void k_dot_simple_hs(int n, T* x, T* y, T* out, T* scratch) {
    glass::block::dot_fast(n, x, y, out, scratch);
}

template <typename T> __global__ void k_reduce_cg(int n, T* x) { glass::cgrps::reduce(n, x); }
template <typename T> __global__ void k_reduce_simple_lm(int n, T* x) { glass::block::reduce_lowmem(n, x); }
template <typename T> __global__ void k_reduce_simple_hs(int n, T* x, T* scratch) {
    glass::block::reduce_fast(n, x, scratch);
}
// Single-warp reduce (launch <<<1,32>>>): raw __shfl, no scratch, no inter-warp combine.
template <typename T> __global__ void k_reduce_warp(int n, T* x) { glass::warp::reduce(n, x); }
// Single-warp register-partial reduce: each lane forms a strided partial, gets the warp total back.
template <typename T> __global__ void k_reduce_partial_warp(int n, T* x, T* out) {
    uint32_t lane = (threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y) & 31;
    T partial = T(0);
    for (uint32_t i = lane; i < (uint32_t)n; i += 32) partial += x[i];
    T total = glass::warp::reduce(partial);
    out[0] = total;   // broadcast check: every lane holds the same `total`
}
// Register-partial -> block-sum overload: each thread forms a per-thread partial
// (here a strided slice of x, mirroring a cost/barrier kernel's per-thread term),
// passes it directly to reduce(partial, scratch), and gets the block total back.
// We write the returned total from EVERY thread to verify the broadcast (out[0]
// is the last writer's value; all threads hold the same total).
template <typename T> __global__ void k_reduce_partial_hs(int n, T* x, T* out, T* scratch) {
    uint32_t rank = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y;
    uint32_t size = blockDim.x * blockDim.y * blockDim.z;
    T partial = T(0);
    for (uint32_t i = rank; i < (uint32_t)n; i += size) partial += x[i];
    T total = glass::block::reduce_fast(partial, scratch);
    out[0] = total;   // broadcast check: every thread holds the same `total`
}

// Register-partial -> block-MIN overload (reduce_fast_min): the min twin of
// k_reduce_partial_hs. Each thread folds a strided slice of x to a per-thread
// minimum, passes it to reduce_fast_min(partial, scratch), and gets the block
// minimum back. Threads with no element seed with +inf (the min identity).
// Written from EVERY thread to verify the broadcast.
template <typename T> __global__ void k_reduce_min_partial_hs(int n, T* x, T* out, T* scratch) {
    uint32_t rank = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y;
    uint32_t size = blockDim.x * blockDim.y * blockDim.z;
    T partial = INFINITY;
    for (uint32_t i = rank; i < (uint32_t)n; i += size) partial = (x[i] < partial ? x[i] : partial);
    T total = glass::block::reduce_fast_min(partial, scratch);
    out[0] = total;   // broadcast check: every thread holds the same `total`
}

template <typename T> __global__ void k_nrm2_cg(int n, T* x) { glass::cgrps::nrm2(n, x); }
template <typename T> __global__ void k_nrm2_simple_lm(int n, T* x) { glass::block::nrm2_lowmem(n, x); }
template <typename T> __global__ void k_nrm2_simple_hs(int n, T* x, T* scratch) {
    glass::block::nrm2_fast(n, x, scratch);
}

template <typename T> __global__ void k_infnorm_cg(int n, T* x) { glass::cgrps::infnorm(n, x); }
template <typename T> __global__ void k_infnorm_simple(int n, T* x) { glass::block::infnorm(n, x); }

// ── vector_norm family (non-destructive ‖a‖₂ into out[0]; a untouched) ───────
template <typename T> __global__ void k_vector_norm_simple(int n, T* a, T* out) {
    glass::block::vector_norm(n, a, out);
}
template <typename T> __global__ void k_vector_norm_simple_lm(int n, T* a, T* out) {
    glass::block::vector_norm_lowmem(n, a, out);
}
template <typename T> __global__ void k_vector_norm_simple_hs(int n, T* a, T* out, T* scratch) {
    glass::block::vector_norm_fast(n, a, out, scratch);
}

template <typename T> __global__ void k_asum_cg(int n, T* x, T* out) { glass::cgrps::asum(n, x, out); }
template <typename T> __global__ void k_asum_simple_lm(int n, T* x, T* out) {
    glass::block::asum_lowmem(n, x, out);
}
template <typename T> __global__ void k_asum_simple_hs(int n, T* x, T* scratch) {
    glass::block::asum_fast(n, x, scratch);
}

template <typename T> __global__ void k_clip_cg(int n, T* x, T* l, T* u) { glass::cgrps::clip(n, x, l, u); }
template <typename T> __global__ void k_clip_simple(int n, T* x, T* l, T* u) {
    glass::block::clip(n, x, l, u);
}

template <typename T> __global__ void k_set_const_cg(int n, T alpha, T* x) { glass::cgrps::set_const(n, alpha, x); }
template <typename T> __global__ void k_set_const_simple(int n, T alpha, T* x) {
    glass::block::set_const(n, alpha, x);
}

template <typename T> __global__ void k_loadIdentity_cg(int n, T* A) { glass::cgrps::set_identity(n, A); }
template <typename T> __global__ void k_loadIdentity_simple(int n, T* A) { glass::block::set_identity(n, A); }

template <typename T> __global__ void k_addI_cg(int n, T alpha, T* A) { glass::cgrps::add_identity(n, A, alpha); }
template <typename T> __global__ void k_addI_simple(int n, T alpha, T* A) { glass::block::add_identity(n, A, alpha); }
template <typename T> __global__ void k_addIp_simple(int n, T alpha, int dc, T* A) { glass::block::add_identity_partial(n, A, alpha, (uint32_t)dc); }
// reduced_tree32: the shared 32-way invariance primitive behind the *_reduced
// ops — exercised directly: sum 32 partials, single thread.
template <typename T> __global__ void k_tree32(T* io) {
    T p[32];
    for (int i = 0; i < 32; i++) p[i] = io[i];
    io[0] = glass::block::reduced_tree32(p);
}

template <typename T> __global__ void k_transpose_cg(int N, int M, T* a, T* b) {
    glass::cgrps::transpose(N, M, a, b);
}
template <typename T> __global__ void k_transpose_simple(int N, int M, T* a, T* b) {
    glass::block::transpose(N, M, a, b);
}

template <typename T> __global__ void k_elementwise_add_cg(int n, T* a, T* b, T* c) {
    glass::cgrps::elementwise_add(n, a, b, c);
}
template <typename T> __global__ void k_elementwise_add_simple(int n, T* a, T* b, T* c) {
    glass::block::elementwise_add(n, a, b, c);
}

template <typename T> __global__ void k_elementwise_sub_cg(int n, T* a, T* b, T* c) {
    glass::cgrps::elementwise_sub(n, a, b, c);
}
template <typename T> __global__ void k_elementwise_sub_simple(int n, T* a, T* b, T* c) {
    glass::block::elementwise_sub(n, a, b, c);
}

template <typename T> __global__ void k_elementwise_mult_cg(int n, T* a, T* b, T* c) {
    glass::cgrps::elementwise_mult(n, a, b, c);
}
template <typename T> __global__ void k_elementwise_mult_simple(int n, T* a, T* b, T* c) {
    glass::block::elementwise_mult(n, a, b, c);
}

template <typename T> __global__ void k_elementwise_abs_cg(int n, T* a, T* b) {
    glass::cgrps::elementwise_abs(n, a, b);
}
template <typename T> __global__ void k_elementwise_abs_simple(int n, T* a, T* b) {
    glass::block::elementwise_abs(n, a, b);
}

template <typename T> __global__ void k_elementwise_max_cg(int n, T* a, T* b, T* c) {
    glass::cgrps::elementwise_max(n, a, b, c);
}
template <typename T> __global__ void k_elementwise_max_simple(int n, T* a, T* b, T* c) {
    glass::block::elementwise_max(n, a, b, c);
}

template <typename T> __global__ void k_elementwise_min_cg(int n, T* a, T* b, T* c) {
    glass::cgrps::elementwise_min(n, a, b, c);
}
template <typename T> __global__ void k_elementwise_min_simple(int n, T* a, T* b, T* c) {
    glass::block::elementwise_min(n, a, b, c);
}

// ── comparison / logic / scalar elementwise (cg + simple) ───────────────────
#define EW3(NAME) \
  template <typename T> __global__ void k_##NAME##_cg(int n, T* a, T* b, T* c)     { glass::cgrps::NAME(n,a,b,c); } \
  template <typename T> __global__ void k_##NAME##_simple(int n, T* a, T* b, T* c) { glass::block::NAME(n,a,b,c); }
EW3(elementwise_less_than)
EW3(elementwise_more_than)
EW3(elementwise_less_than_or_eq)
EW3(elementwise_and)
template <typename T> __global__ void k_elementwise_not_cg(int n, T* a, T* c)     { glass::cgrps::elementwise_not(n,a,c); }
template <typename T> __global__ void k_elementwise_not_simple(int n, T* a, T* c) { glass::block::elementwise_not(n,a,c); }
#define EWS(NAME) \
  template <typename T> __global__ void k_##NAME##_cg(int n, T* a, T b, T* c)     { glass::cgrps::NAME(n,a,b,c); } \
  template <typename T> __global__ void k_##NAME##_simple(int n, T* a, T b, T* c) { glass::block::NAME(n,a,b,c); }
EWS(elementwise_mult_scalar)
EWS(elementwise_max_scalar)
EWS(elementwise_min_scalar)
// less_than_scalar has no cgrps variant — simple only.
template <typename T> __global__ void k_elementwise_less_than_scalar_simple(int n, T* a, T b, T* c) { glass::block::elementwise_less_than_scalar(n,a,b,c); }

template <typename T> __global__ void k_prefix_sum_excl_cg(int n, T* x, T* out) {
    glass::block::prefix_sum_exclusive(x, out, n);
}
template <typename T> __global__ void k_prefix_sum_excl_simple(int n, T* x, T* out) {
    glass::block::prefix_sum_exclusive(x, out, n);
}

template <typename T> __global__ void k_prefix_sum_incl_cg(int n, T* x, T* out) {
    glass::block::prefix_sum_inclusive(x, out, n);
}
template <typename T> __global__ void k_prefix_sum_incl_simple(int n, T* x, T* out) {
    glass::block::prefix_sum_inclusive(x, out, n);
}

// ─── dot_strided kernels (compile-time N, SX, SY; per-thread, no reduction) ──
// x has N*SX elements, y has N*SY elements; result = sum(x[i*SX]*y[i*SY]).
// Launch with 1 thread — the operation is intentionally not block-parallel.
#define DEFINE_DOT_STRIDED_KERNEL(N, SX, SY)                                           \
    template <typename T> __global__ void k_dot_strided_##N##_##SX##_##SY(T* x, T* y, T* out) { \
        glass::block::dot_strided<T, N, SX, SY>(x, y, out);                               \
    }
DEFINE_DOT_STRIDED_KERNEL(4, 4, 1)
DEFINE_DOT_STRIDED_KERNEL(6, 1, 1)
DEFINE_DOT_STRIDED_KERNEL(6, 6, 1)
DEFINE_DOT_STRIDED_KERNEL(6, 6, 6)

// ─── dot_strided_coalesced kernels (block-cooperative, coalesced loads) ──────
// Block-wide reduction sibling of dot_strided: same result, launched <<<1,T>>>.
// Also a reference per-thread dot_strided kernel that writes from thread 0 only,
// so the test can assert numerical equivalence for a large stride.
#define DEFINE_DOT_COALESCED_KERNEL(N, SX, SY)                                          \
    template <typename T> __global__ void k_dot_coalesced_##N##_##SX##_##SY(T* x, T* y, T* out,  \
                                                      T* scratch) {                 \
        glass::block::dot_strided_coalesced<T, N, SX, SY>(x, y, out, scratch);            \
    }                                                                                    \
    template <typename T> __global__ void k_dot_strided_ref_##N##_##SX##_##SY(T* x, T* y, T* out){\
        uint32_t r = threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y;\
        T v = glass::block::dot_strided<T, N, SX, SY>(x, y);                           \
        if (r == 0) *out = v;                                                           \
    }
DEFINE_DOT_COALESCED_KERNEL(64, 64, 64)
DEFINE_DOT_COALESCED_KERNEL(256, 256, 1)

// ─── helpers ─────────────────────────────────────────────────────────────────

static int THREADS = 256;

static bool is_cg(const char* v)     { return strcmp(v, "cg") == 0; }
static bool is_simple(const char* v) { return strcmp(v, "simple") == 0; }
static bool is_lm(const char* v)     { return strcmp(v, "simple_lm") == 0; }
static bool is_hs(const char* v)     { return strcmp(v, "simple_hs") == 0; }
static bool is_warp(const char* v)   { return strcmp(v, "warp") == 0; }

// ─── main ────────────────────────────────────────────────────────────────────

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <op> <cg|simple|simple_lm|simple_hs|warp> <threads> <n> [args...] [files...]\n", argv[0]);
        return 1;
    }
    const char* op  = argv[1];
    const char* ver = argv[2];
    // Runtime block size: argv[3] is <threads>. Splice it out of argv so every
    // op handler below keeps its historical argument indices (n at argv[3], ...).
    THREADS = atoi(argv[3]);
    if (THREADS < 1) { fprintf(stderr, "bad thread count %d\n", THREADS); return 1; }
    for (int i = 3; i + 1 < argc; i++) argv[i] = argv[i + 1];
    argc--;
    int n = atoi(argv[3]);

    // Inter-warp scratch for the *_fast reductions and dot_strided_coalesced:
    // ceil(threads/32) elements of T (see glass::reduce_fast_scratch_bytes).
    T* d_scratch;
    cudaMalloc(&d_scratch, glass::block::reduce_fast_scratch_bytes<T>(THREADS));
    cudaMemset(d_scratch, 0, glass::block::reduce_fast_scratch_bytes<T>(THREADS));

    if (strcmp(op, "axpy") == 0) {
        T alpha = atof(argv[4]);
        T* dx = read_device_vec_as<T>(argv[5], n);
        T* dy = read_device_vec_as<T>(argv[6], n);
        if (is_cg(ver))     k_axpy_cg<T><<<1, THREADS>>>(n, alpha, dx, dy);
        else                k_axpy_simple<T><<<1, THREADS>>>(n, alpha, dx, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, n);

    } else if (strcmp(op, "axpy3") == 0) {
        // Out-of-place overload: z = alpha*x + y (x, y untouched).
        T alpha = atof(argv[4]);
        T* dx = read_device_vec_as<T>(argv[5], n);
        T* dy = read_device_vec_as<T>(argv[6], n);
        T* dz = alloc_device_vec_as<T>(n);
        if (is_cg(ver))     k_axpy3_cg<T><<<1, THREADS>>>(n, alpha, dx, dy, dz);
        else                k_axpy3_simple<T><<<1, THREADS>>>(n, alpha, dx, dy, dz);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dz, n);

    } else if (strcmp(op, "axpby") == 0) {
        T alpha = atof(argv[4]);
        T beta  = atof(argv[5]);
        T* dx = read_device_vec_as<T>(argv[6], n);
        T* dy = read_device_vec_as<T>(argv[7], n);
        T* dz = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_axpby_cg<T><<<1, THREADS>>>(n, alpha, dx, beta, dy, dz);
        else             k_axpby_simple<T><<<1, THREADS>>>(n, alpha, dx, beta, dy, dz);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dz, n);

    } else if (strcmp(op, "copy") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dy = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_copy_cg<T><<<1, THREADS>>>(n, dx, dy);
        else             k_copy_simple<T><<<1, THREADS>>>(n, dx, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dy, n);

    } else if (strcmp(op, "scal") == 0) {
        T alpha = atof(argv[4]);
        T* dx = read_device_vec_as<T>(argv[5], n);
        if (is_cg(ver))  k_scal_cg<T><<<1, THREADS>>>(n, alpha, dx);
        else             k_scal_simple<T><<<1, THREADS>>>(n, alpha, dx);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, n);

    } else if (strcmp(op, "swap") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dy = read_device_vec_as<T>(argv[5], n);
        if (is_cg(ver))  k_swap_cg<T><<<1, THREADS>>>(n, dx, dy);
        else             k_swap_simple<T><<<1, THREADS>>>(n, dx, dy);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, n);
        print_device_vec_as<T>(dy, n);

    } else if (strcmp(op, "dot") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dy = read_device_vec_as<T>(argv[5], n);
        T* dout = alloc_device_vec_as<T>(n);
        if (is_cg(ver)) {
            k_dot_cg<T><<<1, THREADS>>>(n, dx, dy);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dy, 1);
        } else if (is_lm(ver)) {
            k_dot_simple_lm<T><<<1, THREADS>>>(n, dx, dy, dout);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dout, 1);
        } else {
            k_dot_simple_hs<T><<<1, THREADS>>>(n, dx, dy, dout, d_scratch);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dout, 1);
        }

    } else if (strcmp(op, "reduce") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        if (is_cg(ver)) {
            k_reduce_cg<T><<<1, THREADS>>>(n, dx);
        } else if (is_lm(ver)) {
            k_reduce_simple_lm<T><<<1, THREADS>>>(n, dx);
        } else if (is_warp(ver)) {
            k_reduce_warp<T><<<1, 32>>>(n, dx);
        } else {
            k_reduce_simple_hs<T><<<1, THREADS>>>(n, dx, d_scratch);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, 1);

    } else if (strcmp(op, "reduce_partial") == 0) {
        T* dx  = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(1);
        if (is_warp(ver)) {
            k_reduce_partial_warp<T><<<1, 32>>>(n, dx, dout);
        } else {
            k_reduce_partial_hs<T><<<1, THREADS>>>(n, dx, dout, d_scratch);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "reduce_min_partial") == 0) {
        T* dx  = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(1);
        k_reduce_min_partial_hs<T><<<1, THREADS>>>(n, dx, dout, d_scratch);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "nrm2") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        if (is_cg(ver)) {
            k_nrm2_cg<T><<<1, THREADS>>>(n, dx);
        } else if (is_lm(ver)) {
            k_nrm2_simple_lm<T><<<1, THREADS>>>(n, dx);
        } else {
            k_nrm2_simple_hs<T><<<1, THREADS>>>(n, dx, d_scratch);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, 1);

    } else if (strcmp(op, "infnorm") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        if (is_cg(ver))  k_infnorm_cg<T><<<1, THREADS>>>(n, dx);
        else             k_infnorm_simple<T><<<1, THREADS>>>(n, dx);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, 1);

    } else if (strcmp(op, "vector_norm") == 0) {
        // Non-destructive norm: prints out[0] on line 1 and the (untouched)
        // input vector on line 2 so the driver can assert a is not clobbered.
        T* da = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(n);   // lowmem/default use out as length-n scratch
        if (is_lm(ver)) {
            k_vector_norm_simple_lm<T><<<1, THREADS>>>(n, da, dout);
        } else if (is_hs(ver)) {
            k_vector_norm_simple_hs<T><<<1, THREADS>>>(n, da, dout, d_scratch);
        } else {
            k_vector_norm_simple<T><<<1, THREADS>>>(n, da, dout);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);
        print_device_vec_as<T>(da, n);

    } else if (strcmp(op, "asum") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(n);
        if (is_cg(ver)) {
            k_asum_cg<T><<<1, THREADS>>>(n, dx, dout);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dout, 1);
        } else if (is_lm(ver)) {
            k_asum_simple_lm<T><<<1, THREADS>>>(n, dx, dout);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dout, 1);
        } else {
            k_asum_simple_hs<T><<<1, THREADS>>>(n, dx, d_scratch);
            cudaDeviceSynchronize();
            print_device_vec_as<T>(dx, 1);
        }

    } else if (strcmp(op, "clip") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dl = read_device_vec_as<T>(argv[5], n);
        T* du = read_device_vec_as<T>(argv[6], n);
        if (is_cg(ver))  k_clip_cg<T><<<1, THREADS>>>(n, dx, dl, du);
        else             k_clip_simple<T><<<1, THREADS>>>(n, dx, dl, du);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, n);

    } else if (strcmp(op, "set_const") == 0) {
        T alpha = atof(argv[4]);
        T* dx = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_set_const_cg<T><<<1, THREADS>>>(n, alpha, dx);
        else             k_set_const_simple<T><<<1, THREADS>>>(n, alpha, dx);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, n);

    } else if (strcmp(op, "set_identity") == 0) {
        T* dA = alloc_device_vec_as<T>(n * n);
        if (is_cg(ver))  k_loadIdentity_cg<T><<<1, THREADS>>>(n, dA);
        else             k_loadIdentity_simple<T><<<1, THREADS>>>(n, dA);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);

    } else if (strcmp(op, "reduced_tree32") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 32);
        k_tree32<T><<<1, 1>>>(dx);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dx, 1);

    } else if (strcmp(op, "add_identity_partial") == 0) {
        T alpha = atof(argv[4]);
        int dc = atoi(argv[5]);
        T* dA = read_device_vec_as<T>(argv[6], n * n);
        k_addIp_simple<T><<<1, THREADS>>>(n, alpha, dc, dA);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);

    } else if (strcmp(op, "add_identity") == 0) {
        T alpha = atof(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], n * n);
        if (is_cg(ver))  k_addI_cg<T><<<1, THREADS>>>(n, alpha, dA);
        else             k_addI_simple<T><<<1, THREADS>>>(n, alpha, dA);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);

    } else if (strcmp(op, "transpose") == 0) {
        int m = atoi(argv[4]);
        T* dA = read_device_vec_as<T>(argv[5], n * m);
        T* dB = alloc_device_vec_as<T>(n * m);
        if (is_cg(ver))  k_transpose_cg<T><<<1, THREADS>>>(n, m, dA, dB);
        else             k_transpose_simple<T><<<1, THREADS>>>(n, m, dA, dB);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dB, n * m);

    } else if (strcmp(op, "elementwise_add") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_add_cg<T><<<1, THREADS>>>(n, da, db, dc);
        else             k_elementwise_add_simple<T><<<1, THREADS>>>(n, da, db, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

    } else if (strcmp(op, "elementwise_sub") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_sub_cg<T><<<1, THREADS>>>(n, da, db, dc);
        else             k_elementwise_sub_simple<T><<<1, THREADS>>>(n, da, db, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

    } else if (strcmp(op, "elementwise_mult") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_mult_cg<T><<<1, THREADS>>>(n, da, db, dc);
        else             k_elementwise_mult_simple<T><<<1, THREADS>>>(n, da, db, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

    } else if (strcmp(op, "elementwise_abs") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_abs_cg<T><<<1, THREADS>>>(n, da, db);
        else             k_elementwise_abs_simple<T><<<1, THREADS>>>(n, da, db);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(db, n);

    } else if (strcmp(op, "elementwise_max") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_max_cg<T><<<1, THREADS>>>(n, da, db, dc);
        else             k_elementwise_max_simple<T><<<1, THREADS>>>(n, da, db, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

    } else if (strcmp(op, "elementwise_min") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* db = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_min_cg<T><<<1, THREADS>>>(n, da, db, dc);
        else             k_elementwise_min_simple<T><<<1, THREADS>>>(n, da, db, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

#define EW3_DISPATCH(NAME) \
    } else if (strcmp(op, #NAME) == 0) { \
        T* da = read_device_vec_as<T>(argv[4], n); \
        T* db = read_device_vec_as<T>(argv[5], n); \
        T* dc = alloc_device_vec_as<T>(n); \
        if (is_cg(ver))  k_##NAME##_cg<T><<<1, THREADS>>>(n, da, db, dc); \
        else             k_##NAME##_simple<T><<<1, THREADS>>>(n, da, db, dc); \
        cudaDeviceSynchronize(); \
        print_device_vec_as<T>(dc, n);
    EW3_DISPATCH(elementwise_less_than)
    EW3_DISPATCH(elementwise_more_than)
    EW3_DISPATCH(elementwise_less_than_or_eq)
    EW3_DISPATCH(elementwise_and)

    } else if (strcmp(op, "elementwise_not") == 0) {
        T* da = read_device_vec_as<T>(argv[4], n);
        T* dc = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_elementwise_not_cg<T><<<1, THREADS>>>(n, da, dc);
        else             k_elementwise_not_simple<T><<<1, THREADS>>>(n, da, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

#define EWS_DISPATCH(NAME) \
    } else if (strcmp(op, #NAME) == 0) { \
        T scalar = atof(argv[4]); \
        T* da = read_device_vec_as<T>(argv[5], n); \
        T* dc = alloc_device_vec_as<T>(n); \
        if (is_cg(ver))  k_##NAME##_cg<T><<<1, THREADS>>>(n, da, scalar, dc); \
        else             k_##NAME##_simple<T><<<1, THREADS>>>(n, da, scalar, dc); \
        cudaDeviceSynchronize(); \
        print_device_vec_as<T>(dc, n);
    EWS_DISPATCH(elementwise_mult_scalar)
    EWS_DISPATCH(elementwise_max_scalar)
    EWS_DISPATCH(elementwise_min_scalar)

    } else if (strcmp(op, "elementwise_less_than_scalar") == 0) {
        T scalar = atof(argv[4]);
        T* da = read_device_vec_as<T>(argv[5], n);
        T* dc = alloc_device_vec_as<T>(n);
        k_elementwise_less_than_scalar_simple<T><<<1, THREADS>>>(n, da, scalar, dc);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dc, n);

    } else if (strcmp(op, "prefix_sum_excl") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_prefix_sum_excl_cg<T><<<1, THREADS>>>(n, dx, dout);
        else             k_prefix_sum_excl_simple<T><<<1, THREADS>>>(n, dx, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, n);

    } else if (strcmp(op, "prefix_sum_incl") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], n);
        T* dout = alloc_device_vec_as<T>(n);
        if (is_cg(ver))  k_prefix_sum_incl_cg<T><<<1, THREADS>>>(n, dx, dout);
        else             k_prefix_sum_incl_simple<T><<<1, THREADS>>>(n, dx, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, n);

    } else if (strcmp(op, "dot_strided_4_4_1") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 4 * 4);  // x: N*SX = 16 elements
        T* dy = read_device_vec_as<T>(argv[5], 4 * 1);  // y: N*SY = 4 elements
        T* dout = alloc_device_vec_as<T>(1);
        k_dot_strided_4_4_1<T><<<1, 1>>>(dx, dy, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "dot_strided_6_1_1") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 6 * 1);  // x: 6 elements
        T* dy = read_device_vec_as<T>(argv[5], 6 * 1);  // y: 6 elements
        T* dout = alloc_device_vec_as<T>(1);
        k_dot_strided_6_1_1<T><<<1, 1>>>(dx, dy, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "dot_strided_6_6_1") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 6 * 6);  // x: N*SX = 36 elements
        T* dy = read_device_vec_as<T>(argv[5], 6 * 1);  // y: N*SY = 6 elements
        T* dout = alloc_device_vec_as<T>(1);
        k_dot_strided_6_6_1<T><<<1, 1>>>(dx, dy, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "dot_strided_6_6_6") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 6 * 6);  // x: N*SX = 36 elements
        T* dy = read_device_vec_as<T>(argv[5], 6 * 6);  // y: N*SY = 36 elements
        T* dout = alloc_device_vec_as<T>(1);
        k_dot_strided_6_6_6<T><<<1, 1>>>(dx, dy, dout);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "dot_coalesced_64_64_64") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 64 * 64);
        T* dy = read_device_vec_as<T>(argv[5], 64 * 64);
        T* dout = alloc_device_vec_as<T>(1);
        if (is_simple(ver)) {
            k_dot_strided_ref_64_64_64<T><<<1, THREADS>>>(dx, dy, dout);
        } else {
            k_dot_coalesced_64_64_64<T><<<1, THREADS>>>(dx, dy, dout, d_scratch);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else if (strcmp(op, "dot_coalesced_256_256_1") == 0) {
        T* dx = read_device_vec_as<T>(argv[4], 256 * 256);
        T* dy = read_device_vec_as<T>(argv[5], 256 * 1);
        T* dout = alloc_device_vec_as<T>(1);
        if (is_simple(ver)) {
            k_dot_strided_ref_256_256_1<T><<<1, THREADS>>>(dx, dy, dout);
        } else {
            k_dot_coalesced_256_256_1<T><<<1, THREADS>>>(dx, dy, dout, d_scratch);
        }
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dout, 1);

    } else {
        fprintf(stderr, "Unknown op: %s\n", op);
        return 1;
    }

    cudaFree(d_scratch);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
