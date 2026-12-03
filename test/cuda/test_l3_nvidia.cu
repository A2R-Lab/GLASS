// test_l3_nvidia.cu — exercise glass::nvidia 1D-launch SIMT batched GEMMs.
//
// Usage (a leading --f64 instantiates every routine in double; operand files
// stay float32 and are widened exactly, output is printed %.17g):
//   ./test_l3_nvidia [--f64] gemm_batched_1d_<M>x<N>x<K>_b<BATCH>_<col|row>  <alpha> <beta>  A.bin B.bin C.bin
//   ./test_l3_nvidia [--f64] gemm_strided_batched_1d_<M>x<N>x<K>_b<BATCH>    <alpha> <beta>  Ashared.bin B.bin C.bin
//   ./test_l3_nvidia [--f64] l1_cub_<N> simple x.bin y.bin
//       CUB-backed nvidia::block:: reduce / dot / nrm2 at N in {4, 64, 300},
//       launched with exactly 256 threads; prints "<sum> <dot> <nrm2>".
//
// All matrices are passed flat. For col-major layout, an M×K matrix is written
// in column-major order. For batched cases, BATCH copies are concatenated.
//
// Output: stdout — full result vector(s), space-separated.

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "helpers.cuh"
#include "../../glass-nvidia.cuh"

// This binary deliberately compiles without MathDx flags. The explicit
// cuSOLVERDx thread surface must disappear cleanly while SIMT NVIDIA helpers
// remain available.
static_assert(GLASS_HAVE_CUSOLVERDX_THREAD == 0,
              "MathDx thread API unexpectedly enabled in the optional-dependency build");

static constexpr int TC = 32;

// Scratch queries are host constexpr APIs. Instantiate them in host context;
// calling them from a device compile-canary requires relaxed constexpr and can
// silently turn this otherwise core SIMT test binary into an optional skip.
[[maybe_unused]] constexpr auto block_reduce_scratch_query =
    glass::nvidia::block::reduce_scratch_bytes<float>();
[[maybe_unused]] constexpr auto warp_reduce_scratch_query =
    glass::nvidia::warp::warp_reduce_scratch_bytes<float>();

// Compile coverage for the remaining CUB/query overloads. This kernel is not
// launched; focused tests below provide the numerical GPU oracles.
__global__ void compile_nvidia_query_contracts(bool run, float* p) {
    if (!run) return;
    glass::nvidia::block::reduce<float, 4>(p, p);
    glass::nvidia::block::nrm2<float, 4>(p, p, p);
}

// ─── gemm_batched_1d kernels (col-major) ─────────────────────────────────────
template <typename T, int M_, int N_, int K_, int BATCH_>
__global__ void k_batched_1d(T alpha, T** A, T** B, T beta, T** C) {
    glass::nvidia::block::gemm_batched_1d<T, M_, N_, K_, BATCH_, TC>(alpha, A, B, beta, C);
}

template <typename T, int M_, int N_, int K_, int BATCH_>
__global__ void k_batched_1d_rowmajor(T alpha, T** A, T** B, T beta, T** C) {
    glass::nvidia::block::gemm_batched_1d<T, M_, N_, K_, BATCH_, TC,
        glass::nvidia::block::layout::row_major,
        glass::nvidia::block::layout::row_major,
        glass::nvidia::block::layout::row_major>(alpha, A, B, beta, C);
}

// ─── gemm_strided_batched_1d kernels ─────────────────────────────────────────
template <typename T, int M_, int N_, int K_, int BATCH_>
__global__ void k_strided_1d(T alpha, T* A_shared, T* B, T beta, T* C) {
    glass::nvidia::block::gemm_strided_batched_1d<T, M_, N_, K_, BATCH_, TC>(
        alpha, A_shared, B, beta, C);
}

// Non-default strides: B and C have padding between batches (B_STRIDE > K*N,
// C_STRIDE > M*N). Exercises the * b * STRIDE indexing inside the kernel.
template <typename T, int M_, int N_, int K_, int BATCH_, int B_STRIDE_, int C_STRIDE_>
__global__ void k_strided_1d_padded(T alpha, T* A_shared, T* B, T beta, T* C) {
    glass::nvidia::block::gemm_strided_batched_1d<T, M_, N_, K_, BATCH_, TC,
                                            B_STRIDE_, C_STRIDE_>(
        alpha, A_shared, B, beta, C);
}

// ─── helpers ────────────────────────────────────────────────────────────────
// Build BATCH-length pointer arrays on host, copy to device, return device ptr.
template <typename T>
static T** build_ptr_array(T* base, int batch, int per) {
    T* h_ptrs[64];
    if (batch > 64) { fprintf(stderr, "BATCH > 64 not supported in test\n"); exit(1); }
    for (int b = 0; b < batch; b++) h_ptrs[b] = base + b * per;
    T** d_ptrs;
    cudaMalloc(&d_ptrs, batch * sizeof(T*));
    cudaMemcpy(d_ptrs, h_ptrs, batch * sizeof(T*), cudaMemcpyHostToDevice);
    return d_ptrs;
}

// Dispatch one (M, N, K, BATCH) gemm_batched_1d.
// argv layout (matches conftest.py run_op):
//   [1]=op  [2]=version  [3]=alpha  [4]=beta  [5]=A.bin  [6]=B.bin  [7]=C.bin
template <typename T, int M_, int N_, int K_, int BATCH_>
static void do_batched(int argc, char** argv, bool row_major) {
    T alpha = (T)atof(argv[3]);
    T beta  = (T)atof(argv[4]);
    // Standard convention: A is M×K, B is K×N, C is M×N.
    T* dA = read_device_vec_as<T>(argv[5], BATCH_ * M_ * K_);
    T* dB = read_device_vec_as<T>(argv[6], BATCH_ * K_ * N_);
    T* dC = read_device_vec_as<T>(argv[7], BATCH_ * M_ * N_);

    T** dA_ptrs = build_ptr_array(dA, BATCH_, M_ * K_);
    T** dB_ptrs = build_ptr_array(dB, BATCH_, K_ * N_);
    T** dC_ptrs = build_ptr_array(dC, BATCH_, M_ * N_);

    dim3 block(TC * BATCH_, 1, 1);
    if (row_major)
        k_batched_1d_rowmajor<T, M_, N_, K_, BATCH_><<<1, block>>>(alpha, dA_ptrs, dB_ptrs, beta, dC_ptrs);
    else
        k_batched_1d<T, M_, N_, K_, BATCH_><<<1, block>>>(alpha, dA_ptrs, dB_ptrs, beta, dC_ptrs);
    cudaDeviceSynchronize();
    print_device_vec_as<T>(dC, BATCH_ * M_ * N_);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaFree(dA_ptrs); cudaFree(dB_ptrs); cudaFree(dC_ptrs);
}

// Dispatch one (M, N, K, BATCH) gemm_strided_batched_1d (shared A, packed B/C).
// argv layout matches do_batched.
template <typename T, int M_, int N_, int K_, int BATCH_>
static void do_strided(int argc, char** argv) {
    T alpha = (T)atof(argv[3]);
    T beta  = (T)atof(argv[4]);
    // Standard convention: shared A is M×K, each B is K×N, each C is M×N.
    T* dAs = read_device_vec_as<T>(argv[5], M_ * K_);
    T* dB  = read_device_vec_as<T>(argv[6], BATCH_ * K_ * N_);
    T* dC  = read_device_vec_as<T>(argv[7], BATCH_ * M_ * N_);

    dim3 block(TC * BATCH_, 1, 1);
    k_strided_1d<T, M_, N_, K_, BATCH_><<<1, block>>>(alpha, dAs, dB, beta, dC);
    cudaDeviceSynchronize();
    print_device_vec_as<T>(dC, BATCH_ * M_ * N_);

    cudaFree(dAs); cudaFree(dB); cudaFree(dC);
}

// Strided variant with explicit (non-default) B_STRIDE, C_STRIDE.
// Caller passes BATCH_ * B_STRIDE_ B-elements and BATCH_ * C_STRIDE_ C-elements;
// only the first K_*N_ / M_*N_ slots of each batch are used by the kernel
// (padding bytes are read-but-not-written by C and not-read-or-written by B).
template <typename T, int M_, int N_, int K_, int BATCH_, int B_STRIDE_, int C_STRIDE_>
static void do_strided_padded(int argc, char** argv) {
    T alpha = (T)atof(argv[3]);
    T beta  = (T)atof(argv[4]);
    T* dAs = read_device_vec_as<T>(argv[5], M_ * K_);   // shared A is M×K
    T* dB  = read_device_vec_as<T>(argv[6], BATCH_ * B_STRIDE_);
    T* dC  = read_device_vec_as<T>(argv[7], BATCH_ * C_STRIDE_);

    dim3 block(TC * BATCH_, 1, 1);
    k_strided_1d_padded<T, M_, N_, K_, BATCH_, B_STRIDE_, C_STRIDE_>
        <<<1, block>>>(alpha, dAs, dB, beta, dC);
    cudaDeviceSynchronize();
    print_device_vec_as<T>(dC, BATCH_ * C_STRIDE_);

    cudaFree(dAs); cudaFree(dB); cudaFree(dC);
}

// ─── CUB-backed L1 (reduce / dot / nrm2) ─────────────────────────────────────
// blockDim must equal THREADS (256) exactly. Scratch is the CUB TempStorage,
// sized by reduce_scratch_bytes<T, 256>(). x is reduced in place LAST (it
// overwrites x[0]); out = {sum, dot, nrm2}.
template <typename T, int N_>
__global__ void k_l1_cub(T* x, T* y, T* out) {
    extern __shared__ __align__(16) char raw[];
    T* s = reinterpret_cast<T*>(raw);
    glass::nvidia::block::dot<T, N_, 256>(x, y, out + 1, s);
    glass::nvidia::block::nrm2<T, N_, 256>(x, out + 2, s);
    glass::nvidia::block::reduce<T, N_, 256>(x, s);
    if (threadIdx.x == 0) out[0] = x[0];
}

// argv: [1]=op [2]=version [3]=x.bin [4]=y.bin
template <typename T, int N_>
static void do_l1_cub(int argc, char** argv) {
    T* dx = read_device_vec_as<T>(argv[3], N_);
    T* dy = read_device_vec_as<T>(argv[4], N_);
    T* dout = alloc_device_vec_as<T>(3);
    size_t sm = glass::nvidia::block::reduce_scratch_bytes<T, 256>();
    k_l1_cub<T, N_><<<1, 256, sm>>>(dx, dy, dout);
    cudaDeviceSynchronize();
    print_device_vec_as<T>(dout, 3);
    cudaFree(dx); cudaFree(dy); cudaFree(dout);
}

// ─── main ────────────────────────────────────────────────────────────────────
template <typename T>
static int run(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s [--f64] <op> <alpha> <beta> A.bin B.bin C.bin\n", argv[0]);
        return 1;
    }
    const char* op = argv[1];

    // gemm_batched_1d, col-major
    if (!strcmp(op, "gemm_batched_1d_4x4x4_b1_col"))  return do_batched<T,4,4,4,1>(argc, argv, false), 0;
    if (!strcmp(op, "gemm_batched_1d_4x4x4_b4_col"))  return do_batched<T,4,4,4,4>(argc, argv, false), 0;
    if (!strcmp(op, "gemm_batched_1d_6x6x6_b2_col"))  return do_batched<T,6,6,6,2>(argc, argv, false), 0;
    if (!strcmp(op, "gemm_batched_1d_3x5x7_b3_col"))  return do_batched<T,3,5,7,3>(argc, argv, false), 0;
    // gemm_batched_1d, row-major
    if (!strcmp(op, "gemm_batched_1d_4x4x4_b4_row"))  return do_batched<T,4,4,4,4>(argc, argv, true), 0;
    if (!strcmp(op, "gemm_batched_1d_3x5x7_b3_row"))  return do_batched<T,3,5,7,3>(argc, argv, true), 0;

    // gemm_strided_batched_1d, col-major (defaults: B_STRIDE=K*N, C_STRIDE=M*N)
    if (!strcmp(op, "gemm_strided_batched_1d_4x4x4_b1"))  return do_strided<T,4,4,4,1>(argc, argv), 0;
    if (!strcmp(op, "gemm_strided_batched_1d_4x4x4_b4"))  return do_strided<T,4,4,4,4>(argc, argv), 0;
    if (!strcmp(op, "gemm_strided_batched_1d_6x6x6_b2"))  return do_strided<T,6,6,6,2>(argc, argv), 0;
    if (!strcmp(op, "gemm_strided_batched_1d_3x5x7_b3"))  return do_strided<T,3,5,7,3>(argc, argv), 0;

    // Strided variant with non-default (padded) strides. Each batch's B has
    // B_STRIDE elements (only the first K*N used); same for C with C_STRIDE.
    // Format: <op> <alpha> <beta> Ashared.bin B_padded.bin C_padded.bin
    if (!strcmp(op, "gemm_strided_padded_4x4x4_b4_bs24_cs20"))
        return do_strided_padded<T,4,4,4,4,/*B_STRIDE=*/24,/*C_STRIDE=*/20>(argc, argv), 0;
    if (!strcmp(op, "gemm_strided_padded_3x5x7_b3_bs50_cs28"))
        return do_strided_padded<T,3,5,7,3,/*B_STRIDE=*/50,/*C_STRIDE=*/28>(argc, argv), 0;

    // CUB-backed L1: N below, equal-ish to, and above the 256-thread block.
    if (!strcmp(op, "l1_cub_4"))    return do_l1_cub<T, 4>(argc, argv), 0;
    if (!strcmp(op, "l1_cub_64"))   return do_l1_cub<T, 64>(argc, argv), 0;
    if (!strcmp(op, "l1_cub_300"))  return do_l1_cub<T, 300>(argc, argv), 0;

    fprintf(stderr, "Unknown op: %s\n", op);
    return 1;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
