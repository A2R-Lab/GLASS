// test_trsv.cu — dispatch glass::trsv / glass::trmv and print the result.
// Usage: ./test_trsv [--f64] <trsv|trmv> <threads> <n> <lower> <unit> <trans> <A.bin> <x.bin>
// A leading --f64 selects double (operand files stay float32).
//   A.bin : n*n floats (column-major triangular matrix)
//   x.bin : n   floats (rhs for trsv / input vector for trmv)
//   lower/unit/trans : 0 or 1
// trsv solves op(A) x = b in place; trmv computes x = op(A) x in place.
// Prints one line: the resulting x vector.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

// bool → enum translators for the flag-templated test kernels
__host__ __device__ constexpr glass::block::FillMode FM(bool lower) { return lower ? glass::block::FillMode::Lower : glass::block::FillMode::Upper; }
__host__ __device__ constexpr glass::block::Diag     DG(bool unit)  { return unit ? glass::block::Diag::Unit : glass::block::Diag::NonUnit; }


// ── trsv kernels (templated over the 3 flags) ─────────────────────────────────
template <typename T, bool LOWER, bool UNIT, bool TRANSPOSE>
__global__ void k_trsv(uint32_t n, const T* A, T* x) {
    glass::block::trsv<T, FM(LOWER), DG(UNIT), TRANSPOSE>(n, A, x);
}

// ── trmv in-place kernels (templated over the 3 flags) ────────────────────────
template <typename T, bool LOWER, bool UNIT, bool TRANSPOSE>
__global__ void k_trmv(uint32_t n, const T* A, T* x) {
    extern __shared__ char scratch_raw[];
    T* scratch = reinterpret_cast<T*>(scratch_raw);
    glass::block::trmv<T, FM(LOWER), DG(UNIT), TRANSPOSE>(n, A, x, scratch);
}

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 9) {
        fprintf(stderr,
            "Usage: %s [--f64] <trsv|trmv> <threads> <n> <lower> <unit> <trans> "
            "<A.bin> <x.bin>\n", argv[0]);
        return 1;
    }
    const char* op    = argv[1];
    int threads       = atoi(argv[2]);
    int n             = atoi(argv[3]);
    int lower         = atoi(argv[4]);
    int unit          = atoi(argv[5]);
    int trans         = atoi(argv[6]);
    const char* A_path = argv[7];
    const char* x_path = argv[8];

    T* dA = read_device_vec_as<T>(A_path, n * n);
    T* dx = read_device_vec_as<T>(x_path, n);

    bool is_trmv = (strcmp(op, "trmv") == 0);

    // dispatch over the 8 (lower,unit,trans) flag combos.
#define DISPATCH(L, U, TR)                                                       \
    if (lower == (L) && unit == (U) && trans == (TR)) {                          \
        if (is_trmv)                                                             \
            k_trmv<T, (L), (U), (TR)><<<1, threads, n * sizeof(T)>>>(            \
                (uint32_t)n, dA, dx);                                            \
        else                                                                     \
            k_trsv<T, (L), (U), (TR)><<<1, threads>>>((uint32_t)n, dA, dx);      \
    }

    DISPATCH(0, 0, 0)
    else DISPATCH(0, 0, 1)
    else DISPATCH(0, 1, 0)
    else DISPATCH(0, 1, 1)
    else DISPATCH(1, 0, 0)
    else DISPATCH(1, 0, 1)
    else DISPATCH(1, 1, 0)
    else DISPATCH(1, 1, 1)
    else { fprintf(stderr, "bad flags\n"); return 1; }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    print_device_vec_as<T>(dx, n);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
