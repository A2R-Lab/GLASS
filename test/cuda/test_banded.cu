// test_banded.cu — dispatch glass::bdmv and print the results.
// A leading --f64 selects double (operand files stay float32).
// Usage: ./test_banded [--f64] <bdmv|bdmv_dual> simple <BS> <NBR> <threads> <mat.bin> <vec.bin>
//   mat.bin : NBR * 3*BS*BS floats ([L|D|R] row-major strips, one per block-row)
//   vec.bin : (NBR+2)*BS floats (padded; leading/trailing BS pad blocks zeroed)
// Prints the padded output (one line); bdmv_dual prints two identical lines.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

template <typename T, uint32_t BS, uint32_t NBR>
__global__ void k_bdmv(T* out, T* mat, T* vec) {
    glass::block::bdmv<T, NBR, BS>(out, mat, vec);
}
template <typename T, uint32_t BS, uint32_t NBR>
__global__ void k_bdmv_dual(T* o1, T* o2, T* mat, T* vec) {
    glass::block::bdmv<T, NBR, BS>(o1, o2, mat, vec);
}

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr,
            "Usage: %s <bdmv|bdmv_dual> simple <BS> <NBR> <threads> <mat.bin> <vec.bin>\n",
            argv[0]);
        return 1;
    }
    const char* op  = argv[1];
    int BS      = atoi(argv[3]);
    int NBR     = atoi(argv[4]);
    int threads = atoi(argv[5]);
    const char* mat_path = argv[6];
    const char* vec_path = argv[7];

    int mat_n = NBR * 3 * BS * BS;
    int vec_n = (NBR + 2) * BS;
    bool dual = strcmp(op, "bdmv_dual") == 0;

    T* d_mat  = read_device_vec_as<T>(mat_path, mat_n);
    T* d_vec  = read_device_vec_as<T>(vec_path, vec_n);
    T* d_out  = alloc_device_vec_as<T>(vec_n);                  // padded, zero-init
    T* d_out2 = dual ? alloc_device_vec_as<T>(vec_n) : nullptr;

#define DISPATCH(BS_, NBR_)                                                        \
    if (BS == BS_ && NBR == NBR_) {                                                \
        if (dual) k_bdmv_dual<T, BS_, NBR_><<<1, threads>>>(d_out, d_out2,         \
                                                            d_mat, d_vec);         \
        else      k_bdmv<T, BS_, NBR_><<<1, threads>>>(d_out, d_mat, d_vec);       \
    }

    DISPATCH(2, 3)
    else DISPATCH(6, 4)
    else { fprintf(stderr, "unsupported size %d,%d\n", BS, NBR); return 1; }

    cudaDeviceSynchronize();
    print_device_vec_as<T>(d_out, vec_n);
    if (dual) print_device_vec_as<T>(d_out2, vec_n);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
