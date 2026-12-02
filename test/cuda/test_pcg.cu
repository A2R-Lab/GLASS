// test_pcg.cu — dispatch glass::pcg and print the solution + iters.
// Usage: ./test_pcg [--f64] solve simple <SS> <KP> <threads> <max_iters> <rel_tol> <abs_tol>
//                    <S.bin> <Pinv.bin> <b.bin>
//   S.bin, Pinv.bin : KP * 3*SS*SS floats ([L|D|R] row-major strips)
//   b.bin           : (KP+2)*SS floats (padded rhs)
// A leading --f64 selects double (operand files stay float32).
// Prints two lines: the padded solution x, then the iteration count.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

template <typename T, uint32_t SS, uint32_t KP>
__global__ void k_pcg(T* __restrict__ x, T* __restrict__ S, T* __restrict__ Pinv,
                      T* __restrict__ b, int max_iters, T rel_tol, T abs_tol,
                      int* d_iters) {
    extern __shared__ char s_raw[];
    T* s_mem = reinterpret_cast<T*>(s_raw);
    uint32_t it = 0;
    glass::block::pcg<T, SS, KP>(x, S, Pinv, b, s_mem,
        (uint32_t)max_iters, rel_tol, abs_tol, &it);
    if (threadIdx.x == 0) *d_iters = (int)it;
}

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 12) {
        fprintf(stderr,
            "Usage: %s solve simple <SS> <KP> <threads> <max_iters> <rel_tol> "
            "<abs_tol> <S.bin> <Pinv.bin> <b.bin>\n", argv[0]);
        return 1;
    }
    int   SS        = atoi(argv[3]);
    int   KP        = atoi(argv[4]);
    int   threads   = atoi(argv[5]);
    int   max_iters = atoi(argv[6]);
    T     rel_tol   = (T)atof(argv[7]);
    T     abs_tol   = (T)atof(argv[8]);
    const char* S_path    = argv[9];
    const char* Pinv_path = argv[10];
    const char* b_path    = argv[11];

    int VEC    = (KP + 2) * SS;
    int band_n = KP * 3 * SS * SS;

    T* dS    = read_device_vec_as<T>(S_path, band_n);
    T* dPinv = read_device_vec_as<T>(Pinv_path, band_n);
    T* db    = read_device_vec_as<T>(b_path, VEC);
    T* dx    = alloc_device_vec_as<T>(VEC);          // zero initial guess
    int*   d_iters;
    cudaMalloc(&d_iters, sizeof(int));

    size_t smem = 0;
#define DISPATCH(SS_, KP_)                                                        \
    if (SS == SS_ && KP == KP_) {                                                 \
        smem = (size_t)glass::block::pcg_scratch_bytes<T, SS_, KP_>((uint32_t)threads); \
        k_pcg<T, SS_, KP_><<<1, threads, smem>>>(dx, dS, dPinv, db,              \
            max_iters, rel_tol, abs_tol, d_iters);                               \
    }

    DISPATCH(2, 3)
    else DISPATCH(6, 4)
    else { fprintf(stderr, "unsupported size %d,%d\n", SS, KP); return 1; }

    cudaDeviceSynchronize();
    print_device_vec_as<T>(dx, VEC);
    int h_iters = 0;
    cudaMemcpy(&h_iters, d_iters, sizeof(int), cudaMemcpyDeviceToHost);
    printf("%d\n", h_iters);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
