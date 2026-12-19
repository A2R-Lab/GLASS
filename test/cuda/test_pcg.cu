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
__global__ void k_checked(T* x, const T* S, const T* Pinv, const T* b, int cap,
                          T rel, T abs_tol, int* report) {
    // Same two-block launch for all fixtures; neighbor has independent inputs.
    constexpr int SS = 2, KP = 3, V = (KP + 2)*SS, M = KP*3*SS*SS;
    const int i = blockIdx.x;
    extern __shared__ double aligned_scratch[];
    auto result = glass::block::pcg_checked<T, SS, KP>(
        x+i*V, S+i*M, Pinv+i*M, b+i*V, reinterpret_cast<T*>(aligned_scratch),
        cap, rel, abs_tol);
    __shared__ glass::pcg_result leader;
    if (!threadIdx.x) leader = result;
    __syncthreads();
    const int disagree = __syncthreads_or(result.status != leader.status ||
                                          result.iterations != leader.iterations);
    if (!threadIdx.x) {
        report[2*i] = disagree ? -1 : static_cast<int>(result.status);
        report[2*i+1] = result.iterations;
    }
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

    const bool checked = strcmp(argv[1], "checked") == 0;
    const int batch = checked ? 2 : 1;
    T* dS    = read_device_vec_as<T>(S_path, batch*band_n);
    T* dPinv = read_device_vec_as<T>(Pinv_path, batch*band_n);
    T* db    = read_device_vec_as<T>(b_path, batch*VEC);
    if (checked) {
        if (argc != 13 || SS != 2 || KP != 3) return 1;
        T* x = read_device_vec_as<T>(argv[12], batch*VEC);
        int* report;
        if (cudaMalloc(&report, 4*sizeof(int)) != cudaSuccess) return 1;
        k_checked<T><<<2, threads, glass::pcg_scratch_bytes<T,2,3>(threads)>>>(
            x, dS, dPinv, db, max_iters, rel_tol, abs_tol, report);
        int h[4];
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h, report, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        print_device_vec_as<T>(x, batch*VEC);
        printf("%d %d %d %d\n", h[0], h[1], h[2], h[3]);
        return 0;
    }
    T* dx = argc == 13 ? read_device_vec_as<T>(argv[12], VEC)
                       : alloc_device_vec_as<T>(VEC);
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
