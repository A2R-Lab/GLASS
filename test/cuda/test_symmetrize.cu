// test_symmetrize.cu — dispatch glass::symmetrize (block / warp / cgrps),
// in-place A := 0.5*(A + Aᵀ), and print the result.
//
// Usage:
//   sym [--f64] <surface> <THREADS> <n> <ct> <A.bin>   -> A (n*n, column-major)
//     --f64   : instantiate in double (prints %.17g); default float (%.8g).
//               The operand file stays float32, widened exactly.
//     surface : block | warp | cgrps
//     ct      : 0 = runtime-n overload, 1 = compile-time <T, N> overload
//               (cgrps has runtime only; ct is ignored there)
//   n ∈ {1, 4, 7, 16}.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

enum { SURF_BLOCK = 0, SURF_WARP = 1, SURF_CGRPS = 2 };

template <typename T, int SURF, uint32_t N, bool CT>
__global__ void k_sym(uint32_t n, T* A) {
    if constexpr (SURF == SURF_BLOCK) {
        if constexpr (CT) glass::block::symmetrize<T, N>(A);
        else              glass::block::symmetrize<T>(n, A);
    } else if constexpr (SURF == SURF_WARP) {
        if constexpr (CT) glass::warp::symmetrize<T, N>(A);
        else              glass::warp::symmetrize<T>(n, A);
    } else {
        glass::cgrps::symmetrize<T>(n, A);
    }
}

template <typename T, uint32_t N>
static void launch(int surf, int th, bool ct, uint32_t n, T* dA) {
    if (surf == SURF_BLOCK) {
        if (ct) k_sym<T, SURF_BLOCK, N, true><<<1, th>>>(n, dA);
        else    k_sym<T, SURF_BLOCK, N, false><<<1, th>>>(n, dA);
    } else if (surf == SURF_WARP) {
        if (ct) k_sym<T, SURF_WARP, N, true><<<1, th>>>(n, dA);
        else    k_sym<T, SURF_WARP, N, false><<<1, th>>>(n, dA);
    } else {
        k_sym<T, SURF_CGRPS, N, false><<<1, th>>>(n, dA);
    }
}

#define SYM_SHAPES(_) _(1) _(4) _(7) _(16)

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <block|warp|cgrps> <threads> <n> <ct> <A.bin>\n", argv[0]);
        return 1;
    }
    int surf = (strcmp(argv[1], "warp") == 0) ? SURF_WARP
             : (strcmp(argv[1], "cgrps") == 0) ? SURF_CGRPS : SURF_BLOCK;
    int th = atoi(argv[2]);
    uint32_t n = atoi(argv[3]);
    bool ct = atoi(argv[4]) != 0;
    T* dA = read_device_vec_as<T>(argv[5], n * n);

    bool ok = false;
    #define DS(NN) if (!ok && n == NN) { launch<T, NN>(surf, th, ct, n, dA); ok = true; }
    SYM_SHAPES(DS)
    #undef DS
    if (!ok) { fprintf(stderr, "bad shape n=%u\n", n); return 1; }

    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "err %s\n", cudaGetErrorString(e)); return 1; }
    print_device_vec_as<T>(dA, n * n);
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
