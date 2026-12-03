// test_ldlt.cu — dispatch glass::ldlt / glass::ldlt_solve and print results.
//
// Usage (a leading --f64 selects double; operand files stay float32):
//   ./test_ldlt ldlt        <n> <threads> <pivot> <A.bin>
//       Factors the symmetric n x n matrix A (column-major) in place and prints
//       the n*n factored buffer (diagonal = D, strict-lower = unit-L; a 2x2
//       pivot block keeps its off-diagonal D21 in the subdiagonal slot). When
//       <pivot> != 0, a SECOND line is printed: the n recorded pivot entries
//       piv[0..n-1] (signed ints — negative marks a 2x2 block, see ldlt.cuh),
//       so the test can rebuild P and block-D for the
//       L@D@L.T == P A Pᵀ reconstruction check.
//
//   ./test_ldlt ldlt_solve  <n> <threads> <pivot> <A.bin> <b.bin>
//       Factors A (pivoted if <pivot> != 0) then solves A x = b and prints x.
//
// A.bin : n*n float32 (column-major). b.bin : n float32.
// <pivot> : 0 = non-pivoted (piv = nullptr), 1 = Bunch-Kaufman 1x1/2x2 pivoting.
// Scratch is allocated as ldlt_scratch_bytes<T>(n) = (n+1) elements (used by the
// pivot path's argmax scans).

#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

template <typename T>
__global__ void k_ldlt(uint32_t n, T* A, T* s_temp, int pivot, int32_t* piv) {
    glass::block::ldlt<T>(n, A, s_temp, pivot != 0, pivot != 0 ? piv : nullptr);
}

template <typename T>
__global__ void k_ldlt_solve(uint32_t n, T* A, T* s_temp, T* b,
                             int pivot, int32_t* piv) {
    glass::block::ldlt<T>(n, A, s_temp, pivot != 0, pivot != 0 ? piv : nullptr);
    glass::block::ldlt_solve<T>(n, A, b, pivot != 0 ? piv : nullptr);
}

// ─── warp forms (compile-time N, non-pivoted) ─────────────────────────────────
template <typename T, uint32_t N, bool CHECK>
__global__ void k_ldlt_warp(T* A, int* s_fail, int* s_inertia) {
    glass::warp::ldlt<T, N, CHECK>(A, s_fail, s_inertia);
}
template <typename T, uint32_t N>
__global__ void k_ldlt_solve_warp(T* A, T* b) {
    glass::warp::ldlt<T, N>(A);
    glass::warp::ldlt_solve<T, N>(A, b);
}

// Print n device int32 values (the pivot array) as space-separated ints,
// from the host (device printf's FIFO truncates long outputs on Jetson).
static void print_piv(const int32_t* d, int n) {
    std::vector<int32_t> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) {
        printf("%d", h[i]);
        if (i < n - 1) printf(" ");
    }
    printf("\n");
}

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr,
            "Usage: %s [--f64] <ldlt|ldlt_solve> <n> <threads> <pivot> <A.bin> [b.bin]\n",
            argv[0]);
        return 1;
    }
    const char* op = argv[1];
    int n       = atoi(argv[2]);
    int threads = atoi(argv[3]);
    int pivot   = atoi(argv[4]);
    const char* A_path = argv[5];

    T* dA     = read_device_vec_as<T>(A_path, n * n);
    T* dscr;    cudaMalloc(&dscr, glass::block::ldlt_scratch_bytes<T>((uint32_t)n));
    int32_t* dpiv; cudaMalloc(&dpiv, n * sizeof(int32_t));

    if (strcmp(op, "ldlt") == 0) {
        k_ldlt<T><<<1, threads>>>((uint32_t)n, dA, dscr, pivot, dpiv);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);
        if (pivot) {
            print_piv(dpiv, n);
            cudaDeviceSynchronize();
        }
    } else if (strcmp(op, "ldlt_solve") == 0) {
        if (argc < 7) { fprintf(stderr, "ldlt_solve needs <b.bin>\n"); return 1; }
        T* db = read_device_vec_as<T>(argv[6], n);
        k_ldlt_solve<T><<<1, threads>>>((uint32_t)n, dA, dscr, db, pivot, dpiv);
        cudaDeviceSynchronize();
        print_device_vec_as<T>(db, n);
    } else if (strcmp(op, "ldlt_warp") == 0) {
        // factor only; prints n*n factored buffer (D diag, unit-L strict-lower).
#define MAC(N) k_ldlt_warp<T,N,false><<<1,threads>>>(dA, nullptr, nullptr)
        switch (n) { case 3:MAC(3);break; case 4:MAC(4);break; case 5:MAC(5);break;
                     case 6:MAC(6);break; case 7:MAC(7);break; case 8:MAC(8);break;
                     default: fprintf(stderr,"warp ldlt: n must be 3..8\n"); return 1; }
#undef MAC
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);
    } else if (strcmp(op, "ldlt_warp_check") == 0) {
        // CHECK path: prints factor (line 1), then "s_fail pos neg zero" (line 2).
        int *d_fail, *d_inertia;
        cudaMalloc(&d_fail, sizeof(int)); cudaMalloc(&d_inertia, 3*sizeof(int));
#define MAC(N) k_ldlt_warp<T,N,true><<<1,threads>>>(dA, d_fail, d_inertia)
        switch (n) { case 3:MAC(3);break; case 4:MAC(4);break; case 5:MAC(5);break;
                     case 6:MAC(6);break; case 7:MAC(7);break; case 8:MAC(8);break;
                     default: fprintf(stderr,"warp ldlt: n must be 3..8\n"); return 1; }
#undef MAC
        cudaDeviceSynchronize();
        print_device_vec_as<T>(dA, n * n);
        int h_fail, h_in[3];
        cudaMemcpy(&h_fail, d_fail, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_in, d_inertia, 3*sizeof(int), cudaMemcpyDeviceToHost);
        printf("%d %d %d %d\n", h_fail, h_in[0], h_in[1], h_in[2]);
    } else if (strcmp(op, "ldlt_solve_warp") == 0) {
        if (argc < 7) { fprintf(stderr, "ldlt_solve_warp needs <b.bin>\n"); return 1; }
        T* db = read_device_vec_as<T>(argv[6], n);
#define MAC(N) k_ldlt_solve_warp<T,N><<<1,threads>>>(dA, db)
        switch (n) { case 3:MAC(3);break; case 4:MAC(4);break; case 5:MAC(5);break;
                     case 6:MAC(6);break; case 7:MAC(7);break; case 8:MAC(8);break;
                     default: fprintf(stderr,"warp ldlt: n must be 3..8\n"); return 1; }
#undef MAC
        cudaDeviceSynchronize();
        print_device_vec_as<T>(db, n);
    } else {
        fprintf(stderr, "unknown op %s\n", op);
        return 1;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
