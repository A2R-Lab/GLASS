// test_solve.cu — exercise the posv REGULARIZE/CHECK flags and riccati_gain.
//
// Usage (a leading --f64 selects double; operand files stay float32):
//   posvreg <THREADS> <N> <NRHS> <REG> <rho> <A.bin> <B.bin>   -> "<fail>\n<X (N*NRHS)>"
//   riccati <THREADS> <NX> <NU> <REG> <rho> <P> <A> <B> <R>    -> "<fail>\n<K (NU*NX)>"
//   CHECK is always on (reports s_fail).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass.cuh"

template <typename T, uint32_t N, uint32_t NRHS, bool REG>
__global__ void k_posvreg(T* A, T* B, T rho, int* fail) {
    extern __shared__ char s_raw[];
    T* s = reinterpret_cast<T*>(s_raw);
    T* sA = s; T* sB = s + N*N;
    for (uint32_t i = threadIdx.x; i < N*N; i += blockDim.x) sA[i] = A[i];
    for (uint32_t i = threadIdx.x; i < N*NRHS; i += blockDim.x) sB[i] = B[i];
    __syncthreads();
    glass::block::posv<T, N, NRHS, REG, true>(sA, sB, rho, fail);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < N*NRHS; i += blockDim.x) B[i] = sB[i];
}

template <typename T, uint32_t NX, uint32_t NU, bool REG>
__global__ void k_riccati(const T* P, const T* A, const T* B, const T* R,
                          T* K, T rho, int* fail) {
    extern __shared__ char st_raw[];
    T* st = reinterpret_cast<T*>(st_raw);
    glass::block::riccati_gain<T, NX, NU, REG>(P, A, B, R, K, st, rho, fail);
}

template <typename T, uint32_t NX, uint32_t NU, bool REG>
__global__ void k_riccati_warp(const T* P, const T* A, const T* B, const T* R,
                               T* K, T rho, int* fail) {
    extern __shared__ char st_raw[];
    T* st = reinterpret_cast<T*>(st_raw);
    glass::warp::riccati_gain<T, NX, NU, REG>(P, A, B, R, K, st, rho, fail);
}

#define POSV_SHAPES(_) _(7,7) _(8,5) _(14,7) _(5,1) _(3,3) _(7,14)
#define RIC_SHAPES(_)  _(14,7) _(8,4) _(6,3) _(10,5) _(4,2)

template <typename T>
static int run(int argc, char** argv) {
    const char* op = argv[1];
    int th = atoi(argv[2]);

    if (strcmp(op, "posvreg") == 0) {
        uint32_t N = atoi(argv[3]), NRHS = atoi(argv[4]); bool reg = atoi(argv[5]) != 0;
        T rho = (T)atof(argv[6]);
        T* dA = read_device_vec_as<T>(argv[7], N*N);
        T* dB = read_device_vec_as<T>(argv[8], N*NRHS);
        int* dFail; cudaMalloc(&dFail, sizeof(int));
        int sm = (N*N + N*NRHS) * sizeof(T);
        bool ok = false;
        #define DP(NN,RR) if(!ok && N==NN && NRHS==RR){ \
            if(reg) k_posvreg<T,NN,RR,true><<<1,th,sm>>>(dA,dB,rho,dFail); \
            else    k_posvreg<T,NN,RR,false><<<1,th,sm>>>(dA,dB,rho,dFail); ok=true; }
        POSV_SHAPES(DP)
        #undef DP
        if(!ok){fprintf(stderr,"bad posv shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize();
        if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        int fail; cudaMemcpy(&fail,dFail,sizeof(int),cudaMemcpyDeviceToHost);
        printf("%d\n", fail);
        print_device_vec_as<T>(dB, N*NRHS);
    } else if (strcmp(op, "riccati") == 0 || strcmp(op, "riccati_warp") == 0) {
        bool warp = (strcmp(op, "riccati_warp") == 0);
        uint32_t NX = atoi(argv[3]), NU = atoi(argv[4]); bool reg = atoi(argv[5]) != 0;
        T rho = (T)atof(argv[6]);
        T* dP = read_device_vec_as<T>(argv[7], NX*NX);
        T* dA = read_device_vec_as<T>(argv[8], NX*NX);
        T* dB = read_device_vec_as<T>(argv[9], NX*NU);
        T* dR = read_device_vec_as<T>(argv[10], NU*NU);
        T* dK; cudaMalloc(&dK, NU*NX*sizeof(T));
        int* dFail; cudaMalloc(&dFail, sizeof(int));
        bool ok = false;
        #define DR(XX,UU) if(!ok && NX==XX && NU==UU){ \
            int sm = glass::block::riccati_scratch_bytes<T,XX,UU>(); \
            if(warp){ if(reg) k_riccati_warp<T,XX,UU,true><<<1,32,sm>>>(dP,dA,dB,dR,dK,rho,dFail); \
                      else    k_riccati_warp<T,XX,UU,false><<<1,32,sm>>>(dP,dA,dB,dR,dK,rho,dFail); } \
            else    { if(reg) k_riccati<T,XX,UU,true><<<1,th,sm>>>(dP,dA,dB,dR,dK,rho,dFail); \
                      else    k_riccati<T,XX,UU,false><<<1,th,sm>>>(dP,dA,dB,dR,dK,rho,dFail); } ok=true; }
        RIC_SHAPES(DR)
        if(!ok && !warp && NX==36 && NU==12){
            int sm = glass::block::riccati_scratch_bytes<T,36,12>();
            if(reg) k_riccati<T,36,12,true><<<1,th,sm>>>(dP,dA,dB,dR,dK,rho,dFail);
            else    k_riccati<T,36,12,false><<<1,th,sm>>>(dP,dA,dB,dR,dK,rho,dFail);
            ok=true;
        }
        #undef DR
        if(!ok){fprintf(stderr,"bad riccati shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize();
        if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        int fail; cudaMemcpy(&fail,dFail,sizeof(int),cudaMemcpyDeviceToHost);
        printf("%d\n", fail);
        print_device_vec_as<T>(dK, NU*NX);
    } else { fprintf(stderr,"bad op\n"); return 1; }
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
