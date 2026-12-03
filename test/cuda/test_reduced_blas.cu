// test_reduced_blas.cu — dispatch glass::gemv_reduced / glass::syrk_reduced
// (block / warp / cgrps) and print the result.
//
// Usage (a leading --f64 selects double; operand files stay float32, alpha/beta
// are parsed as T):
//   gemv <surface> <THREADS> <M> <N> <TRANSPOSE> <alpha> <beta> <A> <x> <y>  -> y (TRANSPOSE?N:M)
//   syrk <surface> <THREADS> <ROWS> <COLS> <TRANSPOSE> <alpha> <beta> <A> <C> -> C (OUT*OUT)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

enum { BLOCK = 0, WARP = 1, CGRPS = 2 };

template <typename T, int S, uint32_t M, uint32_t N, bool TR>
__global__ void k_gemv(T al, const T* A, const T* x, T be, T* y) {
    if (S == BLOCK)     glass::block::gemv_reduced<T, M, N, TR>(al, A, x, be, y);
    else if (S == WARP) glass::warp::gemv_reduced<T, M, N, TR>(al, A, x, be, y);
    else                glass::cgrps::gemv_reduced<T, M, N, TR>(al, A, x, be, y);
}
template <typename T, int S, uint32_t R, uint32_t C, bool TR>
__global__ void k_syrk(T al, const T* A, T be, T* Cm) {
    if (S == BLOCK)     glass::block::syrk_reduced<T, R, C, TR>(al, A, be, Cm);
    else if (S == WARP) glass::warp::syrk_reduced<T, R, C, TR>(al, A, be, Cm);
    else                glass::cgrps::syrk_reduced<T, R, C, TR>(al, A, be, Cm);
}

template <typename T, uint32_t M, uint32_t N>
static void gemv_tr(int s, int th, bool tr, T al, const T* A, const T* x, T be, T* y) {
    if (tr) { if(s==BLOCK)k_gemv<T,BLOCK,M,N,true><<<1,th>>>(al,A,x,be,y); else if(s==WARP)k_gemv<T,WARP,M,N,true><<<1,th>>>(al,A,x,be,y); else k_gemv<T,CGRPS,M,N,true><<<1,th>>>(al,A,x,be,y); }
    else    { if(s==BLOCK)k_gemv<T,BLOCK,M,N,false><<<1,th>>>(al,A,x,be,y); else if(s==WARP)k_gemv<T,WARP,M,N,false><<<1,th>>>(al,A,x,be,y); else k_gemv<T,CGRPS,M,N,false><<<1,th>>>(al,A,x,be,y); }
}
template <typename T, uint32_t R, uint32_t C>
static void syrk_tr(int s, int th, bool tr, T al, const T* A, T be, T* Cm) {
    if (tr) { if(s==BLOCK)k_syrk<T,BLOCK,R,C,true><<<1,th>>>(al,A,be,Cm); else if(s==WARP)k_syrk<T,WARP,R,C,true><<<1,th>>>(al,A,be,Cm); else k_syrk<T,CGRPS,R,C,true><<<1,th>>>(al,A,be,Cm); }
    else    { if(s==BLOCK)k_syrk<T,BLOCK,R,C,false><<<1,th>>>(al,A,be,Cm); else if(s==WARP)k_syrk<T,WARP,R,C,false><<<1,th>>>(al,A,be,Cm); else k_syrk<T,CGRPS,R,C,false><<<1,th>>>(al,A,be,Cm); }
}

#define GEMV_SHAPES(_) _(14,14) _(7,21) _(8,3) _(33,5) _(5,33) _(64,3) _(3,7)
#define SYRK_SHAPES(_) _(14,7) _(8,8) _(5,3) _(33,4) _(7,14) _(64,2)

template <typename T>
static int run(int argc, char** argv) {
    const char* op = argv[1];
    int s = (strcmp(argv[2],"warp")==0)?WARP:(strcmp(argv[2],"cgrps")==0)?CGRPS:BLOCK;
    int th = atoi(argv[3]);
    if (strcmp(op,"gemv")==0) {
        uint32_t M=atoi(argv[4]),N=atoi(argv[5]); bool tr=atoi(argv[6])!=0; T al= (T)atof(argv[7]),be= (T)atof(argv[8]);
        uint32_t xl = tr?M:N, yl = tr?N:M;
        T* dA=read_device_vec_as<T>(argv[9],M*N); T* dx=read_device_vec_as<T>(argv[10],xl); T* dy=read_device_vec_as<T>(argv[11],yl);
        bool ok=false;
        #define DG(MM,NN) if(!ok&&M==MM&&N==NN){gemv_tr<T,MM,NN>(s,th,tr,al,dA,dx,be,dy);ok=true;}
        GEMV_SHAPES(DG)
        #undef DG
        if(!ok){fprintf(stderr,"bad gemv shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize(); if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        print_device_vec_as<T>(dy, yl);
    } else if (strcmp(op,"syrk")==0) {
        uint32_t R=atoi(argv[4]),C=atoi(argv[5]); bool tr=atoi(argv[6])!=0; T al= (T)atof(argv[7]),be= (T)atof(argv[8]);
        uint32_t OUT = tr?C:R;
        T* dA=read_device_vec_as<T>(argv[9],R*C); T* dC=read_device_vec_as<T>(argv[10],OUT*OUT);
        bool ok=false;
        #define DS(RR,CC) if(!ok&&R==RR&&C==CC){syrk_tr<T,RR,CC>(s,th,tr,al,dA,be,dC);ok=true;}
        SYRK_SHAPES(DS)
        #undef DS
        if(!ok){fprintf(stderr,"bad syrk shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize(); if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        print_device_vec_as<T>(dC, OUT*OUT);
    } else { fprintf(stderr,"bad op\n"); return 1; }
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
