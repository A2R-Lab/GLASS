// test_congruence.cu — dispatch glass::congruence_sym / glass::bilinear
// and glass::congruence_accum (block / warp) and print the result.
//
// Usage (a leading --f64 selects double; operand files stay float32, alpha/beta
// are parsed as T):
//   cong <surface> <THREADS> <N> <Kdim> <ACC> <alpha> <beta> <X> <M> <Q>   -> Q (Kdim*Kdim)
//   bil  <surface> <THREADS> <N> <P> <Qd> <ACC> <alpha> <beta> <X> <M> <Y> <R> -> R (P*Qd)
//   cacc <surface> <THREADS> <P> <Q> <ACC> <alpha> <beta> <G> <M> <C>       -> C (P*P)
//     surface : block | warp | cgrps   (X,M,Y,Q,R column-major)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "helpers.cuh"
#include "../../glass-cgrps.cuh"

enum { SURF_BLOCK = 0, SURF_WARP = 1, SURF_CGRPS = 2 };

template <typename T, int SURF, uint32_t N, uint32_t Kdim, bool ACC>
__global__ void k_cong(T alpha, const T* X, const T* M, T beta, T* Q) {
    extern __shared__ char st_raw[];
    T* st = reinterpret_cast<T*>(st_raw);
    if (SURF == SURF_BLOCK)      glass::block::congruence_sym<T, N, Kdim, ACC>(alpha, X, M, beta, Q, st);
    else if (SURF == SURF_WARP)  glass::warp::congruence_sym<T, N, Kdim, ACC>(alpha, X, M, beta, Q, st);
    else                         glass::cgrps::congruence_sym<T, N, Kdim, ACC>(alpha, X, M, beta, Q, st);
}

template <typename T, int SURF, uint32_t N, uint32_t P, uint32_t Qd, bool ACC>
__global__ void k_bil(T alpha, const T* X, const T* M, const T* Y, T beta, T* R) {
    extern __shared__ char st_raw[];
    T* st = reinterpret_cast<T*>(st_raw);
    if (SURF == SURF_BLOCK)      glass::block::bilinear<T, N, P, Qd, ACC>(alpha, X, M, Y, beta, R, st);
    else if (SURF == SURF_WARP)  glass::warp::bilinear<T, N, P, Qd, ACC>(alpha, X, M, Y, beta, R, st);
    else                         glass::cgrps::bilinear<T, N, P, Qd, ACC>(alpha, X, M, Y, beta, R, st);
}

template <typename T, uint32_t N, uint32_t Kdim>
static void launch_cong(int surf, int th, bool acc, T al, const T* dX, const T* dM, T be, T* dQ) {
    int sm = N * Kdim * sizeof(T);
    if (acc) {
        if (surf==SURF_BLOCK) k_cong<T,SURF_BLOCK,N,Kdim,true><<<1,th,sm>>>(al,dX,dM,be,dQ);
        else if (surf==SURF_WARP) k_cong<T,SURF_WARP,N,Kdim,true><<<1,th,sm>>>(al,dX,dM,be,dQ);
        else k_cong<T,SURF_CGRPS,N,Kdim,true><<<1,th,sm>>>(al,dX,dM,be,dQ);
    } else {
        if (surf==SURF_BLOCK) k_cong<T,SURF_BLOCK,N,Kdim,false><<<1,th,sm>>>(al,dX,dM,be,dQ);
        else if (surf==SURF_WARP) k_cong<T,SURF_WARP,N,Kdim,false><<<1,th,sm>>>(al,dX,dM,be,dQ);
        else k_cong<T,SURF_CGRPS,N,Kdim,false><<<1,th,sm>>>(al,dX,dM,be,dQ);
    }
}

template <typename T, int SURF, uint32_t P, uint32_t Q, bool ACC>
__global__ void k_cacc(T alpha, const T* G, const T* M, T beta, T* C) {
    extern __shared__ char st_raw[];
    T* st = reinterpret_cast<T*>(st_raw);
    if (SURF == SURF_WARP) glass::warp::congruence_accum<T, P, Q, ACC>(alpha, G, M, beta, C, st);
    else                   glass::block::congruence_accum<T, P, Q, ACC>(alpha, G, M, beta, C, st);
}

template <typename T, uint32_t P, uint32_t Q>
static void launch_cacc(int surf, int th, bool acc, T al, const T* dG, const T* dM, T be, T* dC) {
    int sm = glass::block::congruence_accum_scratch_bytes<T,P,Q>();
    if (acc) {
        if (surf==SURF_WARP) k_cacc<T,SURF_WARP,P,Q,true><<<1,th,sm>>>(al,dG,dM,be,dC);
        else                 k_cacc<T,SURF_BLOCK,P,Q,true><<<1,th,sm>>>(al,dG,dM,be,dC);
    } else {
        if (surf==SURF_WARP) k_cacc<T,SURF_WARP,P,Q,false><<<1,th,sm>>>(al,dG,dM,be,dC);
        else                 k_cacc<T,SURF_BLOCK,P,Q,false><<<1,th,sm>>>(al,dG,dM,be,dC);
    }
}

template <typename T, uint32_t N, uint32_t P, uint32_t Qd>
static void launch_bil(int surf, int th, bool acc, T al, const T* dX, const T* dM, const T* dY, T be, T* dR) {
    int sm = N * Qd * sizeof(T);
    if (acc) {
        if (surf==SURF_BLOCK) k_bil<T,SURF_BLOCK,N,P,Qd,true><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
        else if (surf==SURF_WARP) k_bil<T,SURF_WARP,N,P,Qd,true><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
        else k_bil<T,SURF_CGRPS,N,P,Qd,true><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
    } else {
        if (surf==SURF_BLOCK) k_bil<T,SURF_BLOCK,N,P,Qd,false><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
        else if (surf==SURF_WARP) k_bil<T,SURF_WARP,N,P,Qd,false><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
        else k_bil<T,SURF_CGRPS,N,P,Qd,false><<<1,th,sm>>>(al,dX,dM,dY,be,dR);
    }
}

#define CONG_SHAPES(_) _(14,21) _(8,8) _(5,3) _(7,14) _(33,5) _(64,3) _(14,14) _(3,4)
#define BIL_SHAPES(_)  _(14,7,21) _(8,5,3) _(5,5,5) _(33,4,6) _(7,14,7)
// congruence_accum: G is P×Q, M is Q×Q, C is P×P (GATO B·R⁻¹·Bᵀ shapes).
#define CACC_SHAPES(_) _(5,3) _(14,7) _(7,7) _(8,4) _(6,5) _(3,3)

template <typename T>
static int run(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "need op\n"); return 1; }
    const char* op = argv[1];
    int surf = (strcmp(argv[2],"warp")==0)?SURF_WARP:(strcmp(argv[2],"cgrps")==0)?SURF_CGRPS:SURF_BLOCK;
    int th = atoi(argv[3]);

    if (strcmp(op,"cong")==0) {
        uint32_t N=atoi(argv[4]), Kdim=atoi(argv[5]); bool acc=atoi(argv[6])!=0;
        T al= (T)atof(argv[7]), be= (T)atof(argv[8]);
        T* dX=read_device_vec_as<T>(argv[9], N*Kdim);
        T* dM=read_device_vec_as<T>(argv[10], N*N);
        T* dQ=read_device_vec_as<T>(argv[11], Kdim*Kdim);
        bool ok=false;
        #define DC(NN,KK) if(!ok&&N==NN&&Kdim==KK){launch_cong<T,NN,KK>(surf,th,acc,al,dX,dM,be,dQ);ok=true;}
        CONG_SHAPES(DC)
        #undef DC
        if(!ok){fprintf(stderr,"bad cong shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize();
        if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        print_device_vec_as<T>(dQ, Kdim*Kdim);
    } else if (strcmp(op,"bil")==0) {
        uint32_t N=atoi(argv[4]), P=atoi(argv[5]), Qd=atoi(argv[6]); bool acc=atoi(argv[7])!=0;
        T al= (T)atof(argv[8]), be= (T)atof(argv[9]);
        T* dX=read_device_vec_as<T>(argv[10], N*P);
        T* dM=read_device_vec_as<T>(argv[11], N*N);
        T* dY=read_device_vec_as<T>(argv[12], N*Qd);
        T* dR=read_device_vec_as<T>(argv[13], P*Qd);
        bool ok=false;
        #define DB(NN,PP,QQ) if(!ok&&N==NN&&P==PP&&Qd==QQ){launch_bil<T,NN,PP,QQ>(surf,th,acc,al,dX,dM,dY,be,dR);ok=true;}
        BIL_SHAPES(DB)
        #undef DB
        if(!ok){fprintf(stderr,"bad bil shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize();
        if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        print_device_vec_as<T>(dR, P*Qd);
    } else if (strcmp(op,"cacc")==0) {
        uint32_t P=atoi(argv[4]), Q=atoi(argv[5]); bool acc=atoi(argv[6])!=0;
        T al= (T)atof(argv[7]), be= (T)atof(argv[8]);
        T* dG=read_device_vec_as<T>(argv[9], P*Q);
        T* dM=read_device_vec_as<T>(argv[10], Q*Q);
        T* dC=read_device_vec_as<T>(argv[11], P*P);
        bool ok=false;
        #define DA(PP,QQ) if(!ok&&P==PP&&Q==QQ){launch_cacc<T,PP,QQ>(surf,th,acc,al,dG,dM,be,dC);ok=true;}
        CACC_SHAPES(DA)
        #undef DA
        if(!ok){fprintf(stderr,"bad cacc shape\n");return 1;}
        cudaError_t e=cudaDeviceSynchronize();
        if(e!=cudaSuccess){fprintf(stderr,"err %s\n",cudaGetErrorString(e));return 1;}
        print_device_vec_as<T>(dC, P*P);
    } else { fprintf(stderr,"bad op\n"); return 1; }
    return 0;
}

int main(int argc, char** argv) {
    return glass_test_pop_f64(argc, argv) ? run<double>(argc, argv) : run<float>(argc, argv);
}
