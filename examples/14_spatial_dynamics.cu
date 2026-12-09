// 14_spatial_dynamics.cu — one link of recursive Newton-Euler inverse dynamics.
//
// Build: nvcc -std=c++17 -arch=sm_75 -I.. 14_spatial_dynamics.cu -o spatial_dynamics && ./spatial_dynamics
//
// Rigid-body dynamics algorithms are sweeps over links, and each link applies
// the same few 6-D operations. This example runs the full step for one link,
// one block per (link, sample) pair:
//
//   v     = X v_parent + s qd                    motion_transform_mul, axpy
//   a     = X a_parent + s qdd + v x (s qd)      motion_transform_mul, axpy, motion_cross_mul
//   f     = I a + v x* (I v)                     spatial_inertia_mul, force_cross_mul
//   tau   = s . f
//   f_par = X^T f                                force_transform_mul<INVERSE>
//
// Every operation is fused: the 6x6 transform, inertia and cross-product
// matrices are never formed. The host check does form them, in double, from
// their definitions, so it also checks the conventions:
//   spatial vectors are angular-first, [omega; v] and [n; f];
//   X is carried as (E, r), E the rotation parent->link, r the link origin in
//   the parent frame, X = [[E, 0], [-E [r]x, E]];
//   the inertia is the 10 parameters [m, h(3), Ixx, Ixy, Ixz, Iyy, Iyz, Izz],
//   h = m c, with the rotational inertia taken about the link origin.
// A second kernel builds the cross-product matrices and multiplies with gemv;
// it must agree with the fused form.

#include "glass.cuh"
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int P = 512;   // (link, sample) pairs

// Per-problem input record: E(9) r(3) pi(10) s(6) vp(6) ap(6) qd qdd = 42 floats.
constexpr int REC = 42;
// Per-problem output record: f(6) f_par(6) tau = 13 floats.
constexpr int OUT = 13;

__global__ void k_link(const float* in, float* out) {
    __shared__ float v[6], a[6], Iv[6], f[6];
    const float *E = in + REC*blockIdx.x, *r = E + 9, *pi = r + 3, *s = pi + 10,
                *vp = s + 6, *ap = vp + 6;
    const float qd = ap[6], qdd = ap[7];
    float *o = out + OUT*blockIdx.x;

    glass::block::motion_transform_mul<float>(1.f, E, r, vp, 0.f, v);       // v = X v_parent
    glass::block::axpy<float, 6>(qd, const_cast<float*>(s), v);            //   + s qd
    glass::block::motion_transform_mul<float>(1.f, E, r, ap, 0.f, a);       // a = X a_parent
    glass::block::axpy<float, 6>(qdd, const_cast<float*>(s), a);           //   + s qdd
    glass::block::motion_cross_mul<float, -1, true>(qd, v, s, 1.f, a);      //   + v x (s qd)
    glass::block::spatial_inertia_mul<float>(1.f, pi, a, 0.f, f);           // f = I a
    glass::block::spatial_inertia_mul<float>(1.f, pi, v, 0.f, Iv);
    glass::block::force_cross_mul<float, true>(1.f, v, Iv, 1.f, f);         //   + v x* (I v)
    glass::block::force_transform_mul<float, true>(1.f, E, r, f, 0.f, o + 6);   // f_par = X^T f
    if (threadIdx.x < 6) o[threadIdx.x] = f[threadIdx.x];
    if (threadIdx.x == 0) {
        float tau = 0.f;
        for (int i = 0; i < 6; i++) tau += s[i]*f[i];
        o[12] = tau;
    }
}

// The cross products two ways: fused, and as a 6x6 followed by gemv.
__global__ void k_cross_fused(const float* in, float* y, float* fo) {
    const float *s = in + REC*blockIdx.x + 22, *vp = s + 6, *ap = vp + 6;
    glass::block::motion_cross_mul<float>(1.f, vp, s, 0.f, y + 6*blockIdx.x);
    glass::block::force_cross_mul<float>(1.f, vp, ap, 0.f, fo + 6*blockIdx.x);
}
__global__ void k_cross_composed(const float* in, float* y, float* fo) {
    __shared__ float M[36], F[36];
    const float *s = in + REC*blockIdx.x + 22, *vp = s + 6, *ap = vp + 6;
    glass::block::motion_cross<float>(vp, M);
    glass::block::force_cross<float>(vp, F);
    glass::block::gemv<float, 6, 6>(1.f, M, s, 0.f, y + 6*blockIdx.x);
    glass::block::gemv<float, 6, 6>(1.f, F, ap, 0.f, fo + 6*blockIdx.x);
}

// ── host reference, double, dense 6x6 matrices (row r, column c at [r][c]) ──
static void skew(const double* x, double S[3][3]) {
    S[0][0] = 0;     S[0][1] = -x[2]; S[0][2] = x[1];
    S[1][0] = x[2];  S[1][1] = 0;     S[1][2] = -x[0];
    S[2][0] = -x[1]; S[2][1] = x[0];  S[2][2] = 0;
}
static void mv(const double A[6][6], const double* x, double* y) {
    for (int i = 0; i < 6; i++) { y[i] = 0; for (int j = 0; j < 6; j++) y[i] += A[i][j]*x[j]; }
}
static void reference(const float* in, double* out) {
    double E[3][3], r[3], pi[10], s[6], vp[6], ap[6];
    for (int c = 0; c < 3; c++) for (int k = 0; k < 3; k++) E[k][c] = in[k + 3*c];   // column-major
    for (int i = 0; i < 3; i++)  r[i]  = in[9 + i];
    for (int i = 0; i < 10; i++) pi[i] = in[12 + i];
    for (int i = 0; i < 6; i++) { s[i] = in[22 + i]; vp[i] = in[28 + i]; ap[i] = in[34 + i]; }
    const double qd = in[40], qdd = in[41];

    double X[6][6] = {}, rx[3][3];
    skew(r, rx);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        X[i][j] = X[3 + i][3 + j] = E[i][j];
        for (int k = 0; k < 3; k++) X[3 + i][j] -= E[i][k]*rx[k][j];
    }
    double I[6][6] = {}, hx[3][3];
    skew(pi + 1, hx);
    const double IO[3][3] = {{pi[4], pi[5], pi[6]}, {pi[5], pi[7], pi[8]}, {pi[6], pi[8], pi[9]}};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        I[i][j] = IO[i][j]; I[i][3 + j] = hx[i][j]; I[3 + i][j] = hx[j][i];
        I[3 + i][3 + j] = (i == j) ? pi[0] : 0.0;
    }
    double v[6], a[6], t[6], sqd[6];
    mv(X, vp, v); mv(X, ap, a);
    for (int i = 0; i < 6; i++) { sqd[i] = s[i]*qd; v[i] += sqd[i]; a[i] += s[i]*qdd; }
    double crm[6][6] = {}, wx[3][3], lx[3][3];        // v x = [[wx, 0], [vx, wx]]
    skew(v, wx); skew(v + 3, lx);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        crm[i][j] = crm[3 + i][3 + j] = wx[i][j]; crm[3 + i][j] = lx[i][j];
    }
    mv(crm, sqd, t);
    for (int i = 0; i < 6; i++) a[i] += t[i];
    double Iv[6], f[6];
    mv(I, a, f); mv(I, v, Iv);
    for (int i = 0; i < 6; i++)                        // v x* = -(v x)^T
        for (int j = 0; j < 6; j++) f[i] -= crm[j][i]*Iv[j];
    double tau = 0;
    for (int i = 0; i < 6; i++) {
        out[i] = f[i]; tau += s[i]*f[i];
        out[6 + i] = 0;
        for (int j = 0; j < 6; j++) out[6 + i] += X[j][i]*f[j];   // X^T f
    }
    out[12] = tau;
}

int main() {
    static float hin[P*REC];
    for (int p = 0; p < P; p++) {
        float* in = hin + REC*p;
        auto rnd = [&](int k) { return (float)((int)(((unsigned)(p*REC + k)*2654435761u >> 8) % 2000) - 1000)/1000.f; };
        // E from a unit quaternion, so it is a rotation
        double q[4], n = 0;
        for (int i = 0; i < 4; i++) { q[i] = rnd(i) + (i == 3 ? 0.3 : 0.0); n += q[i]*q[i]; }
        n = sqrt(n);
        const double x = q[0]/n, y = q[1]/n, z = q[2]/n, w = q[3]/n;
        const double R[3][3] = {{1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)},
                                {2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)},
                                {2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)}};
        for (int c = 0; c < 3; c++) for (int k = 0; k < 3; k++) in[k + 3*c] = (float)R[k][c];
        for (int i = 0; i < 3; i++) in[9 + i] = 0.4f*rnd(4 + i);
        // inertia: mass, h = m c, I_O = I_C + m (c.c 1 - c c^T) with a diagonal I_C
        const float m = 2.f + rnd(7), c[3] = {0.1f*rnd(8), 0.1f*rnd(9), 0.1f*rnd(10)};
        const float Ic[3] = {0.05f + 0.02f*rnd(11), 0.06f + 0.02f*rnd(12), 0.04f + 0.02f*rnd(13)};
        const float cc = c[0]*c[0] + c[1]*c[1] + c[2]*c[2];
        in[12] = m;
        for (int i = 0; i < 3; i++) in[13 + i] = m*c[i];
        in[16] = Ic[0] + m*(cc - c[0]*c[0]); in[17] = -m*c[0]*c[1]; in[18] = -m*c[0]*c[2];
        in[19] = Ic[1] + m*(cc - c[1]*c[1]); in[20] = -m*c[1]*c[2];
        in[21] = Ic[2] + m*(cc - c[2]*c[2]);
        for (int i = 0; i < 6; i++) in[22 + i] = (i == p % 6) ? 1.f : 0.f;    // a revolute or prismatic axis
        for (int i = 0; i < 12; i++) in[28 + i] = 2.f*rnd(14 + i);            // v_parent, a_parent
        in[40] = 3.f*rnd(26); in[41] = 5.f*rnd(27);
    }

    float *din, *dout, *dy1, *df1, *dy2, *df2;
    CUDA_OK(cudaMalloc(&din, sizeof(hin))); CUDA_OK(cudaMalloc(&dout, P*OUT*sizeof(float)));
    CUDA_OK(cudaMalloc(&dy1, P*6*sizeof(float))); CUDA_OK(cudaMalloc(&df1, P*6*sizeof(float)));
    CUDA_OK(cudaMalloc(&dy2, P*6*sizeof(float))); CUDA_OK(cudaMalloc(&df2, P*6*sizeof(float)));
    CUDA_OK(cudaMemcpy(din, hin, sizeof(hin), cudaMemcpyHostToDevice));

    k_link<<<P, 32>>>(din, dout);
    CUDA_OK(cudaGetLastError());
    k_cross_fused<<<P, 32>>>(din, dy1, df1);
    CUDA_OK(cudaGetLastError());
    k_cross_composed<<<P, 32>>>(din, dy2, df2);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

    static float out[P*OUT], y1[P*6], y2[P*6], f1[P*6], f2[P*6];
    CUDA_OK(cudaMemcpy(out, dout, sizeof(out), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(y1, dy1, sizeof(y1), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(y2, dy2, sizeof(y2), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(f1, df1, sizeof(f1), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(f2, df2, sizeof(f2), cudaMemcpyDeviceToHost));

    // relative error of the link step against the dense double reference
    float link_err = 0.f;
    for (int p = 0; p < P; p++) {
        double ref[OUT];
        reference(hin + REC*p, ref);
        for (int i = 0; i < OUT; i++)
            link_err = nan_max(link_err, (float)(fabs(out[OUT*p + i] - ref[i])/(1.0 + fabs(ref[i]))));
    }
    float cross_err = 0.f;
    for (int i = 0; i < P*6; i++) {
        cross_err = nan_max(cross_err, fabsf(y1[i] - y2[i]));
        cross_err = nan_max(cross_err, fabsf(f1[i] - f2[i]));
    }
    printf("link step vs dense reference: max relative error %.3g\n", link_err);
    printf("fused vs composed cross products: max |diff| %.3g\n", cross_err);
    const bool ok = link_err < 1e-4f && cross_err < 1e-5f;
    printf("%s\n", ok ? "PASS" : "FAIL");
    cudaFree(din); cudaFree(dout); cudaFree(dy1); cudaFree(df1); cudaFree(dy2); cudaFree(df2);
    return ok ? 0 : 1;
}
