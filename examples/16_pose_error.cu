// 16_pose_error.cu — end-effector pose error for a batch of goals, one pose per thread.
//
// Build: nvcc -std=c++17 -arch=sm_75 -I.. 16_pose_error.cu -o pose_error && ./pose_error
//
// A goal cost in trajectory optimization or batched inverse kinematics needs the
// error between a current pose and a desired pose. GLASS pins the conventions:
// poses are [p(3); q(4)], the error is [p - p_des; rotation error], the rotation
// error is the step from q_des to q along the shortest path, and the frame it is
// expressed in is a template tag (LOCAL = body frame of q_des, WORLD = world).
//
// The host builds each current pose from a desired pose and a known step
// (dp, phi) in double precision, q = q_des * exp(phi). The kernel must then
// return that step: the LOCAL error is [dp; phi], the WORLD rotation error is
// phi rotated by q_des, quat_angle is |phi|, negating q changes nothing (q and
// -q are the same rotation), and quat_retract(q_des, phi) reproduces q.

#include "glass.cuh"
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int P = 4096;

__global__ void k_pose_error(const float* pose, const float* pose_des, const float* phi,
                             float* e_local, float* angle, float* gaps) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    float cur[7], des[7], step[3];
    for (int i = 0; i < 7; i++) { cur[i] = pose[7*p + i]; des[i] = pose_des[7*p + i]; }
    for (int i = 0; i < 3; i++) step[i] = phi[3*p + i];

    float el[6], ew[6];
    glass::thread::pose_error<float>(cur, des, el);                       // LOCAL, xyzw
    glass::thread::pose_error<float, glass::QuatLayout::xyzw,
                              glass::ErrorFrame::WORLD>(cur, des, ew);
    for (int i = 0; i < 6; i++) e_local[6*p + i] = el[i];
    angle[p] = glass::quat_angle<float>(cur + 3, des + 3);

    // WORLD rotation error = R(q_des) * LOCAL rotation error
    float rot[3], g_world = 0.f;
    glass::thread::quat_rotate<float>(des + 3, el + 3, rot);
    for (int i = 0; i < 3; i++) g_world = nan_max(g_world, fabsf(ew[3 + i] - rot[i]));

    // the stored sign of q does not matter
    float neg[7], en[6], g_flip = 0.f;
    for (int i = 0; i < 3; i++) neg[i] = cur[i];
    for (int i = 3; i < 7; i++) neg[i] = -cur[i];
    glass::thread::pose_error<float>(neg, des, en);
    for (int i = 0; i < 6; i++) g_flip = nan_max(g_flip, fabsf(en[i] - el[i]));

    // the retract is the inverse of the LOCAL error
    float qr[4], g_retract = 0.f;
    glass::thread::quat_retract<float>(des + 3, step, qr);
    for (int i = 0; i < 4; i++) g_retract = nan_max(g_retract, fabsf(qr[i] - cur[3 + i]));

    gaps[3*p] = g_world; gaps[3*p + 1] = g_flip; gaps[3*p + 2] = g_retract;
}

static double unit(unsigned& s) {            // uniform in [-1, 1]
    s = s*1664525u + 1013904223u;
    return (double)(s >> 8) / 8388608.0 - 1.0;
}

int main() {
    static float hpose[P*7], hdes[P*7], hphi[P*3], hdp[P*3];
    unsigned seed = 12345u;
    for (int p = 0; p < P; p++) {
        double pd[3], qd[4], n = 0;
        for (int i = 0; i < 3; i++) pd[i] = unit(seed);
        for (int i = 0; i < 4; i++) { qd[i] = unit(seed) + (i == 3 ? 0.25 : 0.0); n += qd[i]*qd[i]; }
        n = sqrt(n);
        for (int i = 0; i < 4; i++) qd[i] /= n;
        // step: translation up to 0.5, rotation vector with angle in [0.1, 2.5] rad
        double dp[3], ax[3], an = 0;
        for (int i = 0; i < 3; i++) { dp[i] = 0.5*unit(seed); ax[i] = unit(seed) + (i == 0 ? 1e-3 : 0.0); an += ax[i]*ax[i]; }
        an = sqrt(an);
        const double theta = 0.1 + 1.2*(unit(seed) + 1.0);
        double ph[3];
        for (int i = 0; i < 3; i++) ph[i] = theta*ax[i]/an;
        // q = q_des * exp(phi), xyzw, Hamilton product
        const double s = sin(0.5*theta), c = cos(0.5*theta);
        const double ex = s*ax[0]/an, ey = s*ax[1]/an, ez = s*ax[2]/an, ew = c;
        const double x = qd[0], y = qd[1], z = qd[2], w = qd[3];
        const double q[4] = { w*ex + x*ew + y*ez - z*ey,
                              w*ey - x*ez + y*ew + z*ex,
                              w*ez + x*ey - y*ex + z*ew,
                              w*ew - x*ex - y*ey - z*ez };
        for (int i = 0; i < 3; i++) {
            hdes[7*p + i]  = (float)pd[i];
            hpose[7*p + i] = (float)(pd[i] + dp[i]);
            hdp[3*p + i]   = hpose[7*p + i] - hdes[7*p + i];   // the step as stored in float
            hphi[3*p + i]  = (float)ph[i];
        }
        for (int i = 0; i < 4; i++) { hdes[7*p + 3 + i] = (float)qd[i]; hpose[7*p + 3 + i] = (float)q[i]; }
    }

    float *dpose, *ddes, *dphi, *de, *dang, *dgap;
    CUDA_OK(cudaMalloc(&dpose, sizeof(hpose))); CUDA_OK(cudaMalloc(&ddes, sizeof(hdes)));
    CUDA_OK(cudaMalloc(&dphi, sizeof(hphi)));   CUDA_OK(cudaMalloc(&de, P*6*sizeof(float)));
    CUDA_OK(cudaMalloc(&dang, P*sizeof(float))); CUDA_OK(cudaMalloc(&dgap, P*3*sizeof(float)));
    CUDA_OK(cudaMemcpy(dpose, hpose, sizeof(hpose), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ddes, hdes, sizeof(hdes), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dphi, hphi, sizeof(hphi), cudaMemcpyHostToDevice));
    k_pose_error<<<(P + 127)/128, 128>>>(dpose, ddes, dphi, de, dang, dgap);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

    static float e[P*6], ang[P], gap[P*3];
    CUDA_OK(cudaMemcpy(e, de, sizeof(e), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ang, dang, sizeof(ang), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gap, dgap, sizeof(gap), cudaMemcpyDeviceToHost));

    float m_step = 0, m_angle = 0, m_world = 0, m_flip = 0, m_retract = 0;
    for (int p = 0; p < P; p++) {
        double th = 0;
        for (int i = 0; i < 3; i++) {
            m_step = nan_max(m_step, fabsf(e[6*p + i] - hdp[3*p + i]));
            m_step = nan_max(m_step, fabsf(e[6*p + 3 + i] - hphi[3*p + i]));
            th += (double)hphi[3*p + i]*hphi[3*p + i];
        }
        m_angle   = nan_max(m_angle, fabsf(ang[p] - (float)sqrt(th)));
        m_world   = nan_max(m_world, gap[3*p]);
        m_flip    = nan_max(m_flip, gap[3*p + 1]);
        m_retract = nan_max(m_retract, gap[3*p + 2]);
    }
    printf("%d poses: step recovered to %.2e, angle %.2e, world frame %.2e, sign flip %.2e, retract %.2e\n",
           P, m_step, m_angle, m_world, m_flip, m_retract);
    const bool ok = m_step < 1e-5f && m_angle < 1e-5f && m_world < 1e-5f
                 && m_flip < 1e-5f && m_retract < 1e-5f;
    printf("%s\n", ok ? "PASS" : "FAIL");
    cudaFree(dpose); cudaFree(ddes); cudaFree(dphi); cudaFree(de); cudaFree(dang); cudaFree(dgap);
    return ok ? 0 : 1;
}
