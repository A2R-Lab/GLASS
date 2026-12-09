// 17_cone_projection.cu — constraint terms for a constrained trajectory optimizer.
//
// Build: nvcc -std=c++17 -arch=sm_75 -I.. 17_cone_projection.cu -o cone_projection && ./cone_projection
//
// A contact-rich solver carries friction-cone rows (|f_tangential| <= mu f_normal,
// a second-order cone) and interval rows (lo <= g <= hi) on states and controls.
// Both reduce to small per-row operations, run here one row per thread:
//   * `glass::soc_project`: the Euclidean cone projection, used for the
//     multiplier update lambda <- Proj_K(lambda - rho g);
//   * `glass::al_soc_value`, `glass::al_hinge_value`: the augmented-Lagrangian
//     merit value of a cone row and of one inequality side;
//   * `glass::al_interval_value`, `glass::al_interval_grad_hess`,
//     `glass::interval_violation`: value, gradient, Gauss-Newton Hessian and
//     violation of an interval row. An infinite bound is ignored and lo == hi
//     is an equality row;
//   * `glass::relaxed_barrier_interval_value` / `_grad` / `_hess`: the log
//     barrier with a quadratic extension, defined for infeasible points too.
// These are scalar functions that return by value, so the same call is correct
// at block, warp or thread scope.
//
// Checks. Cone: the projection against a host reference, idempotence,
// orthogonality <Proj(w), Proj(w) - w> == 0, and the m = 1 cone value against
// the scalar hinge. Interval and barrier rows: all seven outputs against a host
// reference written in double from the formulas.

#include "glass.cuh"
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include "example_checks.h"

constexpr int P = 2048;    // (row-group, knot) pairs
constexpr int M = 4;       // cone dimension: normal + 3 tangential rows
constexpr float RHO = 1.7f;

__global__ void k_al_step(const float* g, const float* lam, float* proj,
                          float* val, float* hinge_gap, float* idem_gap) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    // multiplier-update projection Π_K(λ − ρg), then project again: the second
    // image must equal the first (idempotence)
    float w[M], pr[M], pr2[M];
    for (int i = 0; i < M; i++) w[i] = lam[M*p + i] - RHO*g[M*p + i];
    glass::thread::soc_project<float>(w, pr, M);
    glass::thread::soc_project<float>(pr, pr2, M);
    float gap = 0.f;
    for (int i = 0; i < M; i++) { proj[M*p + i] = pr[i]; gap = nan_max(gap, fabsf(pr2[i] - pr[i])); }
    idem_gap[p] = gap;
    // AL merit value for the cone row
    val[p] = glass::al_soc_value<float>(g + M*p, lam + M*p, RHO, M);
    // m=1 cone == the g >= 0 hinge: the conic value must equal al_hinge_value
    // on the sign convention bridge (hinge feasible c <= 0 ⇔ cone g >= 0).
    float g1 = g[M*p], l1 = lam[M*p];
    float conic = glass::al_soc_value<float>(&g1, &l1, RHO, 1);
    float hinge = glass::al_hinge_value<float>(-g1, l1, RHO, 0.f);
    hinge_gap[p] = fabsf(conic - hinge);
}

// One interval row per thread: lo <= g <= hi with multipliers (lam_hi, lam_lo).
// out = [violation, AL value, AL gradient, AL Hessian, barrier value, gradient, Hessian].
constexpr float SIGMA = 0.f;      // no elastic softening
constexpr float MU = 0.1f, DELTA = 0.05f;
__global__ void k_interval(const float* row, float* out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const float g = row[5*p], lo = row[5*p + 1], hi = row[5*p + 2],
                lam_hi = row[5*p + 3], lam_lo = row[5*p + 4];
    float gr, h;
    glass::al_interval_grad_hess<float>(g, lo, hi, lam_hi, lam_lo, RHO, SIGMA, gr, h);
    float* o = out + 7*p;
    o[0] = glass::interval_violation<float>(g, lo, hi);
    o[1] = glass::al_interval_value<float>(g, lo, hi, lam_hi, lam_lo, RHO, SIGMA);
    o[2] = gr;
    o[3] = h;
    o[4] = glass::relaxed_barrier_interval_value<float>(g, lo, hi, MU, DELTA);
    o[5] = glass::relaxed_barrier_interval_grad<float>(g, lo, hi, MU, DELTA);
    o[6] = glass::relaxed_barrier_interval_hess<float>(g, lo, hi, MU, DELTA);
}

// Host reference for one interval row, in double.
static void interval_reference(const float* row, double* o) {
    const double g = row[0], lo = row[1], hi = row[2], lh = row[3], ll = row[4];
    const double rho = RHO, mu = MU, dl = DELTA;
    for (int i = 0; i < 7; i++) o[i] = 0;
    if (g > hi) o[0] += g - hi;
    if (g < lo) o[0] += lo - g;
    if (std::isfinite(lo) && lo == hi) {               // equality: lam c + rho c^2 / 2
        const double c = g - hi;
        o[1] = lh*c + 0.5*rho*c*c; o[2] = lh + rho*c; o[3] = rho;
    } else {
        if (std::isfinite(hi)) {                       // (max(0, lam + rho c)^2 - lam^2) / (2 rho), c = g - hi
            const double a = lh + rho*(g - hi), ap = a > 0 ? a : 0;
            o[1] += (ap*ap - lh*lh)/(2*rho); o[2] += ap; o[3] += a > 0 ? rho : 0;
        }
        if (std::isfinite(lo)) {                       // same with c = lo - g
            const double a = ll + rho*(lo - g), ap = a > 0 ? a : 0;
            o[1] += (ap*ap - ll*ll)/(2*rho); o[2] -= ap; o[3] += a > 0 ? rho : 0;
        }
    }
    // barrier on each finite side's distance d: -mu log d for d > delta, else the
    // quadratic that matches value, slope and curvature at d = delta
    const double d[2] = {g - lo, hi - g}, sign[2] = {1.0, -1.0};
    for (int k = 0; k < 2; k++) {
        if (!std::isfinite(d[k])) continue;
        if (d[k] > dl) {
            o[4] += -mu*log(d[k]); o[5] += sign[k]*(-mu/d[k]); o[6] += mu/(d[k]*d[k]);
        } else {
            const double t = d[k] - dl;
            o[4] += -mu*log(dl) - mu/dl*t + 0.5*mu/(dl*dl)*t*t;
            o[5] += sign[k]*(-mu/dl + mu/(dl*dl)*t);
            o[6] += mu/(dl*dl);
        }
    }
}

int main() {
    static float hg[P*M], hl[P*M];
    for (int i = 0; i < P*M; i++) {
        hg[i] = (float)((int)((i*2654435761u >> 6) % 2000) - 1000)/700.f;
        hl[i] = (float)((i*40503u >> 3) % 1000)/500.f;
    }
    float *dg, *dl, *dp, *dv, *dh, *di;
    CUDA_OK(cudaMalloc(&dg, sizeof(hg))); CUDA_OK(cudaMalloc(&dl, sizeof(hl)));
    CUDA_OK(cudaMalloc(&dp, sizeof(hg))); CUDA_OK(cudaMalloc(&dv, P*sizeof(float)));
    CUDA_OK(cudaMalloc(&dh, P*sizeof(float))); CUDA_OK(cudaMalloc(&di, P*sizeof(float)));
    CUDA_OK(cudaMemcpy(dg, hg, sizeof(hg), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dl, hl, sizeof(hl), cudaMemcpyHostToDevice));
    k_al_step<<<(P + 127)/128, 128>>>(dg, dl, dp, dv, dh, di);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());

    static float proj[P*M], val[P], hinge_gap[P], idem_gap[P];
    CUDA_OK(cudaMemcpy(idem_gap, di, sizeof(idem_gap), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(proj, dp, sizeof(proj), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(val, dv, sizeof(val), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hinge_gap, dh, sizeof(hinge_gap), cudaMemcpyDeviceToHost));

    float max_orth = 0, max_hinge = 0, max_proj = 0, max_idem = 0;
    for (int p = 0; p < P; p++) {
        // host reference projection + orthogonality <Π(w), Π(w) − w>
        double w[M], r = 0;
        for (int i = 0; i < M; i++) w[i] = (double)hl[M*p + i] - RHO*(double)hg[M*p + i];
        for (int i = 1; i < M; i++) r += w[i]*w[i];
        r = sqrt(r);
        double ref[M];
        if (r <= w[0])       for (int i = 0; i < M; i++) ref[i] = w[i];
        else if (r <= -w[0]) for (int i = 0; i < M; i++) ref[i] = 0;
        else {
            double a = 0.5*(w[0] + r);
            ref[0] = a;
            for (int i = 1; i < M; i++) ref[i] = (a/r)*w[i];
        }
        double orth = 0;
        for (int i = 0; i < M; i++) {
            max_proj = nan_max(max_proj, fabsf(proj[M*p + i] - (float)ref[i]));
            orth += (double)proj[M*p + i]*((double)proj[M*p + i] - w[i]);
        }
        max_orth = nan_max(max_orth, fabsf((float)orth));
        max_hinge = nan_max(max_hinge, hinge_gap[p]);
        max_idem = nan_max(max_idem, idem_gap[p]);
    }
    printf("cone: proj err %.3g   idempotence %.3g   orthogonality %.3g   m=1 hinge gap %.3g\n",
           max_proj, max_idem, max_orth, max_hinge);
    bool pass = max_proj < 1e-5f && max_idem < 1e-5f && max_orth < 1e-3f && max_hinge < 1e-6f;

    // interval rows: two-sided, upper only, lower only, and equality, with g
    // inside, outside and near each bound
    static float hrow[P*5], hout[P*7];
    for (int p = 0; p < P; p++) {
        float* r = hrow + 5*p;
        const float u = (float)((p*2654435761u >> 9) % 4001)/4000.f;     // [0, 1]
        r[1] = -0.5f; r[2] = 0.75f;
        if (p % 4 == 1) r[1] = -INFINITY;
        if (p % 4 == 2) r[2] = INFINITY;
        if (p % 4 == 3) r[1] = r[2];
        r[0] = -1.f + 2.25f*u;                                           // g in [-1, 1.25]
        r[3] = (float)((p*40503u >> 3) % 1000)/500.f;                    // lam_hi in [0, 2)
        r[4] = (float)((p*9973u >> 2) % 1000)/500.f;                     // lam_lo in [0, 2)
        if (p % 4 == 3) r[3] -= 1.f;                                     // an equality multiplier is signed
    }
    float *drow, *dout;
    CUDA_OK(cudaMalloc(&drow, sizeof(hrow))); CUDA_OK(cudaMalloc(&dout, sizeof(hout)));
    CUDA_OK(cudaMemcpy(drow, hrow, sizeof(hrow), cudaMemcpyHostToDevice));
    k_interval<<<(P + 127)/128, 128>>>(drow, dout);
    CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(hout, dout, sizeof(hout), cudaMemcpyDeviceToHost));
    float max_al = 0, max_barrier = 0;
    for (int p = 0; p < P; p++) {
        double ref[7];
        interval_reference(hrow + 5*p, ref);
        for (int i = 0; i < 7; i++) {
            const float err = (float)(fabs(hout[7*p + i] - ref[i])/(1.0 + fabs(ref[i])));
            if (i < 4) max_al = nan_max(max_al, err); else max_barrier = nan_max(max_barrier, err);
        }
    }
    printf("interval rows: AL terms %.3g   barrier terms %.3g (max relative error)\n", max_al, max_barrier);
    pass = pass && max_al < 1e-5f && max_barrier < 1e-4f;
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
