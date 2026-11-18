// 力类内建算子(05 §3 钉死形式):force_zero、harmonic_bond、lj_cutoff。
// 数学形式与 CPU oracle(operators/oracle/)逐字一致,但不共享代码(04 §2.1)。
#include "common.cuh"

// ---------------------------------------------------------------- force_zero
__global__ void k_force_zero(double* f, long m) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t < m) f[t] = 0.0;
}

// ---------------------------------------------------------------- harmonic_bond
// 一线程一键:U = ½k(r − r0)²,F_i = −k(r − r0)(x_i − x_j)/r,F_j = −F_i
__global__ void k_harmonic_bond(const double* x, const double* box, const int* bonds,
                                int nb, int n, double k, double r0, double* f,
                                double* e, int* err) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nb) return;
    int i = bonds[2 * t], j = bonds[2 * t + 1];
    if (i < 0 || i >= n || j < 0 || j >= n) {
        kc_flag(err, KC_ERR_INDEX);
        e[t] = 0.0;
        return;
    }
    double dx = x[3 * i] - x[3 * j], dy = x[3 * i + 1] - x[3 * j + 1],
           dz = x[3 * i + 2] - x[3 * j + 2];
    kc_min_image(dx, dy, dz, box);
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double dr = r - r0;
    e[t] = 0.5 * k * dr * dr;
    double c = -k * dr / r;
    atomicAdd(&f[3 * i], c * dx);
    atomicAdd(&f[3 * i + 1], c * dy);
    atomicAdd(&f[3 * i + 2], c * dz);
    atomicAdd(&f[3 * j], -c * dx);
    atomicAdd(&f[3 * j + 1], -c * dy);
    atomicAdd(&f[3 * j + 2], -c * dz);
}

// ---------------------------------------------------------------- lj_cutoff
// V0.1(2026-11-13,用户选方案 B;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §3):
// 一 warp 一粒子 i;32 个 lane 以步长 32 分摊 j ≠ i(O(N²)),跳过 1-2 排除;
// lane 部分和经固定顺序 warp shuffle 树归约(run_to_run 确定),lane 0 写回。
// 每对在 i、j 两侧各算一次,力只累加到自身(每粒子一次 atomicAdd),能量取 ½。
// 数学形式与 V0 版逐字相同(05 §3):plain truncation,r < cutoff 才计入,无 shift、无 tail(SS-6)。
// V0 原版(一线程一粒子)N 小时只起 N/256 个 block,GPU 占用不足(批次 6 实测)。
constexpr int KC_WARP = 32;

__global__ void k_lj_cutoff(const double* x, const double* box, const int* ep,
                            const int* ei, int n, double eps, double sig, double rc,
                            double* f, double* e, int* err) {
    const int lane = threadIdx.x & (KC_WARP - 1);
    const long gw = (blockIdx.x * (long)blockDim.x + threadIdx.x) / KC_WARP;
    if (gw >= n) return;  // 整个 warp 同一 gw,一起退出,下面的 shuffle 掩码保持满
    const int i = (int)gw;
    const int b = ep[i], en = ep[i + 1];
    bool ok = (b >= 0 && en >= b);
    for (int q = b; ok && q < en; ++q) ok = (ei[q] >= 0 && ei[q] < n);
    if (!ok) {
        if (lane == 0) {
            kc_flag(err, KC_ERR_INDEX);
            e[i] = 0.0;
        }
        return;
    }
    const double xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    const double rc2 = rc * rc, s2 = sig * sig;
    double fx = 0.0, fy = 0.0, fz = 0.0, u = 0.0;
    for (int j = lane; j < n; j += KC_WARP) {
        if (j == i) continue;
        bool excl = false;  // 1-2 排除:每粒子排除表很短,逐项比对
        for (int q = b; q < en; ++q) excl |= (ei[q] == j);
        if (excl) continue;
        double dx = xi - x[3 * j], dy = yi - x[3 * j + 1], dz = zi - x[3 * j + 2];
        kc_min_image(dx, dy, dz, box);
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= rc2) continue;
        double r = sqrt(r2);
        double sr2 = s2 / r2, sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
        u += 2.0 * eps * (sr12 - sr6);  // ½ · 4ε[…]
        double c = (24.0 * eps / r) * (2.0 * sr12 - sr6) / r;
        fx += c * dx;
        fy += c * dy;
        fz += c * dz;
    }
    for (int off = KC_WARP / 2; off > 0; off >>= 1) {  // 固定树形归约
        fx += __shfl_down_sync(0xffffffffu, fx, off);
        fy += __shfl_down_sync(0xffffffffu, fy, off);
        fz += __shfl_down_sync(0xffffffffu, fz, off);
        u += __shfl_down_sync(0xffffffffu, u, off);
    }
    if (lane == 0) {
        atomicAdd(&f[3 * i], fx);
        atomicAdd(&f[3 * i + 1], fy);
        atomicAdd(&f[3 * i + 2], fz);
        e[i] = u;
    }
}

extern "C" {

int kc_force_zero(double* forces, int n) {
    if (!forces || n <= 0) return kc_set_error(KC_ERR_ARG, "force_zero: 参数非法");
    long m = 3L * n;
    k_force_zero<<<kc_grid(m), KC_BLOCK, 0, kc_stream()>>>(forces, m);
    return kc_launch_check("force_zero");
}

int kc_harmonic_bond(const double* x, const double* box, const int* bonds, int nb,
                     int n, double k, double r0, double* forces, double* e_scratch,
                     double* e_partial) {
    if (!x || !bonds || !forces || !e_scratch || !e_partial || nb <= 0 || n <= 0)
        return kc_set_error(KC_ERR_ARG, "harmonic_bond: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "harmonic_bond(x, forces)");
    KC_NO_ALIAS(x, xs, e_scratch, sizeof(double) * nb, "harmonic_bond(x, e_scratch)");
    KC_NO_ALIAS(forces, xs, e_scratch, sizeof(double) * nb,
                "harmonic_bond(forces, e_scratch)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_harmonic_bond<<<kc_grid(nb), KC_BLOCK, 0, kc_stream()>>>(x, box, bonds, nb, n, k, r0, forces,
                                               e_scratch, err);
    int rc = kc_launch_check("harmonic_bond");
    return rc ? rc : kc_reduce_sum(e_scratch, nb, e_partial);
}

int kc_lj_cutoff(const double* x, const double* box, const int* excl_ptr,
                 const int* excl_idx, int n, double epsilon, double sigma,
                 double cutoff, double* forces, double* e_scratch, double* e_partial) {
    if (!x || !excl_ptr || !forces || !e_scratch || !e_partial || n <= 0)
        return kc_set_error(KC_ERR_ARG, "lj_cutoff: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "lj_cutoff(x, forces)");
    KC_NO_ALIAS(x, xs, e_scratch, sizeof(double) * n, "lj_cutoff(x, e_scratch)");
    KC_NO_ALIAS(forces, xs, e_scratch, sizeof(double) * n, "lj_cutoff(forces, e_scratch)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_lj_cutoff<<<kc_grid((long)KC_WARP * n), KC_BLOCK, 0, kc_stream()>>>(x, box, excl_ptr, excl_idx, n,
                                                          epsilon, sigma,
                                          cutoff, forces, e_scratch, err);
    int rc = kc_launch_check("lj_cutoff");
    return rc ? rc : kc_reduce_sum(e_scratch, n, e_partial);
}

}  // extern "C"
