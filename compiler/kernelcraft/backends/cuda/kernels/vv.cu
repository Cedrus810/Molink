// Velocity Verlet 三段(05 §3 固定接线;RFC §7.1;V0 无独立 vv_f):
//   vv_v_half : v_half = v + (dt/2)·F/m
//   vv_x      : x_new  = x + dt·v_half
//   vv_v_half2: v_new  = v_half + (dt/2)·F_new/m
// 单位:F kJ/mol/nm、m u(g/mol)、dt ps → F/m 恰为 nm/ps²,无换算因子。
// 输入输出不得同址(R-05 运行时对应物;V0 每个 epoch 独立 buffer,02 §1)。
#include "common.cuh"

__global__ void k_vv_kick(const double* v, const double* f, const double* inv_m, int n,
                          double half_dt, double* out) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= 3L * n) return;
    out[t] = v[t] + half_dt * f[t] * inv_m[t / 3];
}

__global__ void k_vv_drift(const double* x, const double* vh, int n, double dt,
                           double* out) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= 3L * n) return;
    out[t] = x[t] + dt * vh[t];
}

static int kick(const char* where, const double* v, const double* f, const double* inv_m,
                int n, double dt, double* out) {
    if (!v || !f || !inv_m || !out || n <= 0) return kc_set_error(KC_ERR_ARG, where);
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(v, xs, out, xs, "vv kick(v, out)");
    KC_NO_ALIAS(f, xs, out, xs, "vv kick(f, out)");
    KC_NO_ALIAS(inv_m, sizeof(double) * n, out, xs, "vv kick(inv_mass, out)");
    k_vv_kick<<<kc_grid(3L * n), KC_BLOCK, 0, kc_stream()>>>(v, f, inv_m, n, 0.5 * dt, out);
    return kc_launch_check(where);
}

// 动能观测(2026-11-13 加进 IR):K = ½ Σ m_i |v_i|²;u·(nm/ps)² = kJ/mol
__global__ void k_kinetic_terms(const double* v, const double* mass, int n, double* e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double vx = v[3 * i], vy = v[3 * i + 1], vz = v[3 * i + 2];
    e[i] = 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz);
}

extern "C" {

int kc_kinetic_energy(const double* v, const double* mass, int n, double* scratch,
                      double* out) {
    if (!v || !mass || !scratch || !out || n <= 0)
        return kc_set_error(KC_ERR_ARG, "kinetic_energy: 参数非法");
    KC_NO_ALIAS(v, sizeof(double) * 3 * n, scratch, sizeof(double) * n,
                "kinetic_energy(v, scratch)");
    k_kinetic_terms<<<kc_grid(n), KC_BLOCK, 0, kc_stream()>>>(v, mass, n, scratch);
    int rc = kc_launch_check("kinetic_energy");
    return rc ? rc : kc_reduce_sum(scratch, n, out);  // 固定顺序,run_to_run 确定
}

int kc_vv_v_half(const double* v, const double* f, const double* inv_mass, int n,
                 double dt, double* v_half) {
    return kick("vv_v_half", v, f, inv_mass, n, dt, v_half);
}

int kc_vv_x(const double* x, const double* v_half, int n, double dt, double* x_new) {
    if (!x || !v_half || !x_new || n <= 0) return kc_set_error(KC_ERR_ARG, "vv_x");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, x_new, xs, "vv_x(x, x_new)");
    KC_NO_ALIAS(v_half, xs, x_new, xs, "vv_x(v_half, x_new)");
    k_vv_drift<<<kc_grid(3L * n), KC_BLOCK, 0, kc_stream()>>>(x, v_half, n, dt, x_new);
    return kc_launch_check("vv_x");
}

int kc_vv_v_half2(const double* v_half, const double* f_new, const double* inv_mass,
                  int n, double dt, double* v_new) {
    return kick("vv_v_half2", v_half, f_new, inv_mass, n, dt, v_new);
}

}  // extern "C"
