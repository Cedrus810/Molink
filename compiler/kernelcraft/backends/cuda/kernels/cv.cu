// CV bias 内建算子(05 §3 钉死形式):cv_distance_bias、cv_contact_bias。
#include "common.cuh"

// ---------------------------------------------------------------- cv_distance_bias
// 单线程:d = |x_i − x_j|,U = ½k(d − d0)²,F_i = −k(d − d0)(x_i − x_j)/d
__global__ void k_cv_distance(const double* x, const double* box, int n, int i, int j,
                              double k, double d0, double* f, double* e, double* cv,
                              int* err) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (i < 0 || i >= n || j < 0 || j >= n || i == j) {
        kc_flag(err, KC_ERR_INDEX);
        return;
    }
    double dx = x[3 * i] - x[3 * j], dy = x[3 * i + 1] - x[3 * j + 1],
           dz = x[3 * i + 2] - x[3 * j + 2];
    kc_min_image(dx, dy, dz, box);
    double d = sqrt(dx * dx + dy * dy + dz * dz);
    cv[0] = d;
    e[0] = 0.5 * k * (d - d0) * (d - d0);
    double c = -k * (d - d0) / d;
    atomicAdd(&f[3 * i], c * dx);
    atomicAdd(&f[3 * i + 1], c * dy);
    atomicAdd(&f[3 * i + 2], c * dz);
    atomicAdd(&f[3 * j], -c * dx);
    atomicAdd(&f[3 * j + 1], -c * dy);
    atomicAdd(&f[3 * j + 2], -c * dz);
}

// ---------------------------------------------------------------- cv_contact_bias
// 三段:① 每对 s(r) → s_scratch;② 固定顺序归约得 C;③ 每对按 C 施力;
// ④ 单线程写能量。a == b 自对跳过(与 oracle 同一约定,见 oracle/__init__.py)。
__device__ inline bool kc_pair_d(const double* x, const double* box, int a, int b,
                                 double& dx, double& dy, double& dz, double& r) {
    dx = x[3 * a] - x[3 * b];
    dy = x[3 * a + 1] - x[3 * b + 1];
    dz = x[3 * a + 2] - x[3 * b + 2];
    kc_min_image(dx, dy, dz, box);
    r = sqrt(dx * dx + dy * dy + dz * dz);
    return true;
}

__global__ void k_contact_s(const double* x, const double* box, const int* ga, int na,
                            const int* gb, int nb, int n, double r0, int p, double* s,
                            int* err) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= (long)na * nb) return;
    int a = ga[t / nb], b = gb[t % nb];
    if (a < 0 || a >= n || b < 0 || b >= n) {
        kc_flag(err, KC_ERR_INDEX);
        s[t] = 0.0;
        return;
    }
    if (a == b) {
        s[t] = 0.0;
        return;
    }
    double dx, dy, dz, r;
    kc_pair_d(x, box, a, b, dx, dy, dz, r);
    double rp = pow(r, p), r0p = pow(r0, p);
    s[t] = r0p / (r0p + rp);  // = 1 / (1 + (r/r0)^p)
}

__global__ void k_contact_f(const double* x, const double* box, const int* ga, int na,
                            const int* gb, int nb, int n, double r0, int p, double k,
                            double c0, const double* cv, double* f) {
    long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= (long)na * nb) return;
    int a = ga[t / nb], b = gb[t % nb];
    if (a < 0 || a >= n || b < 0 || b >= n || a == b) return;  // 越界已在 ① 置位
    double dx, dy, dz, r;
    kc_pair_d(x, box, a, b, dx, dy, dz, r);
    double rp = pow(r, p), r0p = pow(r0, p);
    double ds = -p * (rp / r) * r0p / ((rp + r0p) * (rp + r0p));  // s'(r)
    double c = -k * (cv[0] - c0) * ds / r;
    atomicAdd(&f[3 * a], c * dx);
    atomicAdd(&f[3 * a + 1], c * dy);
    atomicAdd(&f[3 * a + 2], c * dz);
    atomicAdd(&f[3 * b], -c * dx);
    atomicAdd(&f[3 * b + 1], -c * dy);
    atomicAdd(&f[3 * b + 2], -c * dz);
}

__global__ void k_contact_e(const double* cv, double k, double c0, double* e) {
    if (threadIdx.x == 0 && blockIdx.x == 0) e[0] = 0.5 * k * (cv[0] - c0) * (cv[0] - c0);
}

extern "C" {

int kc_cv_distance_bias(const double* x, const double* box, int n, int i, int j,
                        double k, double d0, double* forces, double* e_partial,
                        double* cv_value) {
    if (!x || !forces || !e_partial || !cv_value || n <= 0)
        return kc_set_error(KC_ERR_ARG, "cv_distance_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_distance_bias(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_distance<<<1, 1, 0, kc_stream()>>>(x, box, n, i, j, k, d0, forces, e_partial, cv_value, err);
    return kc_launch_check("cv_distance_bias");
}

int kc_cv_contact_bias(const double* x, const double* box, const int* group_a, int na,
                       const int* group_b, int nb, int n, double r0, int p, double k,
                       double c0, double* forces, double* s_scratch, double* cv_value,
                       double* e_partial) {
    if (!x || !group_a || !group_b || !forces || !s_scratch || !cv_value || !e_partial ||
        na <= 0 || nb <= 0 || n <= 0)
        return kc_set_error(KC_ERR_ARG, "cv_contact_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    const long np = (long)na * nb;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_contact_bias(x, forces)");
    KC_NO_ALIAS(forces, xs, s_scratch, sizeof(double) * np, "cv_contact_bias(forces, s)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_contact_s<<<kc_grid(np), KC_BLOCK, 0, kc_stream()>>>(x, box, group_a, na, group_b, nb, n, r0, p,
                                           s_scratch, err);
    int rc = kc_launch_check("cv_contact_bias/s");
    if (rc) return rc;
    rc = kc_reduce_sum(s_scratch, np, cv_value);
    if (rc) return rc;
    k_contact_f<<<kc_grid(np), KC_BLOCK, 0, kc_stream()>>>(x, box, group_a, na, group_b, nb, n, r0, p, k,
                                           c0, cv_value, forces);
    rc = kc_launch_check("cv_contact_bias/f");
    if (rc) return rc;
    k_contact_e<<<1, 1, 0, kc_stream()>>>(cv_value, k, c0, e_partial);
    return kc_launch_check("cv_contact_bias/e");
}

}  // extern "C"
