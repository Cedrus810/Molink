// CV bias 内建算子(05 §3 钉死形式):cv_distance_bias、cv_contact_bias;cv_torsion_bias(M-D 第二段,2026-11-23)。
#include "common.cuh"
#include "geom.cuh"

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

// ---------------------------------------------------------------- cv_torsion_bias(M-D 第二段,ABI 12)
// 原子 a0..a3;b0 = x1 − x0,b1 = x2 − x1,b2 = x3 − x2(各取最小镜像);n1 = b0×b1,n2 = b1×b2;
// φ = atan2(|b1|·b0·n2, n1·n2) ∈ (−π, π],PLUMED TORSION 符号(openmm-ES physics_contract §1)。
// func 0:s = φ,d = wrap(s − at);1:s = c·cos(n(φ − x0));2:s = c·sin(n(φ − x0)),d = s − at(n 为整数,不必折回,
// contract §1.6;kernel 收的是 A = c·cos(n·x0)、B = c·sin(n·x0))。U = ½κd²;F = −(dU/dφ)·∂φ/∂x(Blondel–Karplus 形式,对有限差分核对过)。单线程。
__device__ inline double kc_wrap_pi(double a) {
    const double tp = 6.283185307179586476925286766559;
    return a - tp * floor((a + 0.5 * tp) / tp);
}

__global__ void k_cv_torsion(const double* x, const double* box, int n, const int* a4, int func,
                             int nper, double kap, double at, double A, double B, double* f,
                             double* e, double* cv, int* err) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int i0 = a4[0], i1 = a4[1], i2 = a4[2], i3 = a4[3];
    if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n || i3 < 0 || i3 >= n ||
        func < 0 || func > 2 || nper < 1) {
        kc_flag(err, KC_ERR_INDEX);
        return;
    }
    double b0[3], b1[3], b2[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        b0[d] = x[3 * i1 + d] - x[3 * i0 + d];
        b1[d] = x[3 * i2 + d] - x[3 * i1 + d];
        b2[d] = x[3 * i3 + d] - x[3 * i2 + d];
    }
    kc_min_image(b0[0], b0[1], b0[2], box);
    kc_min_image(b1[0], b1[1], b1[2], box);
    kc_min_image(b2[0], b2[1], b2[2], box);
    const double n1[3] = {b0[1] * b1[2] - b0[2] * b1[1], b0[2] * b1[0] - b0[0] * b1[2],
                          b0[0] * b1[1] - b0[1] * b1[0]};
    const double n2[3] = {b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2],
                          b1[0] * b2[1] - b1[1] * b2[0]};
    const double b1n = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
    const double a2 = n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2];
    const double c2 = n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2];
    const double Y = b1n * (b0[0] * n2[0] + b0[1] * n2[1] + b0[2] * n2[2]);
    const double X = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
    double s, dsdphi, dd;
    if (func == 0) {
        const double tp = 6.283185307179586476925286766559;
        s = atan2(Y, X);
        dsdphi = 1.0;
        dd = (s - at) - tp * floor(((s - at) + 0.5 * tp) / tp);
    } else {
        // cos(nφ)、sin(nφ) 由 cos φ = X/R、sin φ = Y/R 连乘 n 次得到;A = c·cos(n·x0),B = c·sin(n·x0) 由主机预算。
        // 不调用双精度 cos / sin(它们带 40 字节栈帧,cost model 会判为 spill;2026-11-23 cuobjdump 核对)。
        const double R = sqrt(X * X + Y * Y), cp = X / R, sp = Y / R;
        double Cn = cp, Sn = sp;
        for (int q = 1; q < nper; ++q) {
            const double t = Cn * cp - Sn * sp;
            Sn = Cn * sp + Sn * cp;
            Cn = t;
        }
        if (func == 1) {  // s = c·cos(n(φ − x0)) = A·Cn + B·Sn
            s = A * Cn + B * Sn;
            dsdphi = nper * (B * Cn - A * Sn);
        } else {         // s = c·sin(n(φ − x0)) = A·Sn − B·Cn
            s = A * Sn - B * Cn;
            dsdphi = nper * (A * Cn + B * Sn);
        }
        dd = s - at;
    }
    cv[0] = s;
    e[0] = 0.5 * kap * dd * dd;
    const double g = -kap * dd * dsdphi;  // F = g · ∂φ/∂x
    const double fg = b0[0] * b1[0] + b0[1] * b1[1] + b0[2] * b1[2];
    const double hg = b2[0] * b1[0] + b2[1] * b1[1] + b2[2] * b1[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        const double g0 = -(b1n / a2) * n1[d];
        const double g3 = (b1n / c2) * n2[d];
        const double g1 = (b1n / a2 + fg / (a2 * b1n)) * n1[d] + hg / (c2 * b1n) * n2[d];
        const double g2 = -(hg / (c2 * b1n)) * n2[d] - fg / (a2 * b1n) * n1[d] - (b1n / c2) * n2[d];
        atomicAdd(&f[3 * i0 + d], g * g0);
        atomicAdd(&f[3 * i1 + d], g * g1);
        atomicAdd(&f[3 * i2 + d], g * g2);
        atomicAdd(&f[3 * i3 + d], g * g3);
    }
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

// ---------------------------------------------------------------- cv_torsion_table_bias(ABI 15,2026-12-15)
// U = T(φ1) 或 T(φ1, φ2);φ 与 ∂φ/∂x 同 k_cv_torsion(Blondel–Karplus)。T:[−π, π] 上的周期三次样条,
// 求值公式同 openmm-ES ost_geom_bias(表布局见 runtime/table_spline.py)。单线程,一个算子一次发射。
__device__ inline void kc_table_locate(double s, int nn, int& cell, double& loc, double& h) {
    const double lo = -3.141592653589793238462643383279502884, P = 6.283185307179586476925286766559;
    const double t = lo + ((s - lo) - floor((s - lo) / P) * P);
    h = P / (nn - 1);
    int i = (int) floor((t - lo) / h);
    i = i < 0 ? 0 : (i > nn - 2 ? nn - 2 : i);
    cell = i;
    loc = (t - (lo + i * h)) / h;
}

__global__ void k_cv_torsion_table(const double* x, const double* box, int n, const int* atoms, int dim, int nx,
                                   int ny, const double* c, double* f, double* e, double* cv, int* err) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double phi[2] = {0, 0}, g[2][4][3];
#pragma unroll
    for (int a = 0; a < 2; ++a)  // 循环界写死再按 dim 跳过:全部展开,g 留在寄存器里
        if (a < dim && !kc_torsion_geom(x, box, n, atoms + 4 * a, phi[a], g[a])) {
            kc_flag(err, KC_ERR_INDEX);
            return;
        }
    double val = 0.0, df[2] = {0, 0};
    if (dim == 1) {
        int i;
        double b, h;
        kc_table_locate(phi[0], nx, i, b, h);
        const double* y = c;
        const double* y2 = c + nx;
        const double a = 1.0 - b;
        val = a * y[i] + b * y[i + 1] + ((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * h * h / 6.0;
        df[0] = (y[i + 1] - y[i]) / h + (-(3 * a * a - 1) * y2[i] + (3 * b * b - 1) * y2[i + 1]) * h / 6.0;
    } else {
        int i, j;
        double t, u, hx, hy;
        kc_table_locate(phi[0], nx, i, t, hx);
        kc_table_locate(phi[1], ny, j, u, hy);
        const double* cc = c + 16 * (i + (nx - 1) * j);
        const double tp[4] = {1, t, t * t, t * t * t}, up[4] = {1, u, u * u, u * u * u};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const double k = cc[4 * a + b];
                val += k * tp[a] * up[b];
                if (a > 0) df[0] += k * a * tp[a - 1] * up[b];
                if (b > 0) df[1] += k * b * tp[a] * up[b - 1];
            }
        df[0] /= hx;
        df[1] /= hy;
    }
    cv[0] = phi[0];
    e[0] = val;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        if (a >= dim) break;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int d = 0; d < 3; ++d) atomicAdd(&f[3 * atoms[4 * a + k] + d], -df[a] * g[a][k][d]);
    }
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

int kc_cv_torsion_bias(const double* x, const double* box, int n, const int* atoms4, int func,
                       int nper, double kappa, double at, double A, double B, double* forces,
                       double* e_partial, double* cv_value) {
    if (!x || !atoms4 || !forces || !e_partial || !cv_value || n <= 0 || func < 0 || func > 2 || nper < 1)
        return kc_set_error(KC_ERR_ARG, "cv_torsion_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_torsion_bias(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_torsion<<<1, 1, 0, kc_stream()>>>(x, box, n, atoms4, func, nper, kappa, at, A, B, forces,
                                           e_partial, cv_value, err);
    return kc_launch_check("cv_torsion_bias");
}

int kc_cv_torsion_table(const double* x, const double* box, int n, const int* atoms, int dim, int nx, int ny,
                        const double* coeffs, double* forces, double* e_partial, double* cv_value) {
    if (!x || !atoms || !coeffs || !forces || !e_partial || !cv_value || n <= 0 || dim < 1 || dim > 2 || nx < 3 ||
        (dim == 2 && ny < 3))
        return kc_set_error(KC_ERR_ARG, "cv_torsion_table_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_torsion_table_bias(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_torsion_table<<<1, 1, 0, kc_stream()>>>(x, box, n, atoms, dim, nx, ny, coeffs, forces, e_partial, cv_value,
                                                 err);
    return kc_launch_check("cv_torsion_table_bias");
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
