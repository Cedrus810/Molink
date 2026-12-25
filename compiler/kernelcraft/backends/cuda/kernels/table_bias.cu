// cv_table_bias(ABI 15,2026-12-15 / 16):通用表偏置,单 block(KC_BLOCK 线程)。每轴 CV:
//   0 二面角、1 距离、2 角度:线程 0 算值与 ∂s/∂x(kc_torsion_geom / 解析式);
//   3 RMSD:同 rmsd.cu k_cv_rmsd_bias(链式补全 → 几何中心 → Horn 四元数 → 残差),块协作;
//   4 配位数:C = Σ_{a∈A, b∈B, a≠b} 1/(1 + (r/r0)^p)(同 cv_contact_bias 的 CV),块协作归约;
//   5 / 6 路径 CV s / z(PLUMED PATHMSD):每帧一次最优叠合(块协作),log-sum-exp 以 d_min 平移。
// 线程 0 再按周期折回 / 截断、求样条值与 dT/ds;最后各轴按 w = −dT/ds·dt/ds 施力(组轴块并行)。布局见 kc_api.h。
// 单独一个编译单元:需要 rmsd.cu 的 Jacobi(这里有一份同算法的副本 kc_tb_jacobi4,不改 rmsd_observer 的代码)
// 与 geom.cuh 的二面角几何。
#include "common.cuh"
#include "geom.cuh"

namespace {

__device__ void kc_tb_jacobi4(double A[4][4], double V[4][4]) {  // = rmsd.cu kc_jacobi4(循环 Jacobi,最多 50 轮)
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) V[r][c] = (r == c) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < 4; ++p)
            for (int q = p + 1; q < 4; ++q) off += A[p][q] * A[p][q];
        if (off == 0.0) break;
        for (int p = 0; p < 4; ++p) {
            for (int q = p + 1; q < 4; ++q) {
                if (A[p][q] == 0.0) continue;
                double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < 4; ++k) {
                    double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                A[p][q] = A[q][p] = 0.0;  // 转角就是按消去这个元素取的;不置零会留下舍入残差,off 到不了 0,多数情形跑满 50 轮(2026-12-22)
                for (int k = 0; k < 4; ++k) {
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

// 协方差 S → 最优真转动 R(Horn 四元数 + Jacobi;同 rmsd.cu k_rmsd),R x̃ ≈ ỹ
__device__ void kc_tb_rotation(const double S[3][3], double* Ra) {
    const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2], Syx = S[1][0], Syy = S[1][1], Syz = S[1][2],
                 Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
    double K[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                      {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                      {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                      {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
    double V[4][4];
    kc_tb_jacobi4(K, V);
    int best = 0;
    for (int k = 1; k < 4; ++k)
        if (K[k][k] > K[best][best]) best = k;
    double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
    const double nq = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    q0 /= nq; q1 /= nq; q2 /= nq; q3 /= nq;
    Ra[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
    Ra[1] = 2.0 * (q1 * q2 - q0 * q3);
    Ra[2] = 2.0 * (q1 * q3 + q0 * q2);
    Ra[3] = 2.0 * (q1 * q2 + q0 * q3);
    Ra[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;
    Ra[5] = 2.0 * (q2 * q3 - q0 * q1);
    Ra[6] = 2.0 * (q1 * q3 - q0 * q2);
    Ra[7] = 2.0 * (q2 * q3 + q0 * q1);
    Ra[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
}

// 块协作:组坐标补全(box 非空时线程 0 链式补全)写进 X,再求几何中心写进 xc[3](调用后已同步)
__device__ void kc_tb_whole_center(const double* x, const double* box, const int* grp, int m, double* X, double* xc,
                                   double* sh) {
    const int t = threadIdx.x;
    if (box) {
        if (t == 0) {
            for (int q = 0; q < 3; ++q) X[q] = x[3 * grp[0] + q];
            for (int i = 1; i < m; ++i) {
                double d0 = x[3 * grp[i]] - x[3 * grp[i - 1]], d1 = x[3 * grp[i] + 1] - x[3 * grp[i - 1] + 1],
                       d2 = x[3 * grp[i] + 2] - x[3 * grp[i - 1] + 2];
                kc_min_image(d0, d1, d2, box);
                X[3 * i] = X[3 * (i - 1)] + d0;
                X[3 * i + 1] = X[3 * (i - 1) + 1] + d1;
                X[3 * i + 2] = X[3 * (i - 1) + 2] + d2;
            }
        }
    } else {
        for (int i = t; i < m; i += blockDim.x)
            for (int q = 0; q < 3; ++q) X[3 * i + q] = x[3 * grp[i] + q];
    }
    __syncthreads();
    for (int q = 0; q < 3; ++q) {
        double v = 0.0;
        for (int i = t; i < m; i += blockDim.x) v += X[3 * i + q];
        v = kc_block_sum(v, sh);
        if (t == 0) xc[q] = v / m;
        __syncthreads();
    }
}

// 块协作(2026-12-16,com_distance):同 kc_tb_whole_center,但求加权中心 Σw_iX_i/Σw_i(w 为空 = 等权),
// 写 xc[3] 与 1/Σw 到 *iw(调用后已同步)
__device__ void kc_tb_whole_wcenter(const double* x, const double* box, const int* grp, int m, const double* w,
                                    double* X, double* xc, double* iw, double* sh) {
    const int t = threadIdx.x;
    if (box) {
        if (t == 0) {
            for (int q = 0; q < 3; ++q) X[q] = x[3 * grp[0] + q];
            for (int i = 1; i < m; ++i) {
                double d0 = x[3 * grp[i]] - x[3 * grp[i - 1]], d1 = x[3 * grp[i] + 1] - x[3 * grp[i - 1] + 1],
                       d2 = x[3 * grp[i] + 2] - x[3 * grp[i - 1] + 2];
                kc_min_image(d0, d1, d2, box);
                X[3 * i] = X[3 * (i - 1)] + d0;
                X[3 * i + 1] = X[3 * (i - 1) + 1] + d1;
                X[3 * i + 2] = X[3 * (i - 1) + 2] + d2;
            }
        }
    } else {
        for (int i = t; i < m; i += blockDim.x)
            for (int q = 0; q < 3; ++q) X[3 * i + q] = x[3 * grp[i] + q];
    }
    __syncthreads();
    double ws = 0.0;
    for (int i = t; i < m; i += blockDim.x) ws += w ? w[i] : 1.0;
    ws = kc_block_sum(ws, sh);
    if (t == 0) *iw = 1.0 / ws;
    __syncthreads();
    for (int q = 0; q < 3; ++q) {
        double v = 0.0;
        for (int i = t; i < m; i += blockDim.x) v += (w ? w[i] : 1.0) * X[3 * i + q];
        v = kc_block_sum(v, sh);
        if (t == 0) xc[q] = v / ws;
        __syncthreads();
    }
}

__device__ inline double kc_pow_int(double v, int p) {
    double r = 1.0;
    for (int q = 0; q < p; ++q) r *= v;
    return r;
}

// 线程 0:二面角 / 距离 / 角度的值与 ∂s/∂x(写进 s、g);原子越界返回 false
__device__ bool kc_small_axis(const double* x, const double* box, int n, int kind, const int* ax, double& s,
                              double g[4][3]) {
    if (kind == 0) return kc_torsion_geom(x, box, n, ax, s, g);
    if (kind == 1) {
        const int i = ax[0], j = ax[1];
        if (i < 0 || i >= n || j < 0 || j >= n) return false;
        double d[3] = {x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]};
        kc_min_image(d[0], d[1], d[2], box);
        s = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int q = 0; q < 3; ++q) {
            g[0][q] = -d[q] / s;
            g[1][q] = d[q] / s;
        }
        return true;
    }
    const int i = ax[0], j = ax[1], k = ax[2];  // 角度 θ = atan2(|u×v|, u·v),顶点 j
    if (i < 0 || i >= n || j < 0 || j >= n || k < 0 || k >= n) return false;
    double u[3], v[3];
    for (int q = 0; q < 3; ++q) {
        u[q] = x[3 * i + q] - x[3 * j + q];
        v[q] = x[3 * k + q] - x[3 * j + q];
    }
    kc_min_image(u[0], u[1], u[2], box);
    kc_min_image(v[0], v[1], v[2], box);
    const double cx = u[1] * v[2] - u[2] * v[1], cy = u[2] * v[0] - u[0] * v[2], cz = u[0] * v[1] - u[1] * v[0];
    const double cr = sqrt(cx * cx + cy * cy + cz * cz), dt = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const double ul = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), vl = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    s = atan2(cr, dt);
    const double ct = dt / (ul * vl), st = cr / (ul * vl);
    for (int q = 0; q < 3; ++q) {  // ∂θ/∂u = (cosθ·û − v̂)/(|u| sinθ),∂θ/∂v 对称,顶点取负和
        const double gu = (ct * u[q] / ul - v[q] / vl) / (ul * st);
        const double gv = (ct * v[q] / vl - u[q] / ul) / (vl * st);
        g[0][q] = gu;
        g[1][q] = -gu - gv;
        g[2][q] = gv;
    }
    return true;
}

// func(2026-12-16,cv_bias):0 = 样条表;1 harmonic ½κd²;2 upper_wall κ((d + offset)/eps)^exp(d + offset > 0);
// 3 lower_wall κ(−(d − offset)/eps)^exp(d − offset < 0);d = s1 − at,二面角轴折回到 (−π, π](openmm-ES physics_contract §2)。
__global__ void k_cv_table(const double* x, const double* box, int n, const int* ip, const double* dp, int nx, int ny,
                           int nz, const double* c, double* scr, double* f, double* e, double* cv, int* err, int func,
                           int expo, double kap, double at, double eps, double off) {
    __shared__ double sh[KC_BLOCK];
    __shared__ double s[3], w[3], g[3][4][3], cen[3][6], R[3][9], dsdm[3];
    __shared__ int bad;
    const int t = threadIdx.x;
    const int dim = ip[0], periodic = ip[1];
    if (t == 0) bad = (dim < 1 || dim > 3) ? 1 : 0;
    __syncthreads();
    if (bad) {
        if (t == 0) kc_flag(err, KC_ERR_INDEX);
        return;
    }
    // ---- 各轴的 CV 值
    for (int a = 0; a < dim; ++a) {
        const int kind = ip[2 + a];
        const int* ax = ip + 8 + 4 * a;
        const double* ex = dp + 12 + 4 * a;
        if (kind <= 2) {
            if (t == 0) {
                double gg[4][3], sv = 0.0;
                if (kind < 0 || !kc_small_axis(x, box, n, kind, ax, sv, gg)) {
                    bad = 1;
                } else {
                    s[a] = sv;
                    for (int k = 0; k < 4; ++k)
                        for (int q = 0; q < 3; ++q) g[a][k][q] = gg[k][q];
                }
            }
        } else if (kind == 3) {  // RMSD
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* ref = dp + (int) ex[1];
            double* X = scr + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            if (box) {
                if (t == 0) {
                    for (int q = 0; q < 3; ++q) X[q] = x[3 * grp[0] + q];
                    for (int i = 1; i < m; ++i) {
                        double d0 = x[3 * grp[i]] - x[3 * grp[i - 1]], d1 = x[3 * grp[i] + 1] - x[3 * grp[i - 1] + 1],
                               d2 = x[3 * grp[i] + 2] - x[3 * grp[i - 1] + 2];
                        kc_min_image(d0, d1, d2, box);
                        X[3 * i] = X[3 * (i - 1)] + d0;
                        X[3 * i + 1] = X[3 * (i - 1) + 1] + d1;
                        X[3 * i + 2] = X[3 * (i - 1) + 2] + d2;
                    }
                }
            } else {
                for (int i = t; i < m; i += blockDim.x)
                    for (int q = 0; q < 3; ++q) X[3 * i + q] = x[3 * grp[i] + q];
            }
            __syncthreads();
            for (int q = 0; q < 3; ++q) {
                double vx = 0.0, vy = 0.0;
                for (int i = t; i < m; i += blockDim.x) {
                    vx += X[3 * i + q];
                    vy += ref[3 * i + q];
                }
                vx = kc_block_sum(vx, sh);
                vy = kc_block_sum(vy, sh);
                if (t == 0) {
                    cen[a][q] = vx / m;
                    cen[a][3 + q] = vy / m;
                }
                __syncthreads();
            }
            double S[3][3];
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q) {
                    double v = 0.0;
                    for (int i = t; i < m; i += blockDim.x)
                        v += (X[3 * i + p] - cen[a][p]) * (ref[3 * i + q] - cen[a][3 + q]);
                    S[p][q] = kc_block_sum(v, sh);
                }
            if (t == 0) {
                const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2], Syx = S[1][0], Syy = S[1][1], Syz = S[1][2],
                             Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
                double K[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                                  {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                                  {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                                  {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
                double V[4][4];
                kc_tb_jacobi4(K, V);
                int best = 0;
                for (int k = 1; k < 4; ++k)
                    if (K[k][k] > K[best][best]) best = k;
                double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
                const double nq = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
                q0 /= nq; q1 /= nq; q2 /= nq; q3 /= nq;
                double* Ra = R[a];
                Ra[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
                Ra[1] = 2.0 * (q1 * q2 - q0 * q3);
                Ra[2] = 2.0 * (q1 * q3 + q0 * q2);
                Ra[3] = 2.0 * (q1 * q2 + q0 * q3);
                Ra[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;
                Ra[5] = 2.0 * (q2 * q3 - q0 * q1);
                Ra[6] = 2.0 * (q1 * q3 - q0 * q2);
                Ra[7] = 2.0 * (q2 * q3 + q0 * q1);
                Ra[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
            }
            __syncthreads();
            double v = 0.0;
            for (int i = t; i < m; i += blockDim.x) {
                const double xa = X[3 * i] - cen[a][0], xb = X[3 * i + 1] - cen[a][1], xc = X[3 * i + 2] - cen[a][2];
                for (int q = 0; q < 3; ++q) {
                    const double d = R[a][3 * q] * xa + R[a][3 * q + 1] * xb + R[a][3 * q + 2] * xc -
                                     (ref[3 * i + q] - cen[a][3 + q]);
                    v += d * d;
                }
            }
            v = kc_block_sum(v, sh);
            if (t == 0) {
                const double msd = v / m;
                const int sq = (int) ex[0];
                s[a] = sq ? msd : sqrt(msd);
                dsdm[a] = (sq ? 1.0 : (s[a] > 0.0 ? 0.5 / s[a] : 0.0)) * 2.0 / m;  // ∂s/∂x_i = dsdm·(x̃_i − Rᵀỹ_i)
            }
        } else if (kind == 5 || kind == 6) {  // 路径 CV(PLUMED PATHMSD):s 或 z
            const int* grp = ip + ax[0];
            const int m = ax[1], N = ax[2];
            const double lam = ex[0];
            const double* frames = dp + (int) ex[1];  // 各帧已去几何中心,[N, m, 3]
            double* X = scr + (int) ex[2];
            double* FR = X + 3 * m;                   // 每帧 10 个:R[9]、d_k(之后换成 ∂s/∂d_k)
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_center(x, box, grp, m, X, cen[a], sh);
            for (int k = 0; k < N; ++k) {
                const double* Y = frames + 3 * m * k;
                double S[3][3];
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q) {
                        double v = 0.0;
                        for (int i = t; i < m; i += blockDim.x) v += (X[3 * i + p] - cen[a][p]) * Y[3 * i + q];
                        S[p][q] = kc_block_sum(v, sh);
                    }
                if (t == 0) kc_tb_rotation(S, FR + 10 * k);
                __syncthreads();
                const double* Rk = FR + 10 * k;
                double v = 0.0;
                for (int i = t; i < m; i += blockDim.x) {
                    const double xa = X[3 * i] - cen[a][0], xb = X[3 * i + 1] - cen[a][1], xc = X[3 * i + 2] - cen[a][2];
                    for (int q = 0; q < 3; ++q) {
                        const double d = Rk[3 * q] * xa + Rk[3 * q + 1] * xb + Rk[3 * q + 2] * xc - Y[3 * i + q];
                        v += d * d;
                    }
                }
                v = kc_block_sum(v, sh);
                if (t == 0) FR[10 * k + 9] = v / m;
                __syncthreads();
            }
            if (t == 0) {  // log-sum-exp(以 d_min 平移,同 PLUMED);系数 c_k = ∂s/∂d_k 写回 FR[10k + 9]
                double dmin = FR[9];
                for (int k = 1; k < N; ++k) dmin = fmin(dmin, FR[10 * k + 9]);
                double sum = 0.0, ks = 0.0;
                for (int k = 0; k < N; ++k) {
                    const double ew = exp(-lam * (FR[10 * k + 9] - dmin));
                    sum += ew;
                    ks += (k + 1) * ew;
                }
                const double sv = kind == 5 ? ks / sum : -log(sum) / lam + dmin;
                for (int k = 0; k < N; ++k) {
                    const double wk = exp(-lam * (FR[10 * k + 9] - dmin)) / sum;
                    FR[10 * k + 9] = kind == 5 ? -lam * wk * ((k + 1) - sv) : wk;
                }
                s[a] = sv;
            }
        } else if (kind == 4) {  // 配位数
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const double r0p = kc_pow_int(ex[0], (int) ex[1]);
            const int p = (int) ex[1];
            double v = 0.0;
            for (long k = t; k < (long) na * nb; k += blockDim.x) {
                const int i = A[k / nb], j = B[k % nb];
                if (i < 0 || i >= n || j < 0 || j >= n) {
                    bad = 1;
                    continue;
                }
                if (i == j) continue;
                double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
                kc_min_image(d0, d1, d2, box);
                const double rp = kc_pow_int(sqrt(d0 * d0 + d1 * d1 + d2 * d2), p);
                v += r0p / (r0p + rp);
            }
            v = kc_block_sum(v, sh);
            if (t == 0) s[a] = v;
        } else if (kind == 7) {  // 组心距离(2026-12-16):s = |c_B − c_A|(最小镜像);c_A、1/W_A、1/W_B 放 cen[a],c_B 借 R[a],单位向量放 g[a][0]
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            double* X = scr + (int) ex[2];
            for (int i = t; i < na; i += blockDim.x)
                if (A[i] < 0 || A[i] >= n) bad = 1;
            for (int i = t; i < nb; i += blockDim.x)
                if (B[i] < 0 || B[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_wcenter(x, box, A, na, wt, X, cen[a], &cen[a][3], sh);
            kc_tb_whole_wcenter(x, box, B, nb, wt ? wt + na : nullptr, X + 3 * na, R[a], &cen[a][4], sh);  // c_B → R[a][0..2]
            if (t == 0) {
                double d0 = R[a][0] - cen[a][0], d1 = R[a][1] - cen[a][1], d2 = R[a][2] - cen[a][2];
                kc_min_image(d0, d1, d2, box);
                const double r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                s[a] = r;
                g[a][0][0] = d0 / r;
                g[a][0][1] = d1 / r;
                g[a][0][2] = d2 / r;
            }
        } else if (kind == 8) {  // 回转半径(2026-12-16):c、1/W 放 cen[a],∂s/∂x_i = w_i (X_i − c)/(W s),系数 1/(W s) 放 dsdm
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            double* X = scr + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_wcenter(x, box, grp, m, wt, X, cen[a], &cen[a][3], sh);
            double v = 0.0;
            for (int i = t; i < m; i += blockDim.x) {
                const double d0 = X[3 * i] - cen[a][0], d1 = X[3 * i + 1] - cen[a][1], d2 = X[3 * i + 2] - cen[a][2];
                v += (wt ? wt[i] : 1.0) * (d0 * d0 + d1 * d1 + d2 * d2);
            }
            v = kc_block_sum(v, sh);
            if (t == 0) {
                s[a] = sqrt(v * cen[a][3]);
                dsdm[a] = s[a] > 0.0 ? cen[a][3] / s[a] : 0.0;
            }
        } else if (t == 0) {
            bad = 1;
        }
        __syncthreads();
        if (bad) break;
    }
    __syncthreads();
    if (bad) {
        if (t == 0) kc_flag(err, KC_ERR_INDEX);
        return;
    }
    // ---- 解析偏置(cv_bias,线程 0)
    if (func != 0) {
        if (t == 0) {
            double d = s[0] - at;
            if (ip[2] == 0) {
                const double tp = 6.283185307179586476925286766559;
                d = d - tp * floor((d + 0.5 * tp) / tp);
            }
            double val = 0.0, dv = 0.0;
            if (func == 1) {
                val = 0.5 * kap * d * d;
                dv = kap * d;
            } else if (func == 2) {
                const double u = (d + off) / eps;
                if (u > 0.0) {
                    val = kap * kc_pow_int(u, expo);
                    dv = kap * expo * kc_pow_int(u, expo - 1) / eps;
                }
            } else {
                const double u = -(d - off) / eps;
                if (u > 0.0) {
                    val = kap * kc_pow_int(u, expo);
                    dv = -kap * expo * kc_pow_int(u, expo - 1) / eps;
                }
            }
            cv[0] = s[0];
            e[0] = val;
            w[0] = -dv;
            w[1] = w[2] = 0.0;
        }
        __syncthreads();
    }
    // ---- 样条(线程 0)
    if (func == 0 && t == 0) {
        const int nn[3] = {nx, ny, nz};
        double loc[3] = {0, 0, 0}, h[3] = {1, 1, 1}, dtds[3] = {1, 1, 1};
        int cell[3] = {0, 0, 0};
        for (int a = 0; a < dim; ++a) {
            const double lo = dp[4 * a], hi = dp[4 * a + 1], clo = dp[4 * a + 2], chi = dp[4 * a + 3];
            double tt;
            if (periodic) {
                const double P = hi - lo;
                tt = lo + ((s[a] - lo) - floor((s[a] - lo) / P) * P);
            } else {
                tt = s[a] < clo ? clo : (s[a] > chi ? chi : s[a]);
                dtds[a] = (s[a] > clo && s[a] < chi) ? 1.0 : 0.0;
            }
            h[a] = (hi - lo) / (nn[a] - 1);
            int i = (int) floor((tt - lo) / h[a]);
            i = i < 0 ? 0 : (i > nn[a] - 2 ? nn[a] - 2 : i);
            cell[a] = i;
            loc[a] = (tt - (lo + i * h[a])) / h[a];
        }
        double val = 0.0, df[3] = {0, 0, 0};
        if (dim == 1) {
            const int i = cell[0];
            const double b = loc[0], aa = 1.0 - b, hh = h[0];
            const double* y = c;
            const double* y2 = c + nx;
            val = aa * y[i] + b * y[i + 1] + ((aa * aa * aa - aa) * y2[i] + (b * b * b - b) * y2[i + 1]) * hh * hh / 6.0;
            df[0] = (y[i + 1] - y[i]) / hh + (-(3 * aa * aa - 1) * y2[i] + (3 * b * b - 1) * y2[i + 1]) * hh / 6.0;
        } else if (dim == 2) {
            const double* cc = c + 16 * (cell[0] + (nx - 1) * cell[1]);
            const double tq = loc[0], u = loc[1];
            const double tp[4] = {1, tq, tq * tq, tq * tq * tq}, up[4] = {1, u, u * u, u * u * u};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    const double k = cc[4 * a + b];
                    val += k * tp[a] * up[b];
                    if (a > 0) df[0] += k * a * tp[a - 1] * up[b];
                    if (b > 0) df[1] += k * b * tp[a] * up[b - 1];
                }
            df[0] /= h[0];
            df[1] /= h[1];
        } else {
            const double* cc = c + 64 * (cell[0] + (nx - 1) * (cell[1] + (ny - 1) * cell[2]));
            const double tq = loc[0], u = loc[1], wv = loc[2];
            const double tp[4] = {1, tq, tq * tq, tq * tq * tq}, up[4] = {1, u, u * u, u * u * u},
                         wp[4] = {1, wv, wv * wv, wv * wv * wv};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    for (int q = 0; q < 4; ++q) {
                        const double k = cc[a + 4 * b + 16 * q];
                        val += k * tp[a] * up[b] * wp[q];
                        if (a > 0) df[0] += k * a * tp[a - 1] * up[b] * wp[q];
                        if (b > 0) df[1] += k * b * tp[a] * up[b - 1] * wp[q];
                        if (q > 0) df[2] += k * q * tp[a] * up[b] * wp[q - 1];
                    }
            df[0] /= h[0];
            df[1] /= h[1];
            df[2] /= h[2];
        }
        cv[0] = s[0];
        e[0] = val;
        for (int a = 0; a < 3; ++a) w[a] = a < dim ? -df[a] * dtds[a] : 0.0;
    }
    __syncthreads();
    // ---- 力
    for (int a = 0; a < dim; ++a) {
        if (w[a] == 0.0) continue;
        const int kind = ip[2 + a];
        const int* ax = ip + 8 + 4 * a;
        const double* ex = dp + 12 + 4 * a;
        if (kind <= 2) {
            const int na = kind == 0 ? 4 : (kind == 1 ? 2 : 3);
            if (t < na)
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * ax[t] + q], w[a] * g[a][t][q]);
        } else if (kind == 3) {
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* ref = dp + (int) ex[1];
            const double* X = scr + (int) ex[2];
            const double coef = w[a] * dsdm[a];
            for (int i = t; i < m; i += blockDim.x) {
                const double ya = ref[3 * i] - cen[a][3], yb = ref[3 * i + 1] - cen[a][4], yc = ref[3 * i + 2] - cen[a][5];
                for (int q = 0; q < 3; ++q) {
                    const double rty = R[a][q] * ya + R[a][3 + q] * yb + R[a][6 + q] * yc;  // (Rᵀ ỹ)_q
                    atomicAdd(&f[3 * grp[i] + q], coef * ((X[3 * i + q] - cen[a][q]) - rty));
                }
            }
        } else if (kind == 5 || kind == 6) {
            const int* grp = ip + ax[0];
            const int m = ax[1], N = ax[2];
            const double* frames = dp + (int) ex[1];
            const double* X = scr + (int) ex[2];
            const double* FR = X + 3 * m;
            const double coef = w[a] * 2.0 / m;  // ∂s/∂x_i = Σ_k c_k (2/m)(x̃_i − R_kᵀ ỹ_ki)
            for (int i = t; i < m; i += blockDim.x) {
                double acc[3] = {0, 0, 0};
                for (int k = 0; k < N; ++k) {
                    const double* Rk = FR + 10 * k;
                    const double ck = Rk[9];
                    const double* Y = frames + 3 * m * k + 3 * i;
                    for (int q = 0; q < 3; ++q)
                        acc[q] += ck * ((X[3 * i + q] - cen[a][q]) - (Rk[q] * Y[0] + Rk[3 + q] * Y[1] + Rk[6 + q] * Y[2]));
                }
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * grp[i] + q], coef * acc[q]);
            }
        } else if (kind == 8) {
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            const double* X = scr + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x) {
                const double c = w[a] * (wt ? wt[i] : 1.0) * dsdm[a];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * grp[i] + q], c * (X[3 * i + q] - cen[a][q]));
            }
        } else if (kind == 7) {  // ∂s/∂x_i = −(w_i/W_A) ê(组 A),+(w_j/W_B) ê(组 B)
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            for (int i = t; i < na; i += blockDim.x) {
                const double c = -w[a] * (wt ? wt[i] : 1.0) * cen[a][3];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * A[i] + q], c * g[a][0][q]);
            }
            for (int i = t; i < nb; i += blockDim.x) {
                const double c = w[a] * (wt ? wt[na + i] : 1.0) * cen[a][4];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * B[i] + q], c * g[a][0][q]);
            }
        } else {
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const int p = (int) ex[1];
            const double r0p = kc_pow_int(ex[0], p);
            for (long k = t; k < (long) na * nb; k += blockDim.x) {
                const int i = A[k / nb], j = B[k % nb];
                if (i == j) continue;
                double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
                kc_min_image(d0, d1, d2, box);
                const double r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                const double rp = kc_pow_int(r, p);
                // ds/dr = −p r^(p−1) r0^p / (r0^p + r^p)²;F_i = w·ds/dr·(d/r),F_j = −F_i
                const double dsdr = -p * (rp / r) * r0p / ((r0p + rp) * (r0p + rp));
                const double cf = w[a] * dsdr / r;
                atomicAdd(&f[3 * i], cf * d0);
                atomicAdd(&f[3 * i + 1], cf * d1);
                atomicAdd(&f[3 * i + 2], cf * d2);
                atomicAdd(&f[3 * j], -cf * d0);
                atomicAdd(&f[3 * j + 1], -cf * d1);
                atomicAdd(&f[3 * j + 2], -cf * d2);
            }
        }
    }
}


// ---------------------------------------------------------------- cv_group(ABI 16,2026-12-16;P2.1 通用 CSE)
// 一次发射算 U 个唯一 CV 节点、K 个偏置消费者:节点只算一次,各消费者的 −dU/ds 累加到节点上,最后每个节点施力一次。
// 节点类型同 cv_table_bias 的轴(0 二面角、1 距离、2 角度、3 RMSD、4 配位数、5 路径、7 组心距离、8 回转半径);
// 有两个输出的节点:RMSD(out0 = √MSD,out1 = MSD)、路径(out0 = s,out1 = z),同一组帧的 MSD 只算一次。
// 布局(kc_api.h CV_GROUP):
//   ints:节点表 U × 8 [kind, ax0..ax3, 0, 0, 0](ax 同 pack_table);消费者表 K × 16(起点 8U)
//        [func, dim, node0..2, out0..2, table, nx, ny, nz, periodic, expo, part, cv];尾部 = 组原子下标
//   dbls:节点 ex U × 4(同 pack_table 的 e);消费者 K × 20(起点 4U)[κ, at, eps, offset, (lo, hi, clo, chi) × 3, 0 × 4];尾部
//   scratch:节点状态 U × 32(S0 S1 W0 W1 G[12] CEN[6] R[9] DSDM)+ 各节点的工作区(ex[2] 是相对 32U 的起点)
//   func:0 样条表(dim 1–3,table = 0..3 选 c0..c3);1 harmonic;2 upper_wall;3 lower_wall;
//        4 二面角模板偏置(同 TorsionBias:expo = 0 φ / 1 cos / 2 sin,nx = n,dbls 的 lo0、hi0 = A、B)
#define CVG_NS 32
#define CVG_S0 0
#define CVG_W0 2
#define CVG_G 4
#define CVG_CEN 16
#define CVG_R 22
#define CVG_DSDM 31
__global__ void k_cv_group(const double* x, const double* box, int n, const int* ip, const double* dp, int U, int K,
                           double* scr, double* f, double* parts, double* cvs, const double* c0, const double* c1,
                           const double* c2, const double* c3, int* err) {
    __shared__ double sh[KC_BLOCK];
    __shared__ int bad;
    const int t = threadIdx.x;
    double* wk = scr + (long) CVG_NS * U;  // 节点工作区
    if (t == 0) bad = 0;
    for (int a = t; a < U; a += blockDim.x) {
        double* st = scr + CVG_NS * a;
        st[CVG_W0] = st[CVG_W0 + 1] = 0.0;
        st[CVG_S0 + 1] = 0.0;
    }
    __syncthreads();
    // ---- 1a 小节点(二面角 / 距离 / 角度):每个线程一个
    for (int a = t; a < U; a += blockDim.x) {
        const int* nd = ip + 8 * a;
        if (nd[0] > 2) continue;
        double gg[4][3], sv = 0.0;
        if (nd[0] < 0 || !kc_small_axis(x, box, n, nd[0], nd + 1, sv, gg)) {
            bad = 1;
            continue;
        }
        double* st = scr + CVG_NS * a;
        st[CVG_S0] = sv;
        for (int k = 0; k < 4; ++k)
            for (int q = 0; q < 3; ++q) st[CVG_G + 3 * k + q] = gg[k][q];
    }
    __syncthreads();
    // ---- 1b 组节点:逐个,块协作
    for (int a = 0; a < U && !bad; ++a) {
        const int kind = ip[8 * a];
        if (kind <= 2) continue;
        const int* ax = ip + 8 * a + 1;
        const double* ex = dp + 4 * a;
        double* st = scr + CVG_NS * a;
        double* cen = st + CVG_CEN;
        double* R = st + CVG_R;
        if (kind == 3) {  // RMSD:out0 = √MSD,out1 = MSD
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* ref = dp + (int) ex[1];
            double* X = wk + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_center(x, box, grp, m, X, cen, sh);
            for (int q = 0; q < 3; ++q) {
                double vy = 0.0;
                for (int i = t; i < m; i += blockDim.x) vy += ref[3 * i + q];
                vy = kc_block_sum(vy, sh);
                if (t == 0) cen[3 + q] = vy / m;
                __syncthreads();
            }
            double S[3][3];
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q) {
                    double v = 0.0;
                    for (int i = t; i < m; i += blockDim.x) v += (X[3 * i + p] - cen[p]) * (ref[3 * i + q] - cen[3 + q]);
                    S[p][q] = kc_block_sum(v, sh);
                }
            if (t == 0) kc_tb_rotation(S, R);
            __syncthreads();
            double v = 0.0;
            for (int i = t; i < m; i += blockDim.x) {
                const double xa = X[3 * i] - cen[0], xb = X[3 * i + 1] - cen[1], xc = X[3 * i + 2] - cen[2];
                for (int q = 0; q < 3; ++q) {
                    const double d = R[3 * q] * xa + R[3 * q + 1] * xb + R[3 * q + 2] * xc - (ref[3 * i + q] - cen[3 + q]);
                    v += d * d;
                }
            }
            v = kc_block_sum(v, sh);
            if (t == 0) {
                st[CVG_S0 + 1] = v / m;
                st[CVG_S0] = sqrt(v / m);
                st[CVG_DSDM] = 2.0 / m;
            }
        } else if (kind == 5) {  // 路径:out0 = s,out1 = z;FR[10k + 9] 最后存归一化权重 w_k
            const int* grp = ip + ax[0];
            const int m = ax[1], N = ax[2];
            const double lam = ex[0];
            const double* frames = dp + (int) ex[1];
            double* X = wk + (int) ex[2];
            double* FR = X + 3 * m;
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_center(x, box, grp, m, X, cen, sh);
            for (int k = 0; k < N; ++k) {
                const double* Y = frames + 3 * m * k;
                double S[3][3];
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q) {
                        double v = 0.0;
                        for (int i = t; i < m; i += blockDim.x) v += (X[3 * i + p] - cen[p]) * Y[3 * i + q];
                        S[p][q] = kc_block_sum(v, sh);
                    }
                if (t == 0) kc_tb_rotation(S, FR + 10 * k);
                __syncthreads();
                const double* Rk = FR + 10 * k;
                double v = 0.0;
                for (int i = t; i < m; i += blockDim.x) {
                    const double xa = X[3 * i] - cen[0], xb = X[3 * i + 1] - cen[1], xc = X[3 * i + 2] - cen[2];
                    for (int q = 0; q < 3; ++q) {
                        const double d = Rk[3 * q] * xa + Rk[3 * q + 1] * xb + Rk[3 * q + 2] * xc - Y[3 * i + q];
                        v += d * d;
                    }
                }
                v = kc_block_sum(v, sh);
                if (t == 0) FR[10 * k + 9] = v / m;
                __syncthreads();
            }
            if (t == 0) {
                double dmin = FR[9];
                for (int k = 1; k < N; ++k) dmin = fmin(dmin, FR[10 * k + 9]);
                double sum = 0.0, ks = 0.0;
                for (int k = 0; k < N; ++k) {
                    const double ew = exp(-lam * (FR[10 * k + 9] - dmin));
                    sum += ew;
                    ks += (k + 1) * ew;
                }
                for (int k = 0; k < N; ++k) FR[10 * k + 9] = exp(-lam * (FR[10 * k + 9] - dmin)) / sum;
                st[CVG_S0] = ks / sum;
                st[CVG_S0 + 1] = -log(sum) / lam + dmin;
            }
        } else if (kind == 4) {  // 配位数
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const int p = (int) ex[1];
            const double r0p = kc_pow_int(ex[0], p);
            double v = 0.0;
            for (long k = t; k < (long) na * nb; k += blockDim.x) {
                const int i = A[k / nb], j = B[k % nb];
                if (i < 0 || i >= n || j < 0 || j >= n) {
                    bad = 1;
                    continue;
                }
                if (i == j) continue;
                double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
                kc_min_image(d0, d1, d2, box);
                v += r0p / (r0p + kc_pow_int(sqrt(d0 * d0 + d1 * d1 + d2 * d2), p));
            }
            v = kc_block_sum(v, sh);
            if (t == 0) st[CVG_S0] = v;
        } else if (kind == 7) {  // 组心距离:c_A、1/W_A、1/W_B 在 cen,c_B 在 R[0..2],单位向量在 G[0..2]
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            double* X = wk + (int) ex[2];
            for (int i = t; i < na; i += blockDim.x)
                if (A[i] < 0 || A[i] >= n) bad = 1;
            for (int i = t; i < nb; i += blockDim.x)
                if (B[i] < 0 || B[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_wcenter(x, box, A, na, wt, X, cen, &cen[3], sh);
            kc_tb_whole_wcenter(x, box, B, nb, wt ? wt + na : nullptr, X + 3 * na, R, &cen[4], sh);
            if (t == 0) {
                double d0 = R[0] - cen[0], d1 = R[1] - cen[1], d2 = R[2] - cen[2];
                kc_min_image(d0, d1, d2, box);
                const double r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                st[CVG_S0] = r;
                st[CVG_G] = d0 / r;
                st[CVG_G + 1] = d1 / r;
                st[CVG_G + 2] = d2 / r;
            }
        } else if (kind == 8) {  // 回转半径
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            double* X = wk + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x)
                if (grp[i] < 0 || grp[i] >= n) bad = 1;
            __syncthreads();
            if (bad) break;
            kc_tb_whole_wcenter(x, box, grp, m, wt, X, cen, &cen[3], sh);
            double v = 0.0;
            for (int i = t; i < m; i += blockDim.x) {
                const double d0 = X[3 * i] - cen[0], d1 = X[3 * i + 1] - cen[1], d2 = X[3 * i + 2] - cen[2];
                v += (wt ? wt[i] : 1.0) * (d0 * d0 + d1 * d1 + d2 * d2);
            }
            v = kc_block_sum(v, sh);
            if (t == 0) {
                st[CVG_S0] = sqrt(v * cen[3]);
                st[CVG_DSDM] = st[CVG_S0] > 0.0 ? cen[3] / st[CVG_S0] : 0.0;
            }
        } else if (t == 0) {
            bad = 1;
        }
        __syncthreads();
    }
    __syncthreads();
    if (bad) {
        if (t == 0) kc_flag(err, KC_ERR_INDEX);
        return;
    }
    // ---- 2 消费者:每个线程一个;−dU/ds 原子加到节点的 W
    const int* CI = ip + 8 * U;
    const double* CD = dp + 4 * U;
    for (int k = t; k < K; k += blockDim.x) {
        const int* I = CI + 16 * k;
        const double* P = CD + 20 * k;
        const int func = I[0], dim = I[1];
        double sv[3] = {0, 0, 0}, w[3] = {0, 0, 0}, val = 0.0;
        for (int a = 0; a < dim; ++a) sv[a] = scr[CVG_NS * I[2 + a] + CVG_S0 + I[5 + a]];
        if (func >= 1 && func <= 3) {
            double d = sv[0] - P[1];
            if (ip[8 * I[2]] == 0) {
                const double tp = 6.283185307179586476925286766559;
                d = d - tp * floor((d + 0.5 * tp) / tp);
            }
            const double kap = P[0], eps = P[2], off = P[3];
            const int expo = I[13];
            double dv = 0.0;
            if (func == 1) {
                val = 0.5 * kap * d * d;
                dv = kap * d;
            } else if (func == 2) {
                const double u = (d + off) / eps;
                if (u > 0.0) {
                    val = kap * kc_pow_int(u, expo);
                    dv = kap * expo * kc_pow_int(u, expo - 1) / eps;
                }
            } else {
                const double u = -(d - off) / eps;
                if (u > 0.0) {
                    val = kap * kc_pow_int(u, expo);
                    dv = -kap * expo * kc_pow_int(u, expo - 1) / eps;
                }
            }
            w[0] = -dv;
        } else if (func == 4) {  // 二面角模板偏置(同 TorsionBias)
            const double kap = P[0], at = P[1], A = P[4], B = P[5];
            const int fs = I[13], nper = I[9];
            double s, dsdphi, dd;
            if (fs == 0) {
                const double tp = 6.283185307179586476925286766559;
                s = sv[0];
                dsdphi = 1.0;
                dd = (s - at) - tp * floor(((s - at) + 0.5 * tp) / tp);
            } else {
                double sp, cp;
                sincos(sv[0], &sp, &cp);
                double Cn = cp, Sn = sp;
                for (int q = 1; q < nper; ++q) {
                    const double tq = Cn * cp - Sn * sp;
                    Sn = Cn * sp + Sn * cp;
                    Cn = tq;
                }
                if (fs == 1) {
                    s = A * Cn + B * Sn;
                    dsdphi = nper * (B * Cn - A * Sn);
                } else {
                    s = A * Sn - B * Cn;
                    dsdphi = nper * (A * Cn + B * Sn);
                }
                dd = s - at;
            }
            val = 0.5 * kap * dd * dd;
            w[0] = -kap * dd * dsdphi;
            sv[0] = s;  // record = 该算子的 CV(同 TorsionBias)
        } else if (func == 0) {
            const int nn[3] = {I[9], I[10], I[11]};
            const int periodic = I[12];
            const double* c = I[8] == 0 ? c0 : (I[8] == 1 ? c1 : (I[8] == 2 ? c2 : c3));
            double loc[3] = {0, 0, 0}, h[3] = {1, 1, 1}, dtds[3] = {1, 1, 1};
            int cell[3] = {0, 0, 0};
            for (int a = 0; a < dim; ++a) {
                const double lo = P[4 + 4 * a], hi = P[5 + 4 * a], clo = P[6 + 4 * a], chi = P[7 + 4 * a];
                double tt;
                if (periodic) {
                    const double Pp = hi - lo;
                    tt = lo + ((sv[a] - lo) - floor((sv[a] - lo) / Pp) * Pp);
                } else {
                    tt = sv[a] < clo ? clo : (sv[a] > chi ? chi : sv[a]);
                    dtds[a] = (sv[a] > clo && sv[a] < chi) ? 1.0 : 0.0;
                }
                h[a] = (hi - lo) / (nn[a] - 1);
                int i = (int) floor((tt - lo) / h[a]);
                i = i < 0 ? 0 : (i > nn[a] - 2 ? nn[a] - 2 : i);
                cell[a] = i;
                loc[a] = (tt - (lo + i * h[a])) / h[a];
            }
            double df[3] = {0, 0, 0};
            const int nx = nn[0], ny = nn[1];
            if (dim == 1) {
                const int i = cell[0];
                const double b = loc[0], aa = 1.0 - b, hh = h[0];
                const double* y = c;
                const double* y2 = c + nx;
                val = aa * y[i] + b * y[i + 1] + ((aa * aa * aa - aa) * y2[i] + (b * b * b - b) * y2[i + 1]) * hh * hh / 6.0;
                df[0] = (y[i + 1] - y[i]) / hh + (-(3 * aa * aa - 1) * y2[i] + (3 * b * b - 1) * y2[i + 1]) * hh / 6.0;
            } else if (dim == 2) {
                const double* cc = c + 16 * (cell[0] + (nx - 1) * cell[1]);
                const double tq = loc[0], u = loc[1];
                const double tp[4] = {1, tq, tq * tq, tq * tq * tq}, up[4] = {1, u, u * u, u * u * u};
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) {
                        const double kk = cc[4 * a + b];
                        val += kk * tp[a] * up[b];
                        if (a > 0) df[0] += kk * a * tp[a - 1] * up[b];
                        if (b > 0) df[1] += kk * b * tp[a] * up[b - 1];
                    }
                df[0] /= h[0];
                df[1] /= h[1];
            } else {
                const double* cc = c + 64 * (cell[0] + (nx - 1) * (cell[1] + (ny - 1) * cell[2]));
                const double tq = loc[0], u = loc[1], wv = loc[2];
                const double tp[4] = {1, tq, tq * tq, tq * tq * tq}, up[4] = {1, u, u * u, u * u * u},
                             wp[4] = {1, wv, wv * wv, wv * wv * wv};
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b)
                        for (int q = 0; q < 4; ++q) {
                            const double kk = cc[a + 4 * b + 16 * q];
                            val += kk * tp[a] * up[b] * wp[q];
                            if (a > 0) df[0] += kk * a * tp[a - 1] * up[b] * wp[q];
                            if (b > 0) df[1] += kk * b * tp[a] * up[b - 1] * wp[q];
                            if (q > 0) df[2] += kk * q * tp[a] * up[b] * wp[q - 1];
                        }
                df[0] /= h[0];
                df[1] /= h[1];
                df[2] /= h[2];
            }
            for (int a = 0; a < dim; ++a) w[a] = -df[a] * dtds[a];
        } else {
            kc_flag(err, KC_ERR_INDEX);
            continue;
        }
        parts[I[14]] = val;
        cvs[I[15]] = sv[0];
        for (int a = 0; a < dim; ++a)
            if (w[a] != 0.0) atomicAdd(&scr[CVG_NS * I[2 + a] + CVG_W0 + I[5 + a]], w[a]);
    }
    __syncthreads();
    // ---- 3a 小节点施力:每个线程一个
    for (int a = t; a < U; a += blockDim.x) {
        const int* nd = ip + 8 * a;
        if (nd[0] > 2) continue;
        const double* st = scr + CVG_NS * a;
        const double wa = st[CVG_W0];
        if (wa == 0.0) continue;
        const int na = nd[0] == 0 ? 4 : (nd[0] == 1 ? 2 : 3);
        for (int k = 0; k < na; ++k)
            for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * nd[1 + k] + q], wa * st[CVG_G + 3 * k + q]);
    }
    // ---- 3b 组节点施力:逐个,块协作
    for (int a = 0; a < U; ++a) {
        const int kind = ip[8 * a];
        if (kind <= 2) continue;
        const int* ax = ip + 8 * a + 1;
        const double* ex = dp + 4 * a;
        const double* st = scr + CVG_NS * a;
        const double w0 = st[CVG_W0], w1 = st[CVG_W0 + 1];
        if (w0 == 0.0 && w1 == 0.0) continue;
        const double* cen = st + CVG_CEN;
        const double* R = st + CVG_R;
        if (kind == 3) {
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* ref = dp + (int) ex[1];
            const double* X = wk + (int) ex[2];
            const double rms = st[CVG_S0];
            const double coef = (w0 * (rms > 0.0 ? 0.5 / rms : 0.0) + w1) * st[CVG_DSDM];
            for (int i = t; i < m; i += blockDim.x) {
                const double ya = ref[3 * i] - cen[3], yb = ref[3 * i + 1] - cen[4], yc = ref[3 * i + 2] - cen[5];
                for (int q = 0; q < 3; ++q) {
                    const double rty = R[q] * ya + R[3 + q] * yb + R[6 + q] * yc;
                    atomicAdd(&f[3 * grp[i] + q], coef * ((X[3 * i + q] - cen[q]) - rty));
                }
            }
        } else if (kind == 5) {
            const int* grp = ip + ax[0];
            const int m = ax[1], N = ax[2];
            const double lam = ex[0];
            const double* frames = dp + (int) ex[1];
            const double* X = wk + (int) ex[2];
            const double* FR = X + 3 * m;
            const double s = st[CVG_S0];
            for (int i = t; i < m; i += blockDim.x) {
                double acc[3] = {0, 0, 0};
                for (int k = 0; k < N; ++k) {
                    const double* Rk = FR + 10 * k;
                    const double wkk = Rk[9];
                    const double ck = w0 * (-lam * wkk * ((k + 1) - s)) + w1 * wkk;  // Σ_out w_out ∂out/∂d_k
                    const double* Y = frames + 3 * m * k + 3 * i;
                    for (int q = 0; q < 3; ++q)
                        acc[q] += ck * ((X[3 * i + q] - cen[q]) - (Rk[q] * Y[0] + Rk[3 + q] * Y[1] + Rk[6 + q] * Y[2]));
                }
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * grp[i] + q], (2.0 / m) * acc[q]);
            }
        } else if (kind == 8) {
            const int* grp = ip + ax[0];
            const int m = ax[1];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            const double* X = wk + (int) ex[2];
            for (int i = t; i < m; i += blockDim.x) {
                const double c = w0 * (wt ? wt[i] : 1.0) * st[CVG_DSDM];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * grp[i] + q], c * (X[3 * i + q] - cen[q]));
            }
        } else if (kind == 7) {
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const double* wt = ex[0] >= 0.0 ? dp + (int) ex[0] : nullptr;
            for (int i = t; i < na; i += blockDim.x) {
                const double c = -w0 * (wt ? wt[i] : 1.0) * cen[3];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * A[i] + q], c * st[CVG_G + q]);
            }
            for (int i = t; i < nb; i += blockDim.x) {
                const double c = w0 * (wt ? wt[na + i] : 1.0) * cen[4];
                for (int q = 0; q < 3; ++q) atomicAdd(&f[3 * B[i] + q], c * st[CVG_G + q]);
            }
        } else if (kind == 4) {
            const int* A = ip + ax[0];
            const int* B = ip + ax[2];
            const int na = ax[1], nb = ax[3];
            const int p = (int) ex[1];
            const double r0p = kc_pow_int(ex[0], p);
            for (long k = t; k < (long) na * nb; k += blockDim.x) {
                const int i = A[k / nb], j = B[k % nb];
                if (i == j) continue;
                double d0 = x[3 * i] - x[3 * j], d1 = x[3 * i + 1] - x[3 * j + 1], d2 = x[3 * i + 2] - x[3 * j + 2];
                kc_min_image(d0, d1, d2, box);
                const double r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                const double rp = kc_pow_int(r, p);
                const double dsdr = -p * (rp / r) * r0p / ((r0p + rp) * (r0p + rp));
                const double cf = w0 * dsdr / r;
                atomicAdd(&f[3 * i], cf * d0);
                atomicAdd(&f[3 * i + 1], cf * d1);
                atomicAdd(&f[3 * i + 2], cf * d2);
                atomicAdd(&f[3 * j], -cf * d0);
                atomicAdd(&f[3 * j + 1], -cf * d1);
                atomicAdd(&f[3 * j + 2], -cf * d2);
            }
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" int kc_cv_table(const double* x, const double* box, int n, const int* ints, const double* dbls, int nx,
                           int ny, int nz, const double* coeffs, double* scratch, double* forces, double* e_partial,
                           double* cv_value) {
    if (!x || !ints || !dbls || !coeffs || !scratch || !forces || !e_partial || !cv_value || n <= 0 || nx < 2)
        return kc_set_error(KC_ERR_ARG, "cv_table_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_table_bias(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_table<<<1, KC_BLOCK, 0, kc_stream()>>>(x, box, n, ints, dbls, nx, ny, nz, coeffs, scratch, forces, e_partial,
                                                cv_value, err, 0, 0, 0.0, 0.0, 1.0, 0.0);
    return kc_launch_check("cv_table_bias");
}

extern "C" int kc_cv_bias(const double* x, const double* box, int n, const int* ints, const double* dbls, int func,
                          int expo, double kap, double at, double eps, double off, double* scratch, double* forces,
                          double* e_partial, double* cv_value) {
    if (!x || !ints || !dbls || !scratch || !forces || !e_partial || !cv_value || n <= 0 || func < 1 || func > 3 ||
        expo < 1 || !(eps > 0.0))
        return kc_set_error(KC_ERR_ARG, "cv_bias: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_bias(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_table<<<1, KC_BLOCK, 0, kc_stream()>>>(x, box, n, ints, dbls, 2, 0, 0, nullptr, scratch, forces, e_partial,
                                                cv_value, err, func, expo, kap, at, eps, off);
    return kc_launch_check("cv_bias");
}

// ABI 16(2026-12-16,P2.1):cv_group,一次发射 U 个唯一 CV 节点 + K 个消费者(布局见 k_cv_group 前的注释与 kc_api.h)
extern "C" int kc_cv_group(const double* x, const double* box, int n, const int* ints, const double* dbls, int U, int K,
                           double* scratch, double* forces, double* parts, double* cvs, const double* c0, const double* c1,
                           const double* c2, const double* c3) {
    if (!x || !ints || !dbls || !scratch || !forces || !parts || !cvs || n <= 0 || U <= 0 || K <= 0)
        return kc_set_error(KC_ERR_ARG, "cv_group: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "cv_group(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_cv_group<<<1, KC_BLOCK, 0, kc_stream()>>>(x, box, n, ints, dbls, U, K, scratch, forces, parts, cvs, c0, c1, c2, c3,
                                                err);
    return kc_launch_check("cv_group");
}

// ABI 16:给 kc_kernel_info 取资源用(templates.cu kernel_ptr 11 / 12)
extern "C" const void* kc_cv_kernel_ptr(int which) {
    return which == 0 ? (const void*)k_cv_group : (const void*)k_cv_table;
}
