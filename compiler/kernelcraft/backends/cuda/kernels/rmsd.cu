// rmsd_observer(05 §3:Kabsch;observer 只读、不产力,R-09)。
//
// 单 block 两阶段归约:去质心(不加权几何中心)→ 协方差 S = Σ x̃ ỹᵀ →
// Horn 四元数法:4×4 对称矩阵 K 的最大特征向量 = 最优真转动 q(自动排除镜像)
// → R(q) → 显式残差 RMSD = sqrt(mean |R x̃ − ỹ|²)。
// 用显式残差而不是 (Gx + Gy − 2λmax) 闭式:后者在 RMSD → 0 时有相减抵消,
// 精度只有 ~sqrt(ε)。特征分解用循环 Jacobi(4×4、固定最多 50 轮,
// 非对角元为 0 即提前停,不设人为收敛阈值)。
// 与 CPU oracle(SVD 路径)算法不同、不共享代码(04 §2.1)。
#include "common.cuh"

__device__ void kc_jacobi4(double A[4][4], double V[4][4]) {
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
                double t = (theta >= 0.0 ? 1.0 : -1.0) /
                           (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < 4; ++k) {  // A ← A·J
                    double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {  // A ← Jᵀ·A
                    double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 4; ++k) {  // V ← V·J
                    double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

__global__ void k_rmsd(const double* x, const int* g, int m, int n, const double* ref,
                       double* out, int* err) {
    __shared__ double sh[KC_BLOCK];
    __shared__ double cen[6];
    __shared__ double R[9];
    __shared__ int bad;
    const int t = threadIdx.x;
    if (t == 0) bad = 0;
    __syncthreads();
    for (int i = t; i < m; i += blockDim.x)
        if (g[i] < 0 || g[i] >= n) bad = 1;
    __syncthreads();
    if (bad) {
        if (t == 0) kc_flag(err, KC_ERR_INDEX);
        return;
    }
    // 质心(x 组、ref)
    for (int c = 0; c < 3; ++c) {
        double vx = 0.0, vy = 0.0;
        for (int i = t; i < m; i += blockDim.x) {
            vx += x[3 * g[i] + c];
            vy += ref[3 * i + c];
        }
        vx = kc_block_sum(vx, sh);
        vy = kc_block_sum(vy, sh);
        if (t == 0) {
            cen[c] = vx / m;
            cen[3 + c] = vy / m;
        }
        __syncthreads();
    }
    // 协方差 S[a][b] = Σ x̃_a ỹ_b
    double S[3][3];
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            double v = 0.0;
            for (int i = t; i < m; i += blockDim.x)
                v += (x[3 * g[i] + a] - cen[a]) * (ref[3 * i + b] - cen[3 + b]);
            S[a][b] = kc_block_sum(v, sh);
        }
    }
    if (t == 0) {
        const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2], Syx = S[1][0],
                     Syy = S[1][1], Syz = S[1][2], Szx = S[2][0], Szy = S[2][1],
                     Szz = S[2][2];
        double K[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                          {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                          {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                          {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
        double V[4][4];
        kc_jacobi4(K, V);
        int best = 0;
        for (int k = 1; k < 4; ++k)
            if (K[k][k] > K[best][best]) best = k;
        double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
        double nq = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        q0 /= nq; q1 /= nq; q2 /= nq; q3 /= nq;
        R[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
        R[1] = 2.0 * (q1 * q2 - q0 * q3);
        R[2] = 2.0 * (q1 * q3 + q0 * q2);
        R[3] = 2.0 * (q1 * q2 + q0 * q3);
        R[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;
        R[5] = 2.0 * (q2 * q3 - q0 * q1);
        R[6] = 2.0 * (q1 * q3 - q0 * q2);
        R[7] = 2.0 * (q2 * q3 + q0 * q1);
        R[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
    }
    __syncthreads();
    // 显式残差
    double v = 0.0;
    for (int i = t; i < m; i += blockDim.x) {
        double xa = x[3 * g[i]] - cen[0], xb = x[3 * g[i] + 1] - cen[1],
               xc = x[3 * g[i] + 2] - cen[2];
        for (int a = 0; a < 3; ++a) {
            double d = R[3 * a] * xa + R[3 * a + 1] * xb + R[3 * a + 2] * xc -
                       (ref[3 * i + a] - cen[3 + a]);
            v += d * d;
        }
    }
    v = kc_block_sum(v, sh);
    if (t == 0) out[0] = sqrt(v / m);
}

extern "C" int kc_rmsd_observer(const double* x, const int* group, int m, int n,
                                const double* ref, double* rmsd) {
    if (!x || !group || !ref || !rmsd || m <= 0 || n <= 0)
        return kc_set_error(KC_ERR_ARG, "rmsd_observer: 参数非法");
    KC_NO_ALIAS(x, sizeof(double) * 3 * n, rmsd, sizeof(double), "rmsd_observer(x, out)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_rmsd<<<1, KC_BLOCK, 0, kc_stream()>>>(x, group, m, n, ref, rmsd, err);
    return kc_launch_check("rmsd_observer");
}
