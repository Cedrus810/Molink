// 表偏置共用的设备几何函数(ABI 15,2026-12-15;cv.cu 与 rmsd.cu 都用)。
#pragma once
#include "common.cuh"

// 二面角 φ 与 ∂φ/∂x_k(Blondel–Karplus;与 cv.cu k_cv_torsion 同一式);原子越界返回 false。
__device__ inline bool kc_torsion_geom(const double* x, const double* box, int n, const int* a4, double& phi,
                                       double g[4][3]) {
    const int i0 = a4[0], i1 = a4[1], i2 = a4[2], i3 = a4[3];
    if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n || i3 < 0 || i3 >= n) return false;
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
    phi = atan2(b1n * (b0[0] * n2[0] + b0[1] * n2[1] + b0[2] * n2[2]), n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]);
    const double fg = b0[0] * b1[0] + b0[1] * b1[1] + b0[2] * b1[2];
    const double hg = b2[0] * b1[0] + b2[1] * b1[1] + b2[2] * b1[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {  // ∂φ/∂x_k(k_cv_torsion 里 g0..g3 的同一式)
        g[0][d] = -(b1n / a2) * n1[d];
        g[3][d] = (b1n / c2) * n2[d];
        g[1][d] = (b1n / a2 + fg / (a2 * b1n)) * n1[d] + hg / (c2 * b1n) * n2[d];
        g[2][d] = -(hg / (c2 * b1n)) * n2[d] - fg / (a2 * b1n) * n1[d] - (b1n / c2) * n2[d];
    }
    return true;
}

