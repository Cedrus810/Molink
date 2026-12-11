// V1-1 预编译模板实例化(RFC V1 两种 lowering 之一;docs/KERNELCRAFT_V1_PLAN_DRAFT.md §4)。
//
// 两类模板:
// 1. 批量(水平)模板 k_batch<Op>:同一 type 的多个算子合成一次 launch;每个算子的参数在
//    设备端描述符表里,blockIdx.y = 算子序号。能量/record 仍按算子分别写回各自的槽位
//    (IR 语义不变:每个产力算子一个 energy partial,05 SS-5)。
// 2. 逐元素(纵向)链模板 k_chain<Ops...>:同一下标上依次施加若干逐元素算子(VV kick → drift),
//    中间值仍写回(v_half 有 IR 消费者 vv_v_half2)。
//
// 数学形式逐字照抄 B1 的 unfused kernel(forces.cu / cv.cu / vv.cu),不共享代码、不改 B1。
// 归约顺序与 B1 一致(每算子一个 block,步长 256 累加 + kc_block_sum 固定树)。
#pragma once
#include "common.cuh"

namespace kc_tpl {

// ---------------------------------------------------------------- 描述符(主机按此布局打包)
// distance:ints[4] = (i, j, part_idx, cv_idx);dbls[2] = (k, d0)
// contact :ints[8] = (a_off, na, b_off, nb, p, part_idx, cv_idx, s_off);dbls[3] = (r0, k, c0)
// torsion :ints[8] = (a0, a1, a2, a3, func, nper, part_idx, cv_idx);dbls[4] = (k, at, A, B),
//          A = c·cos(n·x0)、B = c·sin(n·x0)(主机预算;func 0 时不用)(M-D 第二段,ABI 12)
constexpr int DIST_NI = 4, DIST_ND = 2;
constexpr int TORS_NI = 8, TORS_ND = 4;
// torsion 共享(ABI 13,CSE lowering):ints = 成员表 [TORS_NI × nop](与 torsion batch 同布局、同成员序)
//   + 分组表 [TSH_GI × ng] = (a0, a1, a2, a3, start, count) + 成员序表 [nop](分组 g 的成员是 order[start, start + count))
constexpr int TSH_GI = 6;
constexpr int CONT_NI = 8, CONT_ND = 3;

__device__ inline void pair_d(const double* x, const double* box, int a, int b, double& dx,
                              double& dy, double& dz, double& r) {
    dx = x[3 * a] - x[3 * b];
    dy = x[3 * a + 1] - x[3 * b + 1];
    dz = x[3 * a + 2] - x[3 * b + 2];
    kc_min_image(dx, dy, dz, box);
    r = sqrt(dx * dx + dy * dy + dz * dz);
}

__device__ inline void add3(double* f, int i, double c, double dx, double dy, double dz) {
    atomicAdd(&f[3 * i], c * dx);
    atomicAdd(&f[3 * i + 1], c * dy);
    atomicAdd(&f[3 * i + 2], c * dz);
}

// ---------------------------------------------------------------- 批量算子
struct DistanceBias {  // 与 cv.cu k_cv_distance 同式
    __device__ static void run(const double* x, const double* box, int n, const int* I,
                               const double* P, double* f, double* parts, double* cvs,
                               int* err) {
        if (threadIdx.x != 0 || blockIdx.x != 0) return;
        const int i = I[0], j = I[1];
        if (i < 0 || i >= n || j < 0 || j >= n || i == j) {
            kc_flag(err, KC_ERR_INDEX);
            return;
        }
        const double k = P[0], d0 = P[1];
        double dx = x[3 * i] - x[3 * j], dy = x[3 * i + 1] - x[3 * j + 1],
               dz = x[3 * i + 2] - x[3 * j + 2];
        kc_min_image(dx, dy, dz, box);
        double d = sqrt(dx * dx + dy * dy + dz * dz);
        cvs[I[3]] = d;
        parts[I[2]] = 0.5 * k * (d - d0) * (d - d0);
        double c = -k * (d - d0) / d;
        add3(f, i, c, dx, dy, dz);
        add3(f, j, -c, dx, dy, dz);
    }
};

struct TorsionBias {  // 与 cv.cu k_cv_torsion 同式(不共享代码)
    __device__ static void run(const double* x, const double* box, int n, const int* I,
                               const double* P, double* f, double* parts, double* cvs,
                               int* err) {
        if (threadIdx.x != 0 || blockIdx.x != 0) return;
        const int i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3], func = I[4], nper = I[5];
        if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n || i3 < 0 || i3 >= n ||
            func < 0 || func > 2 || nper < 1) {
            kc_flag(err, KC_ERR_INDEX);
            return;
        }
        const double kap = P[0], at = P[1], A = P[2], B = P[3];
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
        cvs[I[7]] = s;
        parts[I[6]] = 0.5 * kap * dd * dd;
        const double g = -kap * dd * dsdphi;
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
};

// torsion 共享(ABI 13,docs/PLAN_2026-12-03_MOLINK_REMAINING_WORK.md §2 第 1 条):一个唯一二面角一个 warp
// (<<<ng, 32>>>;每组至多 32 个成员,主机 pack_torsion_shared 把更大的组拆开)。线程 t 负责组内第 t 个成员:
// 先把自己的成员参数读进寄存器,同时线程 0 算几何(用分组表里的原子序 = 第一个成员的原子序;反向的 4 元组 φ 相同,
// cse.py)放进 shared memory;同步后各成员照 TorsionBias 同式写自己的 cv / 能量(atan2、R 由需要的成员线程自己算),
// dU/dφ 按固定的 warp 归约树求和(确定),线程 0 一次施力(每个原子 3 个 atomicAdd,不再每个成员各 12 个)。
// 能量、cv 与 batch 逐位相同(成员原子序与分组相同时);力是同一组项换了求和次序。
// 2026-12-08 的前三版(一线程串行成员;warp 但 atan2 在线程 0;warp 但成员同步后才读参数)在 2080 Ti 上都比 batch 慢,
// nsys 13.3 / 13.0 vs batch 10.7 µs/次;第四版成员参数挪到同步之前仍 12.7 vs 10.4:∂φ/∂x(FP64 除法)排在归约之后,
// 本版由空闲 lane 与成员并行算。
__global__ void k_torsion_shared(const double* x, const double* box, int n, const int* ints,
                                 const double* dbls, int nop, int ng, double* f, double* parts,
                                 double* cvs, int* err) {
    __shared__ double sg[20];  // 0–2 b0、3–5 b1、6–8 b2、9–11 n1、12–14 n2、15 b1n、16 a2、17 c2、18 X、19 Y
    __shared__ double sgr[12];  // ∂φ/∂x:原子 0–3 各 3 个分量(与成员计算并行,由空闲的 lane 算)
    const int* G = ints + TORS_NI * nop + TSH_GI * blockIdx.x;
    const int* order = ints + TORS_NI * nop + TSH_GI * ng;
    const int i0 = G[0], i1 = G[1], i2 = G[2], i3 = G[3], start = G[4], cnt = G[5];
    if (i0 < 0 || i0 >= n || i1 < 0 || i1 >= n || i2 < 0 || i2 >= n || i3 < 0 || i3 >= n ||
        start < 0 || cnt < 1 || cnt > 32 || start + cnt > nop) {
        if (threadIdx.x == 0) kc_flag(err, KC_ERR_INDEX);
        return;  // 整个 block 一起返回(条件对所有线程相同)
    }
    const int t = threadIdx.x;
    bool act = t < cnt;
    int func = 0, nper = 1, pi = 0, ci = 0;
    double kap = 0.0, at = 0.0, A = 0.0, B = 0.0;
    if (act) {  // 成员参数先读(与线程 0 的几何重叠)
        const int m = order[start + t];
        if (m < 0 || m >= nop) {
            kc_flag(err, KC_ERR_INDEX);
            act = false;
        } else {
            const int* I = ints + TORS_NI * m;
            const double* P = dbls + TORS_ND * m;
            func = I[4];
            nper = I[5];
            pi = I[6];
            ci = I[7];
            kap = P[0];
            at = P[1];
            A = P[2];
            B = P[3];
            if (func < 0 || func > 2 || nper < 1) {
                kc_flag(err, KC_ERR_INDEX);
                act = false;
            }
        }
    }
    if (t == 0) {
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
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            sg[d] = b0[d];
            sg[3 + d] = b1[d];
            sg[6 + d] = b2[d];
            sg[9 + d] = n1[d];
            sg[12 + d] = n2[d];
        }
        sg[15] = b1n;
        sg[16] = n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2];
        sg[17] = n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2];
        sg[18] = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];        // X
        sg[19] = b1n * (b0[0] * n2[0] + b0[1] * n2[1] + b0[2] * n2[2]);  // Y
    }
    __syncthreads();
    const int glane = cnt < 32 ? 31 : 0;  // 算 ∂φ/∂x 的 lane:有空闲 lane 时与成员并行(含 FP64 除法,不放在归约之后)
    if (t == glane) {
        const double b1n = sg[15], a2 = sg[16], c2 = sg[17];
        const double fg = sg[0] * sg[3] + sg[1] * sg[4] + sg[2] * sg[5];
        const double hg = sg[6] * sg[3] + sg[7] * sg[4] + sg[8] * sg[5];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            const double n1 = sg[9 + d], n2 = sg[12 + d];
            sgr[d] = -(b1n / a2) * n1;
            sgr[3 + d] = (b1n / a2 + fg / (a2 * b1n)) * n1 + hg / (c2 * b1n) * n2;
            sgr[6 + d] = -(hg / (c2 * b1n)) * n2 - fg / (a2 * b1n) * n1 - (b1n / c2) * n2;
            sgr[9 + d] = (b1n / c2) * n2;
        }
    }
    double gl = 0.0;
    if (act) {
        const double X = sg[18], Y = sg[19];
        const double tp = 6.283185307179586476925286766559;
        double s, dsdphi, dd;
        if (func == 0) {
            s = atan2(Y, X);
            dsdphi = 1.0;
            dd = (s - at) - tp * floor(((s - at) + 0.5 * tp) / tp);
        } else {  // 同 TorsionBias:cos φ、sin φ 连乘 n 次,不调用双精度 cos / sin
            const double R = sqrt(X * X + Y * Y), cp = X / R, sp = Y / R;
            double Cn = cp, Sn = sp;
            for (int r = 1; r < nper; ++r) {
                const double u = Cn * cp - Sn * sp;
                Sn = Cn * sp + Sn * cp;
                Cn = u;
            }
            if (func == 1) {
                s = A * Cn + B * Sn;
                dsdphi = nper * (B * Cn - A * Sn);
            } else {
                s = A * Sn - B * Cn;
                dsdphi = nper * (A * Cn + B * Sn);
            }
            dd = s - at;
        }
        cvs[ci] = s;
        parts[pi] = 0.5 * kap * dd * dd;
        gl = -kap * dd * dsdphi;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gl += __shfl_down_sync(0xffffffffu, gl, o);  // 固定归约树(blockDim = 32)
    __syncwarp();  // sgr 对 lane 0 可见(block 就是一个 warp)
    if (t != 0) return;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        atomicAdd(&f[3 * i0 + d], gl * sgr[d]);
        atomicAdd(&f[3 * i1 + d], gl * sgr[3 + d]);
        atomicAdd(&f[3 * i2 + d], gl * sgr[6 + d]);
        atomicAdd(&f[3 * i3 + d], gl * sgr[9 + d]);
    }
}

template <class Op, int NI, int ND>
__global__ void k_batch(const double* x, const double* box, int n, const int* ints,
                        const double* dbls, double* f, double* parts, double* cvs, int* err) {
    const int o = blockIdx.y;
    Op::run(x, box, n, ints + NI * o, dbls + ND * o, f, parts, cvs, err);
}

// contact 三段(与 cv.cu 的 k_contact_s / k_reduce_sum + k_contact_e / k_contact_f 同式同序)
__global__ void k_contact_s_batch(const double* x, const double* box, int n, const int* gidx,
                                  const int* ints, const double* dbls, double* s, int* err) {
    const int* I = ints + CONT_NI * blockIdx.y;
    const long np = (long)I[1] * I[3];
    const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= np) return;
    const int a = gidx[I[0] + t / I[3]], b = gidx[I[2] + t % I[3]];
    double* so = s + I[7];
    if (a < 0 || a >= n || b < 0 || b >= n) {
        kc_flag(err, KC_ERR_INDEX);
        so[t] = 0.0;
        return;
    }
    if (a == b) {
        so[t] = 0.0;
        return;
    }
    double dx, dy, dz, r;
    pair_d(x, box, a, b, dx, dy, dz, r);
    const double r0 = dbls[CONT_ND * blockIdx.y], p = I[4];
    double rp = pow(r, (int)p), r0p = pow(r0, (int)p);
    so[t] = r0p / (r0p + rp);
}

__global__ void k_contact_reduce_batch(const int* ints, const double* dbls, const double* s,
                                       double* parts, double* cvs) {
    __shared__ double sh[KC_BLOCK];
    const int* I = ints + CONT_NI * blockIdx.x;
    const double* P = dbls + CONT_ND * blockIdx.x;
    const long np = (long)I[1] * I[3];
    const double* so = s + I[7];
    double v = 0.0;
    for (long i = threadIdx.x; i < np; i += blockDim.x) v += so[i];
    v = kc_block_sum(v, sh);
    if (threadIdx.x == 0) {
        cvs[I[6]] = v;
        parts[I[5]] = 0.5 * P[1] * (v - P[2]) * (v - P[2]);
    }
}

__global__ void k_contact_f_batch(const double* x, const double* box, int n, const int* gidx,
                                  const int* ints, const double* dbls, const double* cvs,
                                  double* f) {
    const int* I = ints + CONT_NI * blockIdx.y;
    const double* P = dbls + CONT_ND * blockIdx.y;
    const long np = (long)I[1] * I[3];
    const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= np) return;
    const int a = gidx[I[0] + t / I[3]], b = gidx[I[2] + t % I[3]];
    if (a < 0 || a >= n || b < 0 || b >= n || a == b) return;
    double dx, dy, dz, r;
    pair_d(x, box, a, b, dx, dy, dz, r);
    const int p = I[4];
    const double r0 = P[0], k = P[1], c0 = P[2];
    double rp = pow(r, p), r0p = pow(r0, p);
    double ds = -p * (rp / r) * r0p / ((rp + r0p) * (rp + r0p));
    double c = -k * (cvs[I[6]] - c0) * ds / r;
    add3(f, a, c, dx, dy, dz);
    add3(f, b, -c, dx, dy, dz);
}

// contact 单 block 融合(V1-6;RFC §3.1 F5"仅在严格满足 block 内条件时做单 kernel 方案"):
// 一个 block 一个算子,s → block 内固定树归约得 C → 施力,一个 kernel、无 s scratch。
// 线程 t 依 i = t, t+256, … 计算 s 并就地累加——与 kc_reduce_sum / k_contact_reduce_batch 的逐线程
// 累加次序相同,随后同一棵 kc_block_sum 树 → C、能量与 unfused 逐位相同;力的 atomic 次序不同。
// 代价:一个算子的全部原子对由一个 block 串行处理(RFC §3.3"可并行的工作被串行化"),
// 原子对多时比三段式(s / f 铺满整个 GPU)慢——这是 V1-6 cost model 要识别的负例。
__global__ void k_contact_block_batch(const double* x, const double* box, int n, const int* gidx,
                                      const int* ints, const double* dbls, double* parts,
                                      double* cvs, double* f, int* err) {
    __shared__ double sh[KC_BLOCK];
    const int* I = ints + CONT_NI * blockIdx.x;
    const double* P = dbls + CONT_ND * blockIdx.x;
    const long np = (long)I[1] * I[3];
    const int p = I[4];
    const double r0 = P[0], k = P[1], c0 = P[2];
    double v = 0.0;
    for (long t = threadIdx.x; t < np; t += blockDim.x) {
        const int a = gidx[I[0] + t / I[3]], b = gidx[I[2] + t % I[3]];
        double s = 0.0;
        if (a < 0 || a >= n || b < 0 || b >= n) {
            kc_flag(err, KC_ERR_INDEX);
        } else if (a != b) {
            double dx, dy, dz, r;
            pair_d(x, box, a, b, dx, dy, dz, r);
            double rp = pow(r, p), r0p = pow(r0, p);
            s = r0p / (r0p + rp);
        }
        v += s;
    }
    const double C = kc_block_sum(v, sh);  // 全 block 同值
    if (threadIdx.x == 0) {
        cvs[I[6]] = C;
        parts[I[5]] = 0.5 * k * (C - c0) * (C - c0);
    }
    for (long t = threadIdx.x; t < np; t += blockDim.x) {
        const int a = gidx[I[0] + t / I[3]], b = gidx[I[2] + t % I[3]];
        if (a < 0 || a >= n || b < 0 || b >= n || a == b) continue;
        double dx, dy, dz, r;
        pair_d(x, box, a, b, dx, dy, dz, r);
        double rp = pow(r, p), r0p = pow(r0, p);
        double ds = -p * (rp / r) * r0p / ((rp + r0p) * (rp + r0p));
        double c = -k * (C - c0) * ds / r;
        add3(f, a, c, dx, dy, dz);
        add3(f, b, -c, dx, dy, dz);
    }
}

// ---------------------------------------------------------------- 逐元素链
struct ElemArgs {
    const double* v;      // 速度(kick 输入)
    const double* f;      // 力(kick 输入)
    const double* inv_m;  // 1/m
    const double* x;      // 坐标(drift 输入)
    double* v_half;       // kick 输出(drift 读它)
    double* x_new;        // drift 输出
    double half_dt, dt;
};

struct Kick {  // 与 vv.cu k_vv_kick 同式
    __device__ static void apply(const ElemArgs& a, long t) {
        a.v_half[t] = a.v[t] + a.half_dt * a.f[t] * a.inv_m[t / 3];
    }
};
struct Drift {  // 与 vv.cu k_vv_drift 同式
    __device__ static void apply(const ElemArgs& a, long t) {
        a.x_new[t] = a.x[t] + a.dt * a.v_half[t];
    }
};

template <class... Ops>
__global__ void k_chain(ElemArgs a, long m) {
    const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (t >= m) return;
    (Ops::apply(a, t), ...);  // 同一下标依次施加;v_half 先写后读,同线程内有序
}

}  // namespace kc_tpl
