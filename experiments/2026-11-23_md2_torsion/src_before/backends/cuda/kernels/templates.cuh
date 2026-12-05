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
constexpr int DIST_NI = 4, DIST_ND = 2;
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
