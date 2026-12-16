// V1-1:模板的预编译实例化 + C ABI(实例化清单见 kc_tpl_instantiations;未在清单内的组合由
// Python lowering 回退到 B1 unfused kernel,RFC V1"全量 fallback")。
#include <vector>

#include "templates.cuh"

using namespace kc_tpl;

// 显式实例化(预编译进 .so;一架构一份)
template __global__ void kc_tpl::k_batch<DistanceBias, DIST_NI, DIST_ND>(
    const double*, const double*, int, const int*, const double*, double*, double*, double*,
    int*);
template __global__ void kc_tpl::k_batch<TorsionBias, TORS_NI, TORS_ND>(
    const double*, const double*, int, const int*, const double*, double*, double*, double*,
    int*);
template __global__ void kc_tpl::k_chain<Kick>(ElemArgs, long);
template __global__ void kc_tpl::k_chain<Drift>(ElemArgs, long);
template __global__ void kc_tpl::k_chain<Kick, Drift>(ElemArgs, long);

extern "C" {

const char* kc_tpl_instantiations(void) {
    return "batch:cv_distance_bias,batch:cv_contact_bias,chain:vv_v_half,chain:vv_x,"
           "chain:vv_v_half+vv_x,block:cv_contact_bias,batch:cv_torsion_bias,shared:cv_torsion_bias";
}

int kc_tpl_distance_batch(const double* x, const double* box, int n, const int* ints,
                          const double* dbls, int nop, double* forces, double* parts,
                          double* cvs) {
    if (!x || !ints || !dbls || !forces || !parts || !cvs || n <= 0 || nop <= 0 || nop > 65535)
        return kc_set_error(KC_ERR_ARG, "tpl_distance_batch: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "tpl_distance_batch(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_batch<DistanceBias, DIST_NI, DIST_ND><<<dim3(1, nop), 1, 0, kc_stream()>>>(x, box, n, ints, dbls, forces,
                                                                 parts, cvs, err);
    return kc_launch_check("tpl_distance_batch");
}

int kc_tpl_torsion_batch(const double* x, const double* box, int n, const int* ints,
                         const double* dbls, int nop, double* forces, double* parts, double* cvs) {
    if (!x || !ints || !dbls || !forces || !parts || !cvs || n <= 0 || nop <= 0 || nop > 65535)
        return kc_set_error(KC_ERR_ARG, "tpl_torsion_batch: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "tpl_torsion_batch(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_batch<TorsionBias, TORS_NI, TORS_ND><<<dim3(1, nop), 1, 0, kc_stream()>>>(x, box, n, ints, dbls,
                                                                   forces, parts, cvs, err);
    return kc_launch_check("tpl_torsion_batch");
}

// ABI 13:torsion 共享(CSE lowering;布局见 templates.cuh TSH_GI)
int kc_tpl_torsion_shared(const double* x, const double* box, int n, const int* ints,
                          const double* dbls, int nop, int ng, double* forces, double* parts,
                          double* cvs) {
    if (!x || !ints || !dbls || !forces || !parts || !cvs || n <= 0 || nop <= 0 || ng <= 0 ||
        ng > nop || ng > 65535)
        return kc_set_error(KC_ERR_ARG, "tpl_torsion_shared: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "tpl_torsion_shared(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_torsion_shared<<<ng, 32, 0, kc_stream()>>>(x, box, n, ints, dbls, nop, ng, forces, parts,
                                                 cvs, err);  // 一个唯一二面角一个 warp
    return kc_launch_check("tpl_torsion_shared");
}

int kc_tpl_contact_batch(const double* x, const double* box, int n, const int* gidx,
                         const int* ints, const double* dbls, int nop, long max_np,
                         double* forces, double* s, double* parts, double* cvs) {
    if (!x || !gidx || !ints || !dbls || !forces || !s || !parts || !cvs || n <= 0 ||
        nop <= 0 || nop > 65535 || max_np <= 0)
        return kc_set_error(KC_ERR_ARG, "tpl_contact_batch: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "tpl_contact_batch(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    const dim3 grid(kc_grid(max_np), nop);
    k_contact_s_batch<<<grid, KC_BLOCK, 0, kc_stream()>>>(x, box, n, gidx, ints, dbls, s, err);
    int rc = kc_launch_check("tpl_contact_batch/s");
    if (rc) return rc;
    k_contact_reduce_batch<<<nop, KC_BLOCK, 0, kc_stream()>>>(ints, dbls, s, parts, cvs);
    rc = kc_launch_check("tpl_contact_batch/reduce");
    if (rc) return rc;
    k_contact_f_batch<<<grid, KC_BLOCK, 0, kc_stream()>>>(x, box, n, gidx, ints, dbls, cvs, forces);
    return kc_launch_check("tpl_contact_batch/f");
}

static int chain_check(const char* where, int n) {
    return n > 0 ? KC_OK : kc_set_error(KC_ERR_ARG, where);
}

int kc_tpl_kick(const double* v, const double* f, const double* inv_m, int n, double dt,
                double* v_half) {
    if (!v || !f || !inv_m || !v_half) return kc_set_error(KC_ERR_ARG, "tpl_kick");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(v, xs, v_half, xs, "tpl_kick(v, out)");
    KC_NO_ALIAS(f, xs, v_half, xs, "tpl_kick(f, out)");
    int rc = chain_check("tpl_kick", n);
    if (rc) return rc;
    ElemArgs a{v, f, inv_m, nullptr, v_half, nullptr, 0.5 * dt, dt};
    k_chain<Kick><<<kc_grid(3L * n), KC_BLOCK, 0, kc_stream()>>>(a, 3L * n);
    return kc_launch_check("tpl_kick");
}

int kc_tpl_drift(const double* x, const double* v_half, int n, double dt, double* x_new) {
    if (!x || !v_half || !x_new) return kc_set_error(KC_ERR_ARG, "tpl_drift");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, x_new, xs, "tpl_drift(x, out)");
    KC_NO_ALIAS(v_half, xs, x_new, xs, "tpl_drift(v_half, out)");
    int rc = chain_check("tpl_drift", n);
    if (rc) return rc;
    ElemArgs a{nullptr, nullptr, nullptr, x, const_cast<double*>(v_half), x_new, 0.5 * dt, dt};
    k_chain<Drift><<<kc_grid(3L * n), KC_BLOCK, 0, kc_stream()>>>(a, 3L * n);
    return kc_launch_check("tpl_drift");
}

// vv_v_half ∘ vv_x 纵向链:一次 launch 写 v_half 与 x_new(两者都有 IR 消费者)
int kc_tpl_kick_drift(const double* v, const double* f, const double* inv_m, const double* x,
                      int n, double dt, double* v_half, double* x_new) {
    if (!v || !f || !inv_m || !x || !v_half || !x_new)
        return kc_set_error(KC_ERR_ARG, "tpl_kick_drift");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(v, xs, v_half, xs, "tpl_kick_drift(v, v_half)");
    KC_NO_ALIAS(f, xs, v_half, xs, "tpl_kick_drift(f, v_half)");
    KC_NO_ALIAS(x, xs, x_new, xs, "tpl_kick_drift(x, x_new)");
    KC_NO_ALIAS(v_half, xs, x_new, xs, "tpl_kick_drift(v_half, x_new)");
    int rc = chain_check("tpl_kick_drift", n);
    if (rc) return rc;
    ElemArgs a{v, f, inv_m, x, v_half, x_new, 0.5 * dt, dt};
    k_chain<Kick, Drift><<<kc_grid(3L * n), KC_BLOCK, 0, kc_stream()>>>(a, 3L * n);
    return kc_launch_check("tpl_kick_drift");
}

// ---------------------------------------------------------------- V1-6(ABI 10)
// contact 单 block 融合:nop 个 block × 256 线程,一个 kernel
int kc_tpl_contact_block(const double* x, const double* box, int n, const int* gidx,
                         const int* ints, const double* dbls, int nop, double* forces,
                         double* parts, double* cvs) {
    if (!x || !gidx || !ints || !dbls || !forces || !parts || !cvs || n <= 0 || nop <= 0 ||
        nop > 65535)
        return kc_set_error(KC_ERR_ARG, "tpl_contact_block: 参数非法");
    const size_t xs = sizeof(double) * 3 * n;
    KC_NO_ALIAS(x, xs, forces, xs, "tpl_contact_block(x, forces)");
    int* err = kc_err_ptr();
    if (!err) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    k_contact_block_batch<<<nop, KC_BLOCK, 0, kc_stream()>>>(x, box, n, gidx, ints, dbls, parts,
                                                             cvs, forces, err);
    return kc_launch_check("tpl_contact_block");
}

// kernel 资源与占用率(cost model 输入,读自编译好的二进制):out[4] = 寄存器/线程、local(spill)字节/线程、
// 静态 shared 字节/block、block = 256 时每 SM 最多驻留 block 数;out_sm[0] = SM 数。
// id:0 contact_s_batch 1 contact_reduce_batch 2 contact_f_batch 3 contact_block_batch
//     4 distance batch 5 chain kick∘drift 6 chain kick 7 chain drift 8 空 kernel(microbench)
//     9 torsion batch(ABI 12)  10 torsion shared(ABI 13)  11 cv_group  12 cv_table / cv_bias(ABI 16)
__global__ void k_empty() {}

static const void* kernel_ptr(int id) {
    switch (id) {
        case 0: return (const void*)k_contact_s_batch;
        case 1: return (const void*)k_contact_reduce_batch;
        case 2: return (const void*)k_contact_f_batch;
        case 3: return (const void*)k_contact_block_batch;
        case 4: return (const void*)k_batch<DistanceBias, DIST_NI, DIST_ND>;
        case 5: return (const void*)k_chain<Kick, Drift>;
        case 6: return (const void*)k_chain<Kick>;
        case 7: return (const void*)k_chain<Drift>;
        case 8: return (const void*)k_empty;
        case 9: return (const void*)k_batch<TorsionBias, TORS_NI, TORS_ND>;
        case 10: return (const void*)k_torsion_shared;
        case 11: return kc_cv_kernel_ptr(0);  // ABI 16:k_cv_group(table_bias.cu)
        case 12: return kc_cv_kernel_ptr(1);  // ABI 16:k_cv_table(单个 cv_bias / cv_table_bias 的 kernel)
    }
    return nullptr;
}

int kc_kernel_info(int id, int* out, int* out_sm) {
    const void* k = kernel_ptr(id);
    if (!k || !out || !out_sm) return kc_set_error(KC_ERR_ARG, "kernel_info: 参数非法");
    cudaFuncAttributes a;
    cudaError_t e = cudaFuncGetAttributes(&a, k);
    if (e) return kc_set_cuda_error(e, "cudaFuncGetAttributes");
    int nb = 0;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, KC_BLOCK, 0);
    if (e) return kc_set_cuda_error(e, "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    int dev = 0;
    cudaGetDevice(&dev);
    e = cudaDeviceGetAttribute(out_sm, cudaDevAttrMultiProcessorCount, dev);
    if (e) return kc_set_cuda_error(e, "cudaDeviceGetAttribute");
    out[0] = a.numRegs;
    out[1] = (int)a.localSizeBytes;
    out[2] = (int)a.sharedSizeBytes;
    out[3] = nb;
    return KC_OK;
}

// microbenchmark(cost model 标定;合成体系,数值无物理意义):每种 kind 背靠背发射 reps 次后同步,
// 返回每次发射的平均 GPU 墙钟 ms(cudaEvent)。param 含义:
//   0 空 kernel <<<1,1>>>(param 忽略)        1 空 kernel <<<param,256>>>(空 block 成本)
//   2 contact_s_batch 1 个算子、param 个原子对 3 contact_reduce_batch 同   4 contact_f_batch 同
//   5 contact_block_batch 同                   6 chain kick∘drift,n = param   7 chain kick,n = param
//   8 distance batch,param 个算子(<<<(1,param),1>>>)   9 torsion batch,param 个算子(同上;ABI 12)
static __global__ void k_fill_lattice(double* x, int n) {  // 简单立方格点,间距 0.3 nm
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int m = (int)ceil(cbrt((double)n));
    x[3 * i] = 0.3 * (i % m);
    x[3 * i + 1] = 0.3 * ((i / m) % m);
    x[3 * i + 2] = 0.3 * (i / (m * m));
}
static __global__ void k_iota(int* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = i;
}

// kind 11 / 12(2026-12-16,P2.1 / P2.4):cv_group 与单个 cv_bias 的发射(真 kernel,经 kc_cv_group / kc_cv_bias)。
//   11:cv_group,param = 唯一距离节点数 u,每个节点 2 个 harmonic 消费者(K = 2u),原子各不相同(n = 2u + 2)
//   12:单个 cv_bias(距离、harmonic),param 忽略;即"不分组时每个消费者一次发射"的成本
static int kc_microbench_cv(int kind, long param, int reps, double* out_ms) {
    const int u = kind == 11 ? (int)(param > 0 ? param : 1) : 1;
    const int K = kind == 11 ? 2 * u : 1;
    const int n = 2 * u + 2;
    std::vector<int> hi;
    std::vector<double> hd;
    if (kind == 11) {
        hi.assign(8L * u + 16L * K, 0);
        hd.assign(4L * u + 20L * K, 0.0);
        for (int a = 0; a < u; ++a) {
            int* N = &hi[8L * a];
            N[0] = 1; N[1] = 2 * a; N[2] = 2 * a + 1; N[3] = -1; N[4] = -1;
        }
        for (int k = 0; k < K; ++k) {
            int* I = &hi[8L * u + 16L * k];
            I[0] = 1; I[1] = 1; I[2] = k / 2; I[13] = 2; I[14] = k; I[15] = k;
            double* P = &hd[4L * u + 20L * k];
            P[0] = 1.0; P[1] = 0.3; P[2] = 1.0;
        }
    } else {
        hi.assign(20, -1);
        hi[0] = 1; hi[1] = 0; hi[2] = 1; hi[3] = hi[4] = hi[5] = hi[6] = hi[7] = 0; hi[8] = 0; hi[9] = 1;
        hd.assign(24, 0.0);
        hd[1] = 1.0;
    }
    double *x = nullptr, *f = nullptr, *scr = nullptr, *parts = nullptr, *cvs = nullptr, *dbls = nullptr;
    int* ints = nullptr;
    int rc = KC_OK;
    auto M = [&](void** p, size_t b) { return cudaMalloc(p, b) == cudaSuccess; };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    if (!M((void**)&x, 24L * n) || !M((void**)&f, 24L * n) || !M((void**)&scr, 8L * (32L * u + 8)) ||
        !M((void**)&parts, 8L * K) || !M((void**)&cvs, 8L * K) || !M((void**)&ints, 4L * hi.size()) ||
        !M((void**)&dbls, 8L * hd.size())) {
        rc = kc_set_error(KC_ERR_CUDA, "microbench: 分配失败");
    } else {
        k_fill_lattice<<<kc_grid(n), KC_BLOCK>>>(x, n);
        cudaMemset(f, 0, 24L * n);
        cudaMemcpy(ints, hi.data(), 4L * hi.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dbls, hd.data(), 8L * hd.size(), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        auto once = [&]() {
            return kind == 11 ? kc_cv_group(x, nullptr, n, ints, dbls, u, K, scr, f, parts, cvs, nullptr, nullptr, nullptr,
                                            nullptr)
                              : kc_cv_bias(x, nullptr, n, ints, dbls, 1, 2, 1.0, 0.3, 1.0, 0.0, scr, f, parts, cvs);
        };
        for (int w = 0; w < 3 && rc == KC_OK; ++w) rc = once();
        if (rc == KC_OK) {
            cudaEventRecord(e0);
            for (int r = 0; r < reps && rc == KC_OK; ++r) rc = once();
            cudaEventRecord(e1);
            cudaError_t ce = cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ce || cudaGetLastError()) rc = kc_set_error(KC_ERR_CUDA, "microbench: 执行失败");
            *out_ms = ms / reps;
        }
    }
    for (void* p : {(void*)x, (void*)f, (void*)scr, (void*)parts, (void*)cvs, (void*)dbls, (void*)ints})
        if (p) cudaFree(p);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    int* err = kc_err_ptr();
    if (err) cudaMemset(err, 0, sizeof(int));
    return rc;
}

int kc_microbench(int kind, long param, int reps, double* out_ms) {
    if (kind == 11 || kind == 12) return (out_ms && reps > 0 && param >= 0) ? kc_microbench_cv(kind, param, reps, out_ms)
                                                              : kc_set_error(KC_ERR_ARG, "microbench: 参数非法");
    if (!out_ms || reps <= 0 || param < 0) return kc_set_error(KC_ERR_ARG, "microbench: 参数非法");
    // 合成 contact 体系:A = [0, na)、B = [na, na + nb),na ≈ nb ≈ √param(近似方阵,与真实 contact CV 的两组规模相近;
    // 初版固定 na = 256,param 小时 256 个线程全打在同一个 B 原子上,测到的是 atomic 竞争,2026-11-15 改)
    long np = param > 0 ? param : 1;
    int na = (int)floor(sqrt((double)np));
    if (na < 1) na = 1;
    int nb = (int)((np + na - 1) / na);
    np = (long)na * nb;
    int n = (kind >= 2 && kind <= 5) ? na + nb : (kind == 6 || kind == 7 ? (int)param : 16);
    if (n <= 1) n = 2;
    double *x = nullptr, *v = nullptr, *f = nullptr, *im = nullptr, *vh = nullptr, *xn = nullptr;
    double *s = nullptr, *parts = nullptr, *cvs = nullptr, *dbls = nullptr;
    int *gidx = nullptr, *ints = nullptr, *err = kc_err_ptr();
    // kind 10(2026-12-16,P1.3):二面角共享模板,param = 唯一二面角数 u,每个 3 个成员(nop = 3u;PTP1B C2 是 20 / 8)
    const int nop = (kind == 8 || kind == 9) ? (int)(param > 0 ? param : 1) : (kind == 10 ? 3 * (int)(param > 0 ? param : 1) : 1);
    const int ngrp = kind == 10 ? (int)(param > 0 ? param : 1) : 0;
    const long nints = 8L * nop + (kind == 10 ? 6L * ngrp + nop : 0);
    int rc = KC_OK;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto M = [&](void** p, size_t b) { return cudaMalloc(p, b) == cudaSuccess; };
    if (!err || !M((void**)&x, 24L * n) || !M((void**)&v, 24L * n) || !M((void**)&f, 24L * n) ||
        !M((void**)&im, 8L * n) || !M((void**)&vh, 24L * n) || !M((void**)&xn, 24L * n) ||
        !M((void**)&s, 8L * np) || !M((void**)&parts, 8L * nop) || !M((void**)&cvs, 8L * nop) ||
        !M((void**)&gidx, 4L * (na + nb)) || !M((void**)&ints, 4L * nints) ||
        !M((void**)&dbls, 8L * 4 * nop)) {
        rc = kc_set_error(KC_ERR_CUDA, "microbench: 分配失败");
    } else {
        k_fill_lattice<<<kc_grid(n), KC_BLOCK>>>(x, n);
        k_iota<<<kc_grid(na + nb), KC_BLOCK>>>(gidx, na + nb);
        cudaMemset(v, 0, 24L * n);
        cudaMemset(f, 0, 24L * n);
        cudaMemset(im, 0, 8L * n);
        std::vector<int> hi(nints, 0);
        const int nd = (kind == 9 || kind == 10) ? 4 : 3;  // 每算子 double 个数(torsion 4,其余 ≤ 3)
        std::vector<double> hd(nd * nop, 0.0);
        for (int o = 0; o < nop; ++o) {
            int* I = &hi[8 * o];
            if (kind == 8) { I[0] = 0; I[1] = 1; I[2] = o; I[3] = o; }  // distance:i, j, part, cv
            else if (kind == 9 || kind == 10) { I[0] = 0; I[1] = 1; I[2] = 4; I[3] = 13; I[4] = 1; I[5] = 1; I[6] = o; I[7] = o; }  // torsion,cos
            else { I[0] = 0; I[1] = na; I[2] = na; I[3] = nb; I[4] = 6; I[5] = o; I[6] = o; I[7] = 0; }
            double* D = &hd[nd * o];
            D[0] = 0.5; D[1] = 1.0; D[2] = 2.0;
            if (nd == 4) D[3] = 1.0;
        }
        if (kind == 10) {  // 分组表 (a0, a1, a2, a3, start, count) × u + 成员序表(templates.cuh TSH_GI)
            for (int g = 0; g < ngrp; ++g) {
                int* G = &hi[8L * nop + 6L * g];
                G[0] = 0; G[1] = 1; G[2] = 4; G[3] = 13; G[4] = 3 * g; G[5] = 3;
            }
            for (int o = 0; o < nop; ++o) hi[8L * nop + 6L * ngrp + o] = o;
        }
        cudaMemcpy(ints, hi.data(), 4L * nints, cudaMemcpyHostToDevice);
        cudaMemcpy(dbls, hd.data(), 8L * nd * nop, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        const int gb = kc_grid(np);
        ElemArgs ea{v, f, im, x, vh, xn, 0.0005, 0.001};
        auto once = [&]() {
            switch (kind) {
                case 0: k_empty<<<1, 1>>>(); break;
                case 1: k_empty<<<(int)(param > 0 ? param : 1), KC_BLOCK>>>(); break;
                case 2: k_contact_s_batch<<<dim3(gb, 1), KC_BLOCK>>>(x, nullptr, n, gidx, ints, dbls, s, err); break;
                case 3: k_contact_reduce_batch<<<1, KC_BLOCK>>>(ints, dbls, s, parts, cvs); break;
                case 4: k_contact_f_batch<<<dim3(gb, 1), KC_BLOCK>>>(x, nullptr, n, gidx, ints, dbls, cvs, f); break;
                case 5: k_contact_block_batch<<<1, KC_BLOCK>>>(x, nullptr, n, gidx, ints, dbls, parts, cvs, f, err); break;
                case 6: k_chain<Kick, Drift><<<kc_grid(3L * n), KC_BLOCK>>>(ea, 3L * n); break;
                case 7: k_chain<Kick><<<kc_grid(3L * n), KC_BLOCK>>>(ea, 3L * n); break;
                case 8: k_batch<DistanceBias, DIST_NI, DIST_ND><<<dim3(1, nop), 1>>>(x, nullptr, n, ints, dbls, f, parts, cvs, err); break;
                case 9: k_batch<TorsionBias, TORS_NI, TORS_ND><<<dim3(1, nop), 1>>>(x, nullptr, n, ints, dbls, f, parts, cvs, err); break;
                case 10: k_torsion_shared<<<ngrp, 32>>>(x, nullptr, n, ints, dbls, nop, ngrp, f, parts, cvs, err); break;
            }
        };
        if (kind < 0 || kind > 10) {
            rc = kc_set_error(KC_ERR_ARG, "microbench: 未知 kind");
        } else {
            for (int w = 0; w < 3; ++w) once();  // 预热
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) once();
            cudaEventRecord(e1);
            cudaError_t ce = cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ce || cudaGetLastError()) rc = kc_set_error(KC_ERR_CUDA, "microbench: 执行失败");
            *out_ms = ms / reps;
        }
    }
    for (void* p : {(void*)x, (void*)v, (void*)f, (void*)im, (void*)vh, (void*)xn, (void*)s,
                    (void*)parts, (void*)cvs, (void*)dbls, (void*)gidx, (void*)ints})
        if (p) cudaFree(p);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (err) cudaMemset(err, 0, sizeof(int));  // 合成体系不该触发守卫;保险清零
    return rc;
}

}  // extern "C"
