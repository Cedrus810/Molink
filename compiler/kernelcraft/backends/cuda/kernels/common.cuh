// KERNELCRAFT V0 CUDA 公共件:错误通道、守卫、最小镜像、确定性 block 归约。
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "../kc_api.h"

constexpr int KC_BLOCK = 256;  // 2 的幂(block_sum 树形归约要求)

// ---- 宿主侧(定义在 kc_runtime.cu)
int kc_set_cuda_error(cudaError_t e, const char* where);
int kc_set_error(int code, const char* msg);
int* kc_err_ptr();  // 设备侧守卫标志(int[1]),懒分配
int* kc_err_host_mapped();  // 同一标志放映射的 pinned 主机内存(MOLINK 模块用;见 kc_runtime.cu)
int* kc_err_alloc_mapped(int** dev);  // 2026-12-16:每个模块实例一份映射标志(见 kc_runtime.cu)
void kc_set_err_target(int* dev);    // 2026-12-16:本线程之后的发射写这个标志
// 发射用的 stream(V1-4,ABI 8):缺省 0 = 旧默认流,与 B1 行为相同;执行器在 CUDA Graph
// 捕获期间把它换成专用捕获 stream(默认流不能被 stream capture 捕获),捕获完换回 0。
cudaStream_t kc_stream();
void kc_set_stream(cudaStream_t s);

static inline int kc_launch_check(const char* where) {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? KC_OK : kc_set_cuda_error(e, where);
}

static inline int kc_grid(long n) { return (int)((n + KC_BLOCK - 1) / KC_BLOCK); }

// 地址区间 [a, a+na) 与 [b, b+nb) 是否重叠(R-05 运行时对应物)
static inline bool kc_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (!a || !b || na == 0 || nb == 0) return false;
    auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa < pb + nb && pb < pa + na;
}

#define KC_NO_ALIAS(a, na, b, nb, where)                                        \
    do {                                                                        \
        if (kc_overlap((a), (na), (b), (nb)))                                   \
            return kc_set_error(KC_ERR_ALIAS, where ": 输入/输出地址区间重叠"); \
    } while (0)

// ---- 设备侧
__device__ inline void kc_flag(int* err, int code) { atomicCAS(err, 0, code); }

// 最小镜像(round-half-even,与 numpy.round 一致)。
// ABI 14 起 box = double[6] = {ax, by, cz, bx, cx, cy}:OpenMM 约化形式的三斜盒 a=(ax,0,0)、b=(bx,by,0)、c=(cx,cy,cz)
// (见 binding_table.pack_box)。按 OpenMM 的次序先减 c、再减 b、最后减 a(同 OpenMM APPLY_PERIODIC_TO_DELTA,
// 那里取整用 floor(x+0.5),只在恰好半格处不同)。正交盒(bx=cx=cy=0)时每个分量只减自己那一项,与 ABI 13 及以前逐位相同。
__device__ inline void kc_min_image(double& dx, double& dy, double& dz, const double* box) {
    if (box) {
        const double sz = rint(dz / box[2]);
        dx -= sz * box[4];
        dy -= sz * box[5];
        dz -= box[2] * sz;
        const double sy = rint(dy / box[1]);
        dx -= sy * box[3];
        dy -= box[1] * sy;
        dx -= box[0] * rint(dx / box[0]);
    }
}

// 固定树形 block 归约(blockDim.x = KC_BLOCK);顺序固定 → run_to_run 确定
__device__ inline double kc_block_sum(double v, double* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    double r = sh[0];
    __syncthreads();
    return r;
}
