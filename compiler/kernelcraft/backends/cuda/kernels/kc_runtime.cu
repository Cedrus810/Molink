// 运行时件:内存/拷贝/同步、错误通道、设备守卫标志、确定性归约。
#include <cstdio>

#include "common.cuh"

#ifndef KC_ARCH
#error "KC_ARCH 未定义(由 CMake 按 CMAKE_CUDA_ARCHITECTURES 注入)"
#endif

static char g_msg[512] = "";
// 2026-12-16(P1.1):当前发射写哪个守卫标志。按线程存:同一进程里多个 MOLINK 模块实例各有自己的标志,
// 实例在发射前用 kc_set_err_target 指过去(不同 Context 可能在不同线程里 enqueue)。没指过时按旧行为懒分配一份设备内存。
static thread_local int* g_err = nullptr;
static cudaStream_t g_stream = 0;  // V1-4:见 common.cuh

cudaStream_t kc_stream() { return g_stream; }
void kc_set_stream(cudaStream_t s) { g_stream = s; }

int kc_set_cuda_error(cudaError_t e, const char* where) {
    std::snprintf(g_msg, sizeof g_msg, "%s: %s", where, cudaGetErrorString(e));
    return KC_ERR_CUDA;
}

int kc_set_error(int code, const char* msg) {
    std::snprintf(g_msg, sizeof g_msg, "%s", msg);
    return code;
}

int* kc_err_ptr() {
    if (!g_err) {
        if (cudaMalloc(&g_err, sizeof(int)) != cudaSuccess) return nullptr;
        if (cudaMemset(g_err, 0, sizeof(int)) != cudaSuccess) return nullptr;
    }
    return g_err;
}

// 2026-12-09(MOLINK 模块用,molink_module/kc_molink_module.cu):守卫标志改放映射的 pinned 主机内存——kernel 置位时
// 直接写主机内存,host 直接读,正常路径没有拷贝(每步 D2H 拷贝在 64 原子体系上实测约多 10 µs/步)。
// 返回主机指针;必须在 kc_err_ptr() 第一次分配之前调用(已分配成设备内存时返回 nullptr)。再次调用返回同一指针。
// 2026-12-16(P1.1):给一个模块实例新配一份映射的 pinned 主机 int(清零),返回主机指针,*dev = 设备指针;失败返回 nullptr。
int* kc_err_alloc_mapped(int** dev) {
    int* p = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&p), sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) !=
        cudaSuccess)
        return nullptr;
    *p = 0;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(dev), p, 0) != cudaSuccess) {
        cudaFreeHost(p);
        return nullptr;
    }
    return p;
}

void kc_set_err_target(int* dev) { g_err = dev; }

int* kc_err_host_mapped() {
    static int* h = nullptr;
    if (h) return h;
    if (g_err) return nullptr;
    int* p = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&p), sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) !=
        cudaSuccess)
        return nullptr;
    *p = 0;
    int* d = nullptr;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), p, 0) != cudaSuccess) {
        cudaFreeHost(p);
        return nullptr;
    }
    g_err = d;
    h = p;
    return h;
}

__global__ void k_reduce_sum(const double* a, long n, double* out) {
    __shared__ double sh[KC_BLOCK];
    double v = 0.0;
    for (long i = threadIdx.x; i < n; i += blockDim.x) v += a[i];
    v = kc_block_sum(v, sh);
    if (threadIdx.x == 0) out[0] = v;
}

extern "C" {

int kc_abi_version(void) { return 16; }  // 16:cv_group 通用 CSE(2026-12-16,P2.1);15:cv_torsion_table_bias(2026-12-15);14:box 改为 double[6] 约化三斜盒(2026-12-09);13:torsion 共享模板(CSE lowering,2026-12-08); 2:exec_run;3:kinetic_energy;4:step_wall_ms;5:energy_reduce 连续块;6:V1-1 模板;7:执行器融合 op 码;8:CUDA Graph 执行器(V1-4);9:kc_mem_info(V1-5);10:contact 单 block 模板 + kernel_info + microbench(V1-6);11:kc_exec_forces 力区域计划(M-D);12:cv_torsion_bias + torsion batch 模板 + microbench 9(M-D 第二段)
int kc_compiled_arch(void) { return KC_ARCH; }

int kc_device_cc(int* major, int* minor) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e) return kc_set_cuda_error(e, "cudaGetDevice");
    cudaDeviceProp p;
    e = cudaGetDeviceProperties(&p, dev);
    if (e) return kc_set_cuda_error(e, "cudaGetDeviceProperties");
    *major = p.major;
    *minor = p.minor;
    return KC_OK;
}

const char* kc_last_error(void) { return g_msg; }

int kc_malloc(void** p, size_t bytes) {
    cudaError_t e = cudaMalloc(p, bytes);
    return e ? kc_set_cuda_error(e, "cudaMalloc") : KC_OK;
}
// 设备显存 free/total(cudaMemGetInfo;V1-5 实测分配前后差值用,粒度受驱动页大小限制)
int kc_mem_info(size_t* free_b, size_t* total_b) {
    cudaError_t e = cudaMemGetInfo(free_b, total_b);
    return e ? kc_set_cuda_error(e, "cudaMemGetInfo") : KC_OK;
}
int kc_free(void* p) {
    cudaError_t e = cudaFree(p);
    return e ? kc_set_cuda_error(e, "cudaFree") : KC_OK;
}
int kc_memset0(void* p, size_t bytes) {
    cudaError_t e = cudaMemset(p, 0, bytes);
    return e ? kc_set_cuda_error(e, "cudaMemset") : KC_OK;
}
int kc_h2d(void* dst, const void* src, size_t bytes) {
    cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    return e ? kc_set_cuda_error(e, "H2D") : KC_OK;
}
int kc_d2h(void* dst, const void* src, size_t bytes) {
    cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    return e ? kc_set_cuda_error(e, "D2H") : KC_OK;
}

// 同步边界:先查 CUDA 异步错误,再查设备守卫标志(查到即清零并返回其码)
int kc_sync(void) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e) return kc_set_cuda_error(e, "cudaDeviceSynchronize");
    int* ep = kc_err_ptr();
    if (!ep) return kc_set_error(KC_ERR_CUDA, "守卫标志分配失败");
    int h = 0;
    e = cudaMemcpy(&h, ep, sizeof(int), cudaMemcpyDeviceToHost);
    if (e) return kc_set_cuda_error(e, "读守卫标志");
    if (h) {
        cudaMemset(ep, 0, sizeof(int));
        std::snprintf(g_msg, sizeof g_msg, "设备守卫置位:code %d(%s)", h,
                      h == KC_ERR_INDEX ? "索引越界" : "其他");
        return h;
    }
    return KC_OK;
}

int kc_reduce_sum(const double* a, long n, double* out) {
    if (!a || !out || n <= 0) return kc_set_error(KC_ERR_ARG, "reduce_sum: 参数非法");
    KC_NO_ALIAS(a, sizeof(double) * n, out, sizeof(double), "reduce_sum");
    k_reduce_sum<<<1, KC_BLOCK, 0, kc_stream()>>>(a, n, out);
    return kc_launch_check("reduce_sum");
}

}  // extern "C"
