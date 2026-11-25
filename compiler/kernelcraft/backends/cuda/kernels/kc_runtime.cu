// 运行时件:内存/拷贝/同步、错误通道、设备守卫标志、确定性归约。
#include <cstdio>

#include "common.cuh"

#ifndef KC_ARCH
#error "KC_ARCH 未定义(由 CMake 按 CMAKE_CUDA_ARCHITECTURES 注入)"
#endif

static char g_msg[512] = "";
static int* g_err = nullptr;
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

__global__ void k_reduce_sum(const double* a, long n, double* out) {
    __shared__ double sh[KC_BLOCK];
    double v = 0.0;
    for (long i = threadIdx.x; i < n; i += blockDim.x) v += a[i];
    v = kc_block_sum(v, sh);
    if (threadIdx.x == 0) out[0] = v;
}

extern "C" {

int kc_abi_version(void) { return 12; }  // 2:exec_run;3:kinetic_energy;4:step_wall_ms;5:energy_reduce 连续块;6:V1-1 模板;7:执行器融合 op 码;8:CUDA Graph 执行器(V1-4);9:kc_mem_info(V1-5);10:contact 单 block 模板 + kernel_info + microbench(V1-6);11:kc_exec_forces 力区域计划(M-D);12:cv_torsion_bias + torsion batch 模板 + microbench 9(M-D 第二段)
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
