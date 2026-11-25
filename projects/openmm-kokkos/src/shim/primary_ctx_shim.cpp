/* OpenMM primary-context shim(过渡方案, LD_PRELOAD 使用)。
 *
 * 问题(results/P1-4/CONCLUSIONS.md): OpenMM CUDA 平台用 cuCtxCreate 建私有 CUcontext, 而 Kokkos
 * (以及 CUDA runtime 上的 JAX/Torch)总在设备 primary context 里; 两者每次切换 GPU 空等约 100 µs。
 *
 * 做法: libOpenMMCUDA.so 动态导入 cuCtxCreate_v2 / cuCtxDestroy_v2(nm -D 为 U)。本库经 LD_PRELOAD
 * 抢先提供这两个符号:
 *   cuCtxCreate_v2(ctx, flags, dev): 尝试把 flags 设到 primary context, retain 它并 push 为当前
 *                                     (与原函数"新建 context 即为当前"的语义一致);
 *   cuCtxDestroy_v2(ctx):            若 ctx 是本库发出的 primary context: 若在栈顶则 pop, 再 release;
 *                                     否则转给真正的 cuCtxDestroy_v2。
 * 真实 driver 函数一律经 dlopen("libcuda.so.1") + dlsym 取得, 不在链接期依赖 libcuda。
 *
 * 用法: LD_PRELOAD=<build>/libprimary_ctx_shim.so <程序>
 *       OPENMM_PRIMARY_CTX_SHIM_VERBOSE=1 打印每次接管与 SetFlags 结果到 stderr。
 * 限制: 只对设置了 LD_PRELOAD 的进程生效。
 * 2026-11-25: 加 cuCtxCreate_v4。OpenMM 8.6.1(CUDA 13 构建)的 libOpenMMCUDA.so 导入的是 cuCtxCreate_v4 而不是 _v2
 *   (nm -D;销毁仍是 cuCtxDestroy_v2),只拦 _v2 时 shim 在 8.6 下不生效(experiments/2026-11-25_jaxmlp_base/RESULTS.md §7)。
 *   _v4 多一个 CUctxCreateParams*:为空、或里面两项(执行亲和性、CIG)都为空时与 _v2 同样接管;否则交给真正的 cuCtxCreate_v4
 *   (这些特殊 context 不能用 primary context 代替)。
 */

#include <cuda.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {

void* driver() {
    static void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    return handle;
}

template <class F>
F real(const char* name) {
    void* h = driver();
    return h ? reinterpret_cast<F>(dlsym(h, name)) : nullptr;
}

bool verbose() {
    static bool v = std::getenv("OPENMM_PRIMARY_CTX_SHIM_VERBOSE") != nullptr;
    return v;
}

struct Issued {
    CUcontext ctx;
    CUdevice dev;
};
std::mutex issuedMutex;
std::vector<Issued> issued;  // 每次 cuCtxCreate 发出一条(同一 primary 可多条, 各对应一次 retain)

} // namespace

namespace {

// _v2 / _v4 共用的接管:把 flags 设到 primary context, retain 并 push 为当前。
CUresult takeOver(CUcontext* pctx, unsigned int flags, CUdevice dev, const char* which) {
    using SetFlagsF = CUresult (*)(CUdevice, unsigned int);
    using RetainF = CUresult (*)(CUcontext*, CUdevice);
    using PushF = CUresult (*)(CUcontext);
    auto setFlags = real<SetFlagsF>("cuDevicePrimaryCtxSetFlags_v2");
    auto retain = real<RetainF>("cuDevicePrimaryCtxRetain");
    auto push = real<PushF>("cuCtxPushCurrent_v2");
    if (!retain || !push)
        return CUDA_ERROR_NOT_INITIALIZED;
    // OpenMM 传 SCHED_* | MAP_HOST; primary context 的 SetFlags 拒收 MAP_HOST(2026-10-28 kasuga01 实测
    // flags=0x9 返回 CUDA_ERROR_INVALID_VALUE), 统一寻址下映射 host 内存本就默认可用, 故去掉后重试。
    // 结果只记录, 不影响接管。
    CUresult flagResult = setFlags ? setFlags(dev, flags) : CUDA_ERROR_NOT_FOUND;
    if (flagResult == CUDA_ERROR_INVALID_VALUE && (flags & CU_CTX_MAP_HOST))
        flagResult = setFlags(dev, flags & ~CU_CTX_MAP_HOST);
    CUcontext ctx = nullptr;
    CUresult r = retain(&ctx, dev);
    if (r != CUDA_SUCCESS)
        return r;
    r = push(ctx);
    if (r != CUDA_SUCCESS)
        return r;
    {
        std::lock_guard<std::mutex> lock(issuedMutex);
        issued.push_back({ctx, dev});
    }
    if (verbose()) {
        using GetStateF = CUresult (*)(CUdevice, unsigned int*, int*);
        unsigned int effective = 0;
        int active = 0;
        if (auto getState = real<GetStateF>("cuDevicePrimaryCtxGetState"))
            getState(dev, &effective, &active);
        std::fprintf(stderr, "[primary_ctx_shim] %s(flags=0x%x, dev=%d) -> primary %p; SetFlags result %d; "
                     "effective flags 0x%x\n", which, flags, (int) dev, (void*) ctx, (int) flagResult, effective);
    }
    *pctx = ctx;
    return CUDA_SUCCESS;
}

} // namespace

extern "C" CUresult CUDAAPI cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    return takeOver(pctx, flags, dev, "cuCtxCreate_v2");
}

extern "C" CUresult CUDAAPI cuCtxCreate_v4(CUcontext* pctx, CUctxCreateParams* params, unsigned int flags, CUdevice dev) {
    if (params != nullptr && (params->execAffinityParams != nullptr || params->cigParams != nullptr)) {
        using CreateF = CUresult (*)(CUcontext*, CUctxCreateParams*, unsigned int, CUdevice);
        auto create = real<CreateF>("cuCtxCreate_v4");
        if (verbose())
            std::fprintf(stderr, "[primary_ctx_shim] cuCtxCreate_v4 with exec-affinity / CIG params: not taken over\n");
        return create ? create(pctx, params, flags, dev) : CUDA_ERROR_NOT_FOUND;
    }
    return takeOver(pctx, flags, dev, "cuCtxCreate_v4");
}

extern "C" CUresult CUDAAPI cuCtxDestroy_v2(CUcontext ctx) {
    using ReleaseF = CUresult (*)(CUdevice);
    using GetCurrentF = CUresult (*)(CUcontext*);
    using PopF = CUresult (*)(CUcontext*);
    using DestroyF = CUresult (*)(CUcontext);
    CUdevice dev = 0;
    bool ours = false;
    {
        std::lock_guard<std::mutex> lock(issuedMutex);
        for (auto it = issued.begin(); it != issued.end(); ++it)
            if (it->ctx == ctx) {
                dev = it->dev;
                issued.erase(it);
                ours = true;
                break;
            }
    }
    if (!ours) {
        auto destroy = real<DestroyF>("cuCtxDestroy_v2");
        return destroy ? destroy(ctx) : CUDA_ERROR_NOT_INITIALIZED;
    }
    // cuCtxDestroy 的语义: 若该 context 在当前线程栈顶, 一并 pop。
    CUcontext current = nullptr;
    if (auto getCurrent = real<GetCurrentF>("cuCtxGetCurrent"))
        getCurrent(&current);
    if (current == ctx)
        if (auto pop = real<PopF>("cuCtxPopCurrent_v2")) {
            CUcontext popped = nullptr;
            pop(&popped);
        }
    auto release = real<ReleaseF>("cuDevicePrimaryCtxRelease_v2");
    CUresult r = release ? release(dev) : CUDA_ERROR_NOT_INITIALIZED;
    if (verbose())
        std::fprintf(stderr, "[primary_ctx_shim] cuCtxDestroy_v2(%p) -> primary release dev=%d result %d\n",
                     (void*) ctx, (int) dev, (int) r);
    return r;
}
