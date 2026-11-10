#ifndef OPENMM_KOKKOS_KOKKOSLIFETIME_H_
#define OPENMM_KOKKOS_KOKKOSLIFETIME_H_

/* Kokkos 运行时生命周期管理(插件语义)。
 *
 * Kokkos 5.x 禁止 finalize 后再次 initialize(实测: 第二个 Context 创建即抛
 * "Creating a ScopeGuard after Kokkos was finalized is illegal")。
 * 而插件库无法知道宿主进程何时真正用完 Kokkos, 因此采取进程级策略:
 *   - 首个使用者触发一次初始化;
 *   - 插件生命期内不 finalize, 只在进程退出时(atexit)finalize;
 *   - 计数仅作观测, 不驱动 finalize。
 *
 * 退出时 finalize 的原因: 2026-10-28 kasuga01 上 CUDA 插件进程退出时, Kokkos 的
 * cudaStreamSynchronize 报 cudaErrorCudartUnloading 并 abort。推断(未坐实)是未 finalize 的
 * Kokkos 在 CUDA runtime 卸载后才清理。atexit 后进先出, 在 Kokkos 初始化(连带 CUDA runtime
 * 初始化)之后登记, 即先于其执行。
 *
 * CUDA 后端: Kokkos 初始化与每次调用都 cudaSetDevice, 运行时总在设备 primary context 里
 * (P0-3 B0/B3 实测); 调用方负责前后保存/还原线程当前 context(见 CudaCalcMOLINKForceKernel)。
 */

#include <Kokkos_Core.hpp>
#include <cstdlib>
#include <mutex>

namespace OpenMMKokkos {

class KokkosLifetime {
public:
    static void acquire(const Kokkos::InitializationSettings& settings = Kokkos::InitializationSettings()) {
        std::lock_guard<std::mutex> lock(m());
        if (count()++ == 0 && !Kokkos::is_initialized() && !Kokkos::is_finalized()) {
            guard() = new Kokkos::ScopeGuard(settings);
            std::atexit(finalizeAtExit);
        }
    }
    static void release() {
        std::lock_guard<std::mutex> lock(m());
        --count();
        // 故意不 finalize(见文件头): 插件进程级存活。
    }
    static bool isAlive() {
        std::lock_guard<std::mutex> lock(m());
        return guard() != nullptr;
    }

private:
    static void finalizeAtExit() {
        std::lock_guard<std::mutex> lock(m());
        delete guard();
        guard() = nullptr;
    }
    static std::mutex& m() {
        static std::mutex mutex;
        return mutex;
    }
    static int& count() {
        static int c = 0;
        return c;
    }
    static Kokkos::ScopeGuard*& guard() {
        static Kokkos::ScopeGuard* g = nullptr;
        return g;
    }
};

} // namespace OpenMMKokkos

#endif /*OPENMM_KOKKOS_KOKKOSLIFETIME_H_*/
