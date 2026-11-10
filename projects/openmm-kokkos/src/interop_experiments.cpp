// P0-3 Kokkos <-> OpenMM CUDA 互操作实验(Go/No-Go 证据采集程序)。
//
// 用法(GPU 节点; 每个实验单独一个进程, 一个实验的 CUDA 错误不污染其余):
//   source env.sh && ./build-k01/cuda-plugin/interop_experiments <order> <exp>
//     order: openmm-first | kokkos-first   (Kokkos 5.x 禁止 finalize 后再 initialize, 顺序只能分进程)
//     exp:   B | A | C1 | C2 | X | D
// 批量: tests/run_p0_3.sh
//
// 实验对应 CONSTRUCTION_PLAN.md §2 P0-3:
//   B  context 归属: 初始化前后与 Kokkos launch 前后的当前 CUcontext(OpenMM / primary / 其他);
//      OpenMM 在 Kokkos 存活时照常计算; OpenMM Context 反复创建销毁后 Kokkos 照常工作。
//   A  数组借用: Kokkos(实际运行于 primary context)读写 OpenMM context 分配的设备内存:
//      A1 cuMemAlloc 缓冲写; A2 真实 posq 只读归约; A3 OpenMM CudaArray<long long> 原子加(力缓冲同款)。
//   C  stream: C1 Kokkos 实例包 OpenMM 当前 stream, 测是否真与 OpenMM 同流有序;
//      C2 Kokkos 实例包自建 stream。
//   X  跨 context 顺序: event 桥接 OpenMM stream <-> Kokkos stream, 两个方向, 各带不等 event 的对照组。
//   D  成本: launch+fence、仅入队、event、1MB 拷贝、context push/pop、event 桥接往返、host 同步方案。
//
// 输出为可 grep 的 "EXP ..." 行; 失败计数在末行。

#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/Force.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/Platform.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/cuda/CudaArray.h"
#include <Kokkos_Core.hpp>
#include <cuda.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace OpenMM;

namespace {

int failures = 0;

void report(bool ok, const std::string& what) {
    std::printf("EXP   [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

void info(const std::string& what) {
    std::printf("EXP   [INFO] %s\n", what.c_str());
    std::fflush(stdout);
}

bool cuOk(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS)
        return true;
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    std::printf("EXP   [FAIL] %s -> %s\n", what, s ? s : "unknown");
    std::fflush(stdout);
    ++failures;
    return false;
}

bool rtOk(cudaError_t e, const char* what) {
    if (e == cudaSuccess)
        return true;
    std::printf("EXP   [FAIL] %s -> %s\n", what, cudaGetErrorName(e));
    std::fflush(stdout);
    ++failures;
    return false;
}

#define CU(call) cuOk((call), #call)
#define RT(call) rtOk((call), #call)

using UM = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
template <class T>
using DevView = Kokkos::View<T*, Kokkos::CudaSpace, UM>;

struct alignas(16) Float4 { float x, y, z, w; };

// ---- 拿 CudaContext 的插件正道 ----
// Context::getImpl() 是私有的。放一个零贡献 ProbeForce: 其 ForceImpl::initialize(ContextImpl&)
// 在 Context 构造时被调用, 抓住 ContextImpl 指针 —— 与真实插件拿到 context 的通道一致。
// getKernelNames() 必须为空: ContextImpl 会检查平台支持力声明的全部 kernel 名。
ContextImpl* g_probeContext = nullptr;

class ProbeForce : public Force {
public:
    bool usesPeriodicBoundaryConditions() const override {
        return false;
    }
protected:
    ForceImpl* createImpl() const override;
};

class ProbeForceImpl : public ForceImpl {
public:
    explicit ProbeForceImpl(const ProbeForce& ownerReference) : owner(ownerReference) {
    }
    void initialize(ContextImpl& context) override {
        g_probeContext = &context;
    }
    const Force& getOwner() const override {
        return owner;
    }
    void updateContextState(ContextImpl&, bool&) override {
    }
    double calcForcesAndEnergy(ContextImpl&, bool, bool, int) override {
        return 0.0;
    }
    std::map<std::string, double> getDefaultParameters() override {
        return std::map<std::string, double>();
    }
    std::vector<std::string> getKernelNames() override {
        return {};
    }
private:
    const ProbeForce& owner;
};

ForceImpl* ProbeForce::createImpl() const {
    return new ProbeForceImpl(*this);
}

CudaContext& probedCudaContext() {
    return *static_cast<CudaPlatform::PlatformData*>(g_probeContext->getPlatformData())->contexts[0];
}

// 最小体系: N 粒子 + NoCutoff 静电(LJ 关掉, 免随机坐标近距离重叠的巨大能量)。
System* makeMiniSystem(int n, bool withProbe) {
    System* sys = new System();
    for (int i = 0; i < n; ++i)
        sys->addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < n; ++i)
        nb->addParticle(0.2 * ((i % 2) ? 1 : -1), 0.1, 0.0);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys->addForce(nb);
    if (withProbe)
        sys->addForce(new ProbeForce());
    return sys;
}

std::vector<Vec3> makePositions(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    std::vector<Vec3> p;
    for (int i = 0; i < n; ++i)
        p.push_back(Vec3(d(gen), d(gen), d(gen)));
    return p;
}

void loadOpenmmPlatforms() {
    std::vector<std::string> dirs;
    if (const char* odir = std::getenv("OPENMM_DIR"))
        dirs.push_back(std::string(odir) + "/lib/plugins");
    dirs.push_back(Platform::getDefaultPluginsDirectory());
    for (const auto& dir : dirs)
        Platform::loadPluginsFromDirectory(dir);
}

// ---- context 辨识 ----
CUcontext g_primary = nullptr;  // 设备 primary context(retain 一次, 进程内不 release)

CUcontext currentContext() {
    CUcontext c = nullptr;
    CU(cuCtxGetCurrent(&c));
    return c;
}

std::string contextName(CUcontext c, CudaContext& cu) {
    if (c == nullptr)
        return "none";
    if (c == cu.getContext())
        return "OpenMM";
    if (c == g_primary)
        return "primary";
    return "other";
}

void showCurrent(const std::string& tag, CudaContext& cu) {
    info(tag + ": current context = " + contextName(currentContext(), cu));
}

// OpenMM context 推为当前的作用域(只用 driver API, 不经 OpenMM 的 ContextSelector,
// 因为 Kokkos 调用会把栈顶换掉, ContextSelector 析构时的一致性检查会抛异常)。
struct PushOpenMM {
    explicit PushOpenMM(CudaContext& cu) {
        CU(cuCtxPushCurrent(cu.getContext()));
    }
    ~PushOpenMM() {
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
    }
};

void CUDA_CB sleepHostFn(void* ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(*static_cast<int*>(ms)));
}
int g_sleepMs = 300;

int countEqual(DevView<int> v, int value) {
    int count = 0;
    Kokkos::parallel_reduce(
        "countEqual", Kokkos::RangePolicy<Kokkos::Cuda>(0, v.extent(0)),
        KOKKOS_LAMBDA(const int i, int& c) { c += (v(i) == value) ? 1 : 0; }, count);
    return count;
}

int countEqualOn(const Kokkos::Cuda& exec, DevView<int> v, int value) {
    int count = 0;
    Kokkos::parallel_reduce(
        "countEqualOn", Kokkos::RangePolicy<Kokkos::Cuda>(exec, 0, v.extent(0)),
        KOKKOS_LAMBDA(const int i, int& c) { c += (v(i) == value) ? 1 : 0; }, count);
    exec.fence("countEqualOn");
    return count;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double p90(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[(size_t) (v.size() * 0.9)];
}

// 计时: WARM 次热身不计, 再计 REPS 次, 返回每次 µs。
std::vector<double> timeIt(int warm, int reps, const std::function<void()>& body) {
    for (int r = 0; r < warm; ++r)
        body();
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        body();
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return t;
}

// ---------- 实验 B: context 归属 ----------
void experimentB(CudaContext& cu, Context& context, System& system) {
    std::printf("== EXP-B context ownership\n");
    // B1: Kokkos 存活时 OpenMM CUDA 计算照常, 与 Reference 同体系同坐标对拍。
    {
        std::unique_ptr<System> refSys(makeMiniSystem(system.getNumParticles(), false));
        VerletIntegrator integ(0.001);
        Context refCtx(*refSys, integ, Platform::getPlatformByName("Reference"));
        std::vector<Vec3> pos = context.getState(State::Positions).getPositions();
        refCtx.setPositions(pos);
        double eCuda = context.getState(State::Energy).getPotentialEnergy();
        double eRef = refCtx.getState(State::Energy).getPotentialEnergy();
        double rel = std::fabs(eCuda - eRef) / std::max(1.0, std::fabs(eRef));
        // 单精度 ~6e-8 相对误差, 64 粒子两两求和的累积远小于 1e-4; 这只是"OpenMM 没被弄坏"的健全性检查。
        report(rel < 1e-4, "B1 OpenMM CUDA energy with Kokkos alive vs Reference (rel " + std::to_string(rel) + ")");
    }
    // B3: OpenMM context 为当前时做一次 Kokkos launch, 看当前 context 是否被换成 primary。
    {
        Kokkos::View<float*, Kokkos::CudaSpace> a("b3", 1024);
        CU(cuCtxPushCurrent(cu.getContext()));
        showCurrent("B3 before Kokkos launch (OpenMM pushed)", cu);
        Kokkos::parallel_for("b3", Kokkos::RangePolicy<Kokkos::Cuda>(0, 1024), KOKKOS_LAMBDA(const int i) { a(i) = i; });
        Kokkos::fence();
        CUcontext after = currentContext();
        info("B3 after Kokkos launch: current context = " + contextName(after, cu));
        report(after == cu.getContext(), "B3 OpenMM context still current after a Kokkos launch");
        CUcontext popped = nullptr;
        CU(cuCtxPopCurrent(&popped));
    }
    // B2: Kokkos 存活期间 OpenMM Context 反复创建销毁; 每轮销毁后 Kokkos 仍能计算。
    bool allOk = true;
    for (int round = 0; round < 3; ++round) {
        std::unique_ptr<System> sysR(makeMiniSystem(32, true));
        {
            VerletIntegrator integR(0.001);
            Context ctxR(*sysR, integR, Platform::getPlatformByName("CUDA"));
            ctxR.setPositions(makePositions(32, 100 + round));
            double e = ctxR.getState(State::Forces | State::Energy).getPotentialEnergy();
            allOk = allOk && std::isfinite(e);
        }
        Kokkos::View<int*, Kokkos::CudaSpace> v("b2", 4096);
        Kokkos::parallel_for("b2", Kokkos::RangePolicy<Kokkos::Cuda>(0, 4096), KOKKOS_LAMBDA(const int i) { v(i) = 3; });
        Kokkos::fence();
        allOk = allOk && countEqual(DevView<int>(v.data(), 4096), 3) == 4096;
    }
    report(allOk, "B2 OpenMM Context create/destroy x3 with Kokkos alive; Kokkos works after each destroy");
}

// ---------- 实验 A: 数组借用(OpenMM context 的内存, Kokkos 在 primary context 里访问) ----------
void experimentA(CudaContext& cu, Context& context) {
    std::printf("== EXP-A array borrowing across contexts\n");
    const int N = 1 << 16;

    // A1: OpenMM context 里 cuMemAlloc, Kokkos 写, OpenMM context 里读回。
    {
        CUdeviceptr buf = 0;
        {
            PushOpenMM push(cu);
            CU(cuMemAlloc(&buf, sizeof(int) * N));
            CU(cuMemsetD32(buf, 0, N));
        }
        DevView<int> v((int*) (std::size_t) buf, N);
        Kokkos::parallel_for("a1", Kokkos::RangePolicy<Kokkos::Cuda>(0, N), KOKKOS_LAMBDA(const int i) { v(i) = i + 1; });
        Kokkos::fence();
        showCurrent("A1 during Kokkos access", cu);
        std::vector<int> host(N, 0);
        {
            PushOpenMM push(cu);
            CU(cuMemcpyDtoH(host.data(), buf, sizeof(int) * N));
            CU(cuMemFree(buf));
        }
        bool ok = true;
        for (int i = 0; i < N; ++i)
            ok = ok && host[i] == i + 1;
        report(ok, "A1 Kokkos writes OpenMM-context cuMemAlloc buffer, read back in OpenMM context");
    }

    // A2: 只读借用 OpenMM 真实 posq(float4), 与宿主侧坐标和对拍。
    {
        CudaArray& posq = cu.getPosq();
        const int n = cu.getNumAtoms();
        Kokkos::View<const Float4*, Kokkos::CudaSpace, UM> v((const Float4*) (std::size_t) posq.getDevicePointer(), cu.getPaddedNumAtoms());
        double sum = 0.0;
        Kokkos::parallel_reduce(
            "a2", Kokkos::RangePolicy<Kokkos::Cuda>(0, n),
            KOKKOS_LAMBDA(const int i, double& s) { s += (double) v(i).x + v(i).y + v(i).z; }, sum);
        double hostSum = 0.0, maxAbs = 0.0;
        for (const Vec3& p : context.getState(State::Positions).getPositions())
            for (int d = 0; d < 3; ++d) {
                hostSum += p[d];
                maxAbs = std::max(maxAbs, std::fabs(p[d]));
            }
        // 每个坐标 float 舍入 <= 2^-24 |x|, 3n 个相加; 取 2 倍余量。
        double tol = 2.0 * 3 * n * std::ldexp(1.0, -24) * std::max(1.0, maxAbs);
        report(std::fabs(sum - hostSum) <= tol, "A2 Kokkos read-only reduce over OpenMM posq (dev=" + std::to_string(sum) +
               " host=" + std::to_string(hostSum) + " tol=" + std::to_string(tol) + ")");
    }

    // A3: OpenMM CudaArray<long long>(力缓冲同款类型与所有者), Kokkos 原子加, OpenMM download 校验。
    {
        const int n = 4096, M = 1 << 20;
        std::unique_ptr<CudaArray> arr;
        {
            PushOpenMM push(cu);
            arr.reset(new CudaArray(cu, n, sizeof(long long), "a3"));
            arr->upload(std::vector<long long>(n, 0));
        }
        DevView<long long> v((long long*) (std::size_t) arr->getDevicePointer(), n);
        Kokkos::parallel_for("a3", Kokkos::RangePolicy<Kokkos::Cuda>(0, M),
                             KOKKOS_LAMBDA(const int i) { Kokkos::atomic_add(&v(i % n), (long long) (i + 1)); });
        Kokkos::fence();
        std::vector<long long> host;
        {
            PushOpenMM push(cu);
            arr->download(host);
        }
        bool ok = true;
        for (int j = 0; j < n; ++j) {
            long long expect = 0;
            for (long long i = j; i < M; i += n)
                expect += i + 1;
            ok = ok && host[j] == expect;
        }
        report(ok, "A3 Kokkos atomic_add<long long> into OpenMM CudaArray, OpenMM download matches");
        PushOpenMM push(cu);
        arr.reset();
    }
}

// ---------- 实验 C: stream ----------
// C1: Kokkos 实例包 OpenMM 当前 stream。判别式: OpenMM stream 上先睡 g_sleepMs 再写 7,
// 若 Kokkos 真与之同流有序, 读到全 7; 否则读到 0(或报错)。
void experimentC1(CudaContext& cu) {
    std::printf("== EXP-C1 Kokkos instance on OpenMM's current stream\n");
    const int N = 1 << 16;
    CUstream stream = cu.getCurrentStream();
    info("C1 OpenMM current stream = " + std::to_string((std::size_t) stream) +
         (stream == nullptr ? " (legacy NULL stream of the OpenMM context)" : ""));
    CUdeviceptr buf = 0;
    {
        PushOpenMM push(cu);
        CU(cuMemAlloc(&buf, sizeof(int) * N));
        CU(cuMemsetD32(buf, 0, N));
        CU(cuLaunchHostFunc(stream, sleepHostFn, &g_sleepMs));
        CU(cuMemsetD32Async(buf, 7, N, stream));
    }
    try {
        Kokkos::Cuda onOpenMM((cudaStream_t) stream);
        int count = countEqualOn(onOpenMM, DevView<int>((int*) (std::size_t) buf, N), 7);
        report(count == N, "C1 Kokkos on OpenMM stream is ordered after OpenMM work (saw " +
               std::to_string(count) + "/" + std::to_string(N) + ")");
    }
    catch (const std::exception& e) {
        report(false, std::string("C1 Kokkos on OpenMM stream threw: ") + e.what());
    }
    PushOpenMM push(cu);
    CU(cuStreamSynchronize(stream));
    CU(cuMemFree(buf));
}

// C2: Kokkos 实例包自建 stream(primary context 里建), 驱动 API 同步。
void experimentC2(CudaContext& cu) {
    std::printf("== EXP-C2 Kokkos instance on its own stream\n");
    const int N = 1024;
    RT(cudaSetDevice(cu.getDeviceIndex()));
    cudaStream_t own = nullptr;
    RT(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
    Kokkos::View<float*, Kokkos::CudaSpace> b("c2", N);
    {
        Kokkos::Cuda onOwn(own);
        Kokkos::parallel_for("c2", Kokkos::RangePolicy<Kokkos::Cuda>(onOwn, 0, N), KOKKOS_LAMBDA(const int i) { b(i) = 1.5f; });
        RT(cudaStreamSynchronize(own));
    }
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
    bool ok = true;
    for (int i = 0; i < N; ++i)
        ok = ok && hb(i) == 1.5f;
    report(ok, "C2 Kokkos launch on own stream + cudaStreamSynchronize");
    RT(cudaStreamDestroy(own));
}

// ---------- 实验 X: 跨 context 顺序(event 桥接) ----------
void experimentX(CudaContext& cu) {
    std::printf("== EXP-X cross-context ordering via events\n");
    const int N = 1 << 16;
    CUstream ommStream = cu.getCurrentStream();
    cudaStream_t kStream = Kokkos::DefaultExecutionSpace().cuda_stream();
    CUdeviceptr buf = 0;
    CUevent evO = nullptr;
    {
        PushOpenMM push(cu);
        CU(cuMemAlloc(&buf, sizeof(int) * N));
        CU(cuEventCreate(&evO, CU_EVENT_DISABLE_TIMING));
    }
    RT(cudaSetDevice(cu.getDeviceIndex()));
    cudaEvent_t evK = nullptr;
    RT(cudaEventCreateWithFlags(&evK, cudaEventDisableTiming));
    DevView<int> v((int*) (std::size_t) buf, N);

    // X1: OpenMM(写, 先睡) -> Kokkos(读)。Kokkos stream 等 OpenMM context 的 event。
    for (bool wait : {false, true}) {
        {
            PushOpenMM push(cu);
            CU(cuMemsetD32(buf, 0, N));
            CU(cuLaunchHostFunc(ommStream, sleepHostFn, &g_sleepMs));
            CU(cuMemsetD32Async(buf, 7, N, ommStream));
            CU(cuEventRecord(evO, ommStream));
        }
        RT(cudaSetDevice(cu.getDeviceIndex()));
        if (wait)
            RT(cudaStreamWaitEvent(kStream, (cudaEvent_t) evO, 0));
        int count = countEqual(v, 7);
        {
            PushOpenMM push(cu);
            CU(cuStreamSynchronize(ommStream));
        }
        std::string msg = "X1 OpenMM->Kokkos " + std::string(wait ? "with" : "WITHOUT") + " event wait: Kokkos saw " +
                          std::to_string(count) + "/" + std::to_string(N);
        if (wait)
            report(count == N, msg);
        else
            info(msg + (count < N ? "  (control: race visible -> test discriminates)" : "  (control NOT discriminating)"));
    }

    // X2: Kokkos(写, 先睡) -> OpenMM(读)。OpenMM stream 等 primary context 的 event。
    for (bool wait : {false, true}) {
        {
            PushOpenMM push(cu);
            CU(cuMemsetD32(buf, 0, N));
        }
        RT(cudaSetDevice(cu.getDeviceIndex()));
        RT(cudaLaunchHostFunc(kStream, sleepHostFn, &g_sleepMs));
        Kokkos::parallel_for("x2", Kokkos::RangePolicy<Kokkos::Cuda>(0, N), KOKKOS_LAMBDA(const int i) { v(i) = 9; });
        RT(cudaEventRecord(evK, kStream));
        std::vector<int> host(N, -1);
        {
            PushOpenMM push(cu);
            if (wait)
                CU(cuStreamWaitEvent(ommStream, (CUevent) evK, 0));
            CU(cuMemcpyDtoHAsync(host.data(), buf, sizeof(int) * N, ommStream));
            CU(cuStreamSynchronize(ommStream));
        }
        Kokkos::fence();
        int count = (int) std::count(host.begin(), host.end(), 9);
        std::string msg = "X2 Kokkos->OpenMM " + std::string(wait ? "with" : "WITHOUT") + " event wait: OpenMM saw " +
                          std::to_string(count) + "/" + std::to_string(N);
        if (wait)
            report(count == N, msg);
        else
            info(msg + (count < N ? "  (control: race visible -> test discriminates)" : "  (control NOT discriminating)"));
    }

    RT(cudaEventDestroy(evK));
    PushOpenMM push(cu);
    CU(cuEventDestroy(evO));
    CU(cuMemFree(buf));
}

// ---------- 实验 D: 成本量化 ----------
void experimentD(CudaContext& cu) {
    std::printf("== EXP-D cost measurement (us; median / p90)\n");
    const int N = 1024, REPS = 2001, WARM = 200;
    Kokkos::View<float*, Kokkos::CudaSpace> a("a", N), b("b", N);
    Kokkos::deep_copy(a, 1.0f);
    auto oneLaunch = [&]() {
        Kokkos::parallel_for("d", Kokkos::RangePolicy<Kokkos::Cuda>(0, N), KOKKOS_LAMBDA(const int i) { b(i) = a(i); });
    };
    auto line = [](const char* name, const std::vector<double>& t) {
        std::printf("EXP-D %-44s median=%8.2f  p90=%8.2f\n", name, median(t), p90(t));
        std::fflush(stdout);
    };

    line("D1 Kokkos launch + fence", timeIt(WARM, REPS, [&]() { oneLaunch(); Kokkos::fence(); }));
    {
        for (int r = 0; r < WARM; ++r)
            oneLaunch();
        Kokkos::fence();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < REPS; ++r)
            oneLaunch();
        Kokkos::fence();
        double per = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / REPS;
        std::printf("EXP-D %-44s amortized=%8.2f\n", "D2 Kokkos launch enqueue-only", per);
    }
    cudaStream_t kStream = Kokkos::DefaultExecutionSpace().cuda_stream();
    cudaEvent_t evK = nullptr;
    RT(cudaSetDevice(cu.getDeviceIndex()));
    RT(cudaEventCreateWithFlags(&evK, cudaEventDisableTiming));
    line("D3 event record + sync (Kokkos stream)", timeIt(WARM, REPS, [&]() {
        cudaEventRecord(evK, kStream);
        cudaEventSynchronize(evK);
    }));
    {
        const int M = 1 << 20;
        Kokkos::View<char*, Kokkos::CudaSpace> dev("dev", M);
        Kokkos::View<char*, Kokkos::HostSpace> host("host", M);
        line("D4a 1MB deep_copy H2D (pageable)", timeIt(5, 51, [&]() { Kokkos::deep_copy(dev, host); }));
        line("D4b 1MB deep_copy D2H (pageable)", timeIt(5, 51, [&]() { Kokkos::deep_copy(host, dev); }));
    }
    line("D5 cuCtxPushCurrent+PopCurrent (OpenMM ctx)", timeIt(WARM, REPS, [&]() {
        CUcontext p = nullptr;
        cuCtxPushCurrent(cu.getContext());
        cuCtxPopCurrent(&p);
    }));
    CUstream ommStream = cu.getCurrentStream();
    CUevent evO = nullptr;
    {
        PushOpenMM push(cu);
        CU(cuEventCreate(&evO, CU_EVENT_DISABLE_TIMING));
    }
    // 方案 1(event 桥接, 无 host 阻塞): OpenMM 记 event -> Kokkos 流等 -> launch -> Kokkos 记 event -> OpenMM 流等。
    auto bridge = [&]() {
        {
            PushOpenMM push(cu);
            cuEventRecord(evO, ommStream);
        }
        cudaSetDevice(cu.getDeviceIndex());
        cudaStreamWaitEvent(kStream, (cudaEvent_t) evO, 0);
        oneLaunch();
        cudaEventRecord(evK, kStream);
        PushOpenMM push(cu);
        cuStreamWaitEvent(ommStream, (CUevent) evK, 0);
    };
    line("D6a bridge round trip, host enqueue cost", timeIt(WARM, REPS, bridge));
    line("D6b bridge round trip + sync OpenMM stream", timeIt(WARM, REPS, [&]() {
        bridge();
        PushOpenMM push(cu);
        cuStreamSynchronize(ommStream);
    }));
    // 方案 2(host 屏障): 同步 OpenMM context -> Kokkos launch -> Kokkos fence。
    line("D7 host barrier: ctxSync + launch + fence", timeIt(WARM, REPS, [&]() {
        {
            PushOpenMM push(cu);
            cuCtxSynchronize();
        }
        oneLaunch();
        Kokkos::fence();
    }));
    RT(cudaEventDestroy(evK));
    PushOpenMM push(cu);
    CU(cuEventDestroy(evO));
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string order = (argc > 1) ? argv[1] : "";
    const std::string exp = (argc > 2) ? argv[2] : "";
    const std::vector<std::string> exps = {"B", "A", "C1", "C2", "X", "D"};
    if ((order != "openmm-first" && order != "kokkos-first") || std::find(exps.begin(), exps.end(), exp) == exps.end()) {
        std::printf("usage: %s <openmm-first|kokkos-first> <B|A|C1|C2|X|D>\n", argv[0]);
        return 2;
    }
    loadOpenmmPlatforms();
    try {
        Platform::getPlatformByName("CUDA");
    }
    catch (const OpenMMException&) {
        std::printf("EXP [FAIL] CUDA platform not available (run on a GPU node)\n");
        return 1;
    }
    char host[256] = {0};
    gethostname(host, sizeof(host) - 1);
    std::printf("EXP host=%s | OpenMM %s | Kokkos %d.%d.%d | order=%s exp=%s\n", host,
                Platform::getOpenMMVersion().c_str(), KOKKOS_VERSION / 10000, (KOKKOS_VERSION / 100) % 100,
                KOKKOS_VERSION % 100, order.c_str(), exp.c_str());

    try {
        std::unique_ptr<Kokkos::ScopeGuard> guard;
        if (order == "kokkos-first")
            guard.reset(new Kokkos::ScopeGuard(argc, argv));
        std::unique_ptr<System> sys(makeMiniSystem(64, true));
        VerletIntegrator integ(0.001);
        {
            Context ctx(*sys, integ, Platform::getPlatformByName("CUDA"));
            ctx.setPositions(makePositions(64, 7));
            ctx.getState(State::Energy);
            CudaContext& cu = probedCudaContext();
            CU(cuDevicePrimaryCtxRetain(&g_primary, cu.getDevice()));
            showCurrent("after OpenMM Context created" + std::string(guard ? " (Kokkos already up)" : ""), cu);
            if (!guard) {
                guard.reset(new Kokkos::ScopeGuard(argc, argv));
                showCurrent("after Kokkos initialized", cu);
            }
            try {
                if (exp == "B") experimentB(cu, ctx, *sys);
                else if (exp == "A") experimentA(cu, ctx);
                else if (exp == "C1") experimentC1(cu);
                else if (exp == "C2") experimentC2(cu);
                else if (exp == "X") experimentX(cu);
                else if (exp == "D") experimentD(cu);
            }
            catch (const std::exception& e) {
                report(false, "exp " + exp + " threw: " + e.what());
            }
            // OpenMM 的 ContextSelector 要求栈顶是它自己; Kokkos 已把当前换成 primary, 析构前不需要恢复,
            // Context 析构自己 push/pop。
        }
    }
    catch (const std::exception& e) {
        report(false, std::string("setup/teardown threw: ") + e.what());
    }
    std::printf("== interop_experiments %s %s: %s (%d failures)\n", order.c_str(), exp.c_str(),
                failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
