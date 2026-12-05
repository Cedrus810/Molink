#include "CudaCalcMOLINKForceKernel.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <string>

using namespace OpenMM;
using OpenMMKokkos::BoxVectors;

namespace {

// 作用域内保存并还原线程的当前 context(栈顶)。Kokkos/runtime 调用会 cudaSetDevice 把栈顶换成
// primary(P0-3 B3); 还原后外层 OpenMM 代码(含其 ContextSelector)看到的栈顶不变。
struct RestoreCurrentContext {
    CUcontext saved = nullptr;
    RestoreCurrentContext() {
        cuCtxGetCurrent(&saved);
    }
    ~RestoreCurrentContext() {
        cuCtxSetCurrent(saved);
    }
};

// 作用域内把 OpenMM context 推为当前(只用 driver API; 作用域内不得调用 Kokkos/runtime)。
struct PushOpenMMContext {
    explicit PushOpenMMContext(CudaContext& cu) {
        cuCtxPushCurrent(cu.getContext());
    }
    ~PushOpenMMContext() {
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
    }
};

void checkCu(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(r, &name);
        throw OpenMMException(std::string("CudaCalcMOLINKForceKernel: ") + what + ": " + (name ? name : "unknown"));
    }
}

void checkRt(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw OpenMMException(std::string("CudaCalcMOLINKForceKernel: ") + what + ": " + cudaGetErrorName(e));
}

} // namespace

CudaCalcMOLINKForceKernel::CudaCalcMOLINKForceKernel(std::string name, const Platform& platform, ContextImpl& context) :
    CalcMOLINKForceKernel(name, platform),
    cu(*static_cast<CudaPlatform::PlatformData*>(context.getPlatformData())->contexts[0]),
    numAtoms(0), numParams(0), periodic(false), kokkosAcquired(false), kokkosStream(nullptr), kokkosEvent(nullptr),
    ommEvent(nullptr) {
    // Kokkos(连同设备 primary context)只在后端需要时于 initialize 里初始化(2026-11-02, §3.5)。
}

CudaCalcMOLINKForceKernel::~CudaCalcMOLINKForceKernel() {
    // 析构不抛异常, 错误忽略。Kokkos 已于进程退出时 finalize 的情况下, Kokkos 侧资源只能放弃。
    RestoreCurrentContext restore;
    if (backend && backend->usesOpenMMContext()) {
        // 后端的设备内存与外部模块属于 OpenMM context: 在它为当前 context 时销毁; context 已失效则只能放弃。
        if (cu.getContextIsValid()) {
            PushOpenMMContext push(cu);
            backend.reset();
        }
        else
            backend.release();
    }
    if (kokkosAcquired && Kokkos::is_initialized()) {
        cudaSetDevice(cu.getDeviceIndex());
        if (kokkosStream != nullptr)
            cudaStreamSynchronize(kokkosStream);
        backend.reset();  // 后端可能持有 Kokkos view / 外部模块, 须在 Kokkos 存活时销毁
        exec.reset();
        if (kokkosEvent != nullptr)
            cudaEventDestroy(kokkosEvent);
        if (kokkosStream != nullptr)
            cudaStreamDestroy(kokkosStream);
    }
    else if (kokkosAcquired) {
        backend.release();
        exec.release();
    }
    if (ommEvent != nullptr && cu.getContextIsValid()) {
        PushOpenMMContext push(cu);
        cuEventDestroy(ommEvent);
    }
    if (kokkosAcquired)
        OpenMMKokkos::KokkosLifetime::release();
}

void CudaCalcMOLINKForceKernel::initialize(const System& system, const MOLINKForce& force) {
    numAtoms = system.getNumParticles();
    if (force.getNumParticles() > numAtoms)
        throw OpenMMException("MOLINKForce: more particles than the System");
    numParams = force.getNumPerParticleParameters();
    periodic = force.usesPeriodicBoundaryConditions();
    taskOrder = force.resolveExecutionOrder();
    globalValues.clear();
    for (const MOLINKGlobalSlot& slot : MOLINKForce::getBackendGlobalSlots(force.getBackend()))
        globalValues.push_back(slot.defaultValue);
    // 全部模块的全局参数首尾相接, 模块 0 在前(只有模块 0 时与以前相同)。
    globalNames.clear();
    for (int m = 0; m < force.getNumModules(); ++m)
        for (int i = 0; i < force.getNumGlobalParameters(m); ++i)
            globalNames.push_back(force.getGlobalParameterName(i, m));
    if (globalValues.size() < globalNames.size())  // 槽数不限的后端("abi.module"): 槽 = 绑定的参数
        globalValues.resize(globalNames.size(), 0.0);
    backend = createMolinkCudaBackend(force.getBackend(), force.getVariant());
    // 无每粒子参数的后端("abi.module")也给模块 0 分配 1 列, 免得 CudaArray 大小为 0; 其他模块的块接在后面。
    layout = molinkModuleLayout(force, numAtoms);
    const size_t paramSize = layout.totalParams;
    {
        ContextSelector selector(cu);
        params.initialize<double>(cu, paramSize, "molinkForceParams");
    }
    hostParams.assign(paramSize, 0.0);
    numTableValues = layout.totalTables;
    {
        ContextSelector selector(cu);
        tables.initialize<double>(cu, std::max(numTableValues, (size_t) 1), "molinkForceTables");
    }
    hostTables.assign(std::max(numTableValues, (size_t) 1), 0.0);
    if (backend->usesOpenMMContext()) {
        // 不初始化 Kokkos、不建 primary context、不建桥接用的 stream / event。
        ContextSelector selector(cu);
        backend->initializeInContext(cu, force, system);
    }
    else {
        {
            RestoreCurrentContext restore;
            OpenMMKokkos::KokkosLifetime::acquire(Kokkos::InitializationSettings().set_device_id(cu.getDeviceIndex()));
            kokkosAcquired = true;
        }
        {
            PushOpenMMContext push(cu);
            checkCu(cuEventCreate(&ommEvent, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        }
        RestoreCurrentContext restore;
        checkRt(cudaSetDevice(cu.getDeviceIndex()), "cudaSetDevice");
        checkRt(cudaStreamCreateWithFlags(&kokkosStream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        checkRt(cudaEventCreateWithFlags(&kokkosEvent, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        exec.reset(new Kokkos::Cuda(kokkosStream));
        backend->initializeInContext(cu, force, system);
    }
    uploadParameters(force, 0, force.getNumParticles() - 1);
}

void CudaCalcMOLINKForceKernel::uploadParameters(const MOLINKForce& force, int first, int last) {
    // 粒子表按 system 粒子索引对齐; 未出现在表里的粒子参数全为 0。
    std::vector<double> p;
    for (int i = first; i <= last && i < numAtoms; ++i) {
        force.getParticleParameters(i, p);
        std::copy(p.begin(), p.end(), hostParams.begin() + (size_t) i * numParams);
    }
    // 其他模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3): 每次全部粒子。建 Context 之后不能增减模块、改参数个数。
    if (force.getNumModules() != (int) layout.numParams.size())
        throw OpenMMException("MOLINKForce: modules were added after the Context was created");
    for (int m = 1; m < force.getNumModules(); ++m) {
        const int pm = layout.numParams[m];
        if (force.getNumPerParticleParameters(m) != pm)
            throw OpenMMException("MOLINKForce: per-particle parameters of module " + std::to_string(m) +
                                  " were added after the Context was created");
        for (int i = 0; i < force.getNumParticles(m) && i < numAtoms; ++i) {
            force.getParticleParameters(i, p, m);
            std::copy(p.begin(), p.end(), hostParams.begin() + layout.paramOffset[m] + (size_t) i * pm);
        }
    }
    // 表整体上传(docs/ABI_MODULE_LOADER_DESIGN.md §2.9), 全部模块首尾相接。建 Context 之后只能改值: 表的个数或形状变了就报错。
    size_t declared = 0;
    for (int m = 0; m < force.getNumModules(); ++m)
        for (int t = 0; t < force.getNumTables(m); ++t) {
            size_t size = 1;
            for (int n : force.getTableShape(t, m))
                size *= (size_t) n;
            declared += size;
        }
    if (declared != numTableValues)
        throw OpenMMException("MOLINKForce: tables were added or reshaped after the Context was created "
                              "(only their values can be updated)");
    std::vector<double> values;
    size_t offset = 0;
    for (int m = 0; m < force.getNumModules(); ++m)
        for (int t = 0; t < force.getNumTables(m); ++t) {
            force.getTableValues(t, values, m);
            std::copy(values.begin(), values.end(), hostTables.begin() + offset);
            offset += values.size();
        }
    if (kokkosStream != nullptr) {
        // 上传是 OpenMM context 里的同步拷贝, 不与 Kokkos stream 排序: 先等在途的 Kokkos kernel 读完旧参数。
        // (OpenMM context 后端的 kernel 在 OpenMM stream 上, 与上传天然同序。)
        RestoreCurrentContext restore;
        checkRt(cudaSetDevice(cu.getDeviceIndex()), "cudaSetDevice");
        checkRt(cudaStreamSynchronize(kokkosStream), "cudaStreamSynchronize");
    }
    ContextSelector selector(cu);
    params.upload(hostParams);
    if (numTableValues > 0)
        tables.upload(hostTables);
}

double CudaCalcMOLINKForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    if (!includeForces && !includeEnergy)
        return 0.0;
    BoxVectors box;
    if (periodic) {
        Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        box.ax = a[0]; box.ay = a[1]; box.az = a[2];
        box.bx = b[0]; box.by = b[1]; box.bz = b[2];
        box.cx = c[0]; box.cy = c[1]; box.cz = c[2];
        box.computeReciprocal();
    }
    // 全局参数每次现取: setParameter 之后的下一次力评估即生效; 值按 kernel 参数传入, 不需要设备缓冲与同步。
    for (size_t i = 0; i < globalNames.size(); ++i)
        globalValues[i] = context.getParameter(globalNames[i]);

    if (backend->usesOpenMMContext()) {
        // 直接排在 OpenMM 当前 stream 上: 与 OpenMM 自己的 kernel 天然同序, 不桥接、不切换 context。
        ContextSelector selector(cu);
        MolinkCudaBindings bindings{cu, params, numParams, box, periodic, (cudaStream_t) cu.getCurrentStream(),
                                    globalValues.data(), (int) globalValues.size(), tables, numTableValues, &layout};
        if (taskOrder.empty())
            backend->launch(exec.get(), bindings, includeForces, includeEnergy);
        else
            for (int task : taskOrder)
                backend->launchTask(task, exec.get(), bindings, includeForces, includeEnergy);
        return 0.0;
    }

    RestoreCurrentContext restore;
    CUstream ommStream = cu.getCurrentStream();
    {
        PushOpenMMContext push(cu);
        checkCu(cuEventRecord(ommEvent, ommStream), "cuEventRecord");
    }
    checkRt(cudaSetDevice(cu.getDeviceIndex()), "cudaSetDevice");
    checkRt(cudaStreamWaitEvent(kokkosStream, (cudaEvent_t) ommEvent, 0), "cudaStreamWaitEvent");
    MolinkCudaBindings bindings{cu, params, numParams, box, periodic, kokkosStream, globalValues.data(),
                                (int) globalValues.size(), tables, numTableValues, &layout};
    if (taskOrder.empty())
        backend->launch(exec.get(), bindings, includeForces, includeEnergy);
    else
        for (int task : taskOrder)
            backend->launchTask(task, exec.get(), bindings, includeForces, includeEnergy);
    checkRt(cudaEventRecord(kokkosEvent, kokkosStream), "cudaEventRecord");
    {
        PushOpenMMContext push(cu);
        checkCu(cuStreamWaitEvent(ommStream, (CUevent) kokkosEvent, 0), "cuStreamWaitEvent");
    }
    // 能量已进 energyBuffer, 由平台归约; 这里返回 0 以免重复计入。
    return 0.0;
}

void CudaCalcMOLINKForceKernel::copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) {
    uploadParameters(force, firstParticle, lastParticle);
}
