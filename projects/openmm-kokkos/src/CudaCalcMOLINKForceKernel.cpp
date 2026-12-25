#include "CudaCalcMOLINKForceKernel.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cstring>
#include <utility>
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

// 异步执行的汇合(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md §2): 私有缓冲(64 位定点, 与 OpenMM 力缓冲同布局)原子加进
// OpenMM 力缓冲; 能量加进 energyBuffer[0]。在 OpenMM 主流上执行。整数加法与顺序无关, 力与同步时逐位相同。
template <class EnergyT>
__global__ void asyncJoinKernel(const unsigned long long* __restrict__ priv, const EnergyT* __restrict__ privEnergy,
                                unsigned long long* __restrict__ forceBuffers, EnergyT* __restrict__ energyBuffer,
                                bool includeForces, bool includeEnergy, int padded, int numAtoms) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0)
            atomicAdd(&energyBuffer[0], privEnergy[0]);
        if (includeForces) {
            atomicAdd(&forceBuffers[row], priv[row]);
            atomicAdd(&forceBuffers[row + padded], priv[row + padded]);
            atomicAdd(&forceBuffers[row + 2 * (long long) padded], priv[row + 2 * (long long) padded]);
        }
    }
}

using AsyncState = CudaCalcMOLINKForceKernel::AsyncState;

class AsyncJoin : public ComputeContext::ForcePostComputation {
public:
    explicit AsyncJoin(std::shared_ptr<AsyncState> state) : s(std::move(state)) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) override {
        if (!s->alive || !s->pending)
            return 0.0;
        s->pending = false;
        CudaContext& cu = *s->cu;
        ContextSelector selector(cu);
        CUstream main = cu.getCurrentStream();
        checkCu(cuStreamWaitEvent(main, s->join, 0), "cuStreamWaitEvent(join)");
        const int threads = 256, blocks = (s->numAtoms + threads - 1) / threads;
        if (cu.getEnergyBuffer().getElementSize() == (int) sizeof(double))
            asyncJoinKernel<double><<<blocks, threads, 0, (cudaStream_t) main>>>(
                (const unsigned long long*) s->forces,
                (const double*) s->energy,
                (unsigned long long*) molinkDevPtr(cu.getLongForceBuffer()),
                (double*) molinkDevPtr(cu.getEnergyBuffer()), s->includeForces, s->includeEnergy,
                cu.getPaddedNumAtoms(), s->numAtoms);
        else
            asyncJoinKernel<float><<<blocks, threads, 0, (cudaStream_t) main>>>(
                (const unsigned long long*) s->forces,
                (const float*) s->energy,
                (unsigned long long*) molinkDevPtr(cu.getLongForceBuffer()),
                (float*) molinkDevPtr(cu.getEnergyBuffer()), s->includeForces, s->includeEnergy,
                cu.getPaddedNumAtoms(), s->numAtoms);
        checkRt(cudaGetLastError(), "asyncJoinKernel");
        return 0.0;
    }

private:
    std::shared_ptr<AsyncState> s;
};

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
    if (async) {
        async->alive = false;  // post-computation 归 OpenMM context, 之后只看到 alive = false
        if (cu.getContextIsValid()) {
            PushOpenMMContext push(cu);
            if (async->side != nullptr) {
                cuStreamSynchronize(async->side);
                cuStreamDestroy(async->side);
            }
            if (async->fork != nullptr)
                cuEventDestroy(async->fork);
            if (async->join != nullptr)
                cuEventDestroy(async->join);
        }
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
    if (force.hasModuleWeights())
        for (int m = 0; m < force.getNumModules(); ++m) {
            weightConstants.push_back(force.getModuleWeight(m));
            weightNames.push_back(force.getModuleWeightParameter(m));
        }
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
        for (int i = 0; i < force.getNumEnergyParameterDerivatives(); ++i)
            cu.addEnergyParameterDerivative(force.getEnergyParameterDerivativeName(i));
        // 参数导数写进 OpenMM 的共用缓冲, 主 stream 上别的力也在写(不是原子加): 登记了导数就不用侧流, 结果相同
        if (force.getAsyncExecution() && backend->supportsScatterTarget() && force.getNumEnergyParameterDerivatives() == 0) {
            // 异步执行(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md): 侧流非阻塞(不与 OpenMM 的 legacy 默认流隐式同步)。
            async = std::make_shared<AsyncState>();
            async->cu = &cu;
            async->numAtoms = numAtoms;
            if (force.getAsyncStreamHighPriority()) {  // 只改调度: 侧流用设备允许的最高优先级(数值最小)
                int least = 0, greatest = 0;
                checkCu(cuCtxGetStreamPriorityRange(&least, &greatest), "cuCtxGetStreamPriorityRange");
                checkCu(cuStreamCreateWithPriority(&async->side, CU_STREAM_NON_BLOCKING, greatest),
                        "cuStreamCreateWithPriority(side)");
            }
            else
                checkCu(cuStreamCreate(&async->side, CU_STREAM_NON_BLOCKING), "cuStreamCreate(side)");
            checkCu(cuEventCreate(&async->fork, CU_EVENT_DISABLE_TIMING), "cuEventCreate(fork)");
            checkCu(cuEventCreate(&async->join, CU_EVENT_DISABLE_TIMING), "cuEventCreate(join)");
            asyncForces.initialize<long long>(cu, 3 * (size_t) cu.getPaddedNumAtoms(), "molinkAsyncForces");
            // 能量: 这时 OpenMM 的 energyBuffer 还没分配(元素大小读不到), 所以固定分配 8 字节(装得下 double 或 float),
            // 类型在执行时按 energyBuffer 的元素大小定(scatter / 汇合两边同一判断), 每次清零 8 字节。
            // (2026-11-24 第一次冒烟: 这里按 initialize 时的元素大小分配成 4 字节, double 写进去高 4 字节不清零, 能量逐次累加)
            asyncEnergy.initialize<double>(cu, 1, "molinkAsyncEnergy");
            async->forces = molinkDevPtr(asyncForces);
            async->energy = molinkDevPtr(asyncEnergy);
            cu.addPostComputation(new AsyncJoin(async));
        }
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
    // 2026-11-27 B6(openmm-ES docs/design_opes_gpu_table.md): 每张表只把与镜像逐位不同的 [lo, hi) 拷进镜像并上传;
    // 第一次整体上传。逐位比较(memcmp): -0.0 与 0.0、不同的 NaN 位型都算改了。直接读 Force 里的存储, 不经临时 vector。
    std::vector<std::pair<size_t, size_t>> spans;
    size_t offset = 0;
    for (int m = 0; m < force.getNumModules(); ++m)
        for (int t = 0; t < force.getNumTables(m); ++t) {
            const std::vector<double>& values = force.getTableValuesRef(t, m);
            const size_t n = values.size();
            double* mirror = hostTables.data() + offset;
            if (!tablesUploaded) {
                std::copy(values.begin(), values.end(), mirror);
            }
            else if (n > 0 && std::memcmp(values.data(), mirror, n * sizeof(double)) != 0) {
                size_t lo = 0, hi = n;
                while (std::memcmp(values.data() + lo, mirror + lo, sizeof(double)) == 0)
                    ++lo;
                while (std::memcmp(values.data() + hi - 1, mirror + hi - 1, sizeof(double)) == 0)
                    --hi;
                std::copy(values.begin() + lo, values.begin() + hi, mirror + lo);
                spans.emplace_back(offset + lo, hi - lo);
            }
            offset += n;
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
    if (numTableValues > 0) {
        if (!tablesUploaded)
            tables.upload(hostTables);
        else
            for (const auto& sp : spans)
                tables.uploadSubArray(hostTables.data() + sp.first, (int) sp.first, (int) sp.second);
        tablesUploaded = true;
    }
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
    weightValues = weightConstants;
    for (size_t m = 0; m < weightValues.size(); ++m)
        if (!weightNames[m].empty())
            weightValues[m] *= context.getParameter(weightNames[m]);
    const double* const weights = weightValues.empty() ? nullptr : weightValues.data();

    if (async) {
        // 异步执行(docs/MOLINK_ASYNC_EXECUTION_DESIGN.md §2): 主流记 fork -> 侧流等 fork、清零私有缓冲、整条 MOLINK 链、
        // scatter 到私有缓冲、记 join; 汇合在本 Force 的 post-computation(AsyncJoin)里, 在主流上。
        ContextSelector selector(cu);
        // 上一轮分叉了却没走到汇合(这一轮之前有异常中断了力评估): 那一轮的结果作废。侧流按序执行, 下面的清零排在它之后, 照常继续。
        async->pending = false;
        CUstream main = cu.getCurrentStream();
        MolinkCudaBindings bindings{cu, params, numParams, box, periodic, (cudaStream_t) async->side,
                                    globalValues.data(), (int) globalValues.size(), tables, numTableValues, &layout,
                                    (unsigned long long*) async->forces, async->energy, weights, observing};
        // 取坐标(gather, 任务 0)排在主流上、分叉之前: 坐标快照与同步时在同一个逻辑时刻取, 不与分叉之后主流上的工作抢读。
        // (2026-11-24 冒烟: gather 放在侧流时, loadCheckpoint 撤销一次原子重排后的第一次力评估, 模块拿到的 float 坐标
        //  与同步差 1-2 个末位, 轨迹分叉; experiments/2026-11-24_molink_async/RESULTS.md §3)
        std::vector<int> order = taskOrder;
        if (order.empty())
            order = {0, 1, 2};  // 后端手写顺序(supportsScatterTarget 的后端: 0 gather, 1 module, 2 scatter)
        size_t k = 0;
        if (!order.empty() && order[0] == 0) {
            MolinkCudaBindings onMain = bindings;
            onMain.stream = (cudaStream_t) main;
            backend->launchTask(0, exec.get(), onMain, includeForces, includeEnergy);
            k = 1;
        }
        checkCu(cuEventRecord(async->fork, main), "cuEventRecord(fork)");
        checkCu(cuStreamWaitEvent(async->side, async->fork, 0), "cuStreamWaitEvent(fork)");
        // 私有缓冲不清零: scatter 写私有缓冲时直接存(每行一个线程), 汇合只读本轮写过的部分(includeForces / includeEnergy 同一组标志)。
        // (第一版在侧流开头清零 1.17 MB, openmm-ES 在 C5 时间线里看到它被挤到 11 µs, 2026-11-24 去掉)
        for (; k < order.size(); ++k)
            backend->launchTask(order[k], exec.get(), bindings, includeForces, includeEnergy);
        checkCu(cuEventRecord(async->join, async->side), "cuEventRecord(join)");
        async->includeForces = includeForces;
        async->includeEnergy = includeEnergy;
        async->pending = true;
        return 0.0;
    }
    if (backend->usesOpenMMContext()) {
        // 直接排在 OpenMM 当前 stream 上: 与 OpenMM 自己的 kernel 天然同序, 不桥接、不切换 context。
        ContextSelector selector(cu);
        MolinkCudaBindings bindings{cu, params, numParams, box, periodic, (cudaStream_t) cu.getCurrentStream(),
                                    globalValues.data(), (int) globalValues.size(), tables, numTableValues, &layout};
        bindings.weights = weights;
        bindings.observing = observing;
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

int CudaCalcMOLINKForceKernel::checkModuleStatuses(ContextImpl& context) {
    ContextSelector selector(cu);
    return backend->checkModuleStatuses();
}

std::string CudaCalcMOLINKForceKernel::replaceModule(ContextImpl& context, const MOLINKForce& force, int module) {
    ContextSelector selector(cu);
    checkCu(cuCtxSynchronize(), "cuCtxSynchronize");  // 旧模块可能还有排着的工作(异步 / 自己的 stream)
    return backend->replaceModule(force, context.getSystem(), module);
}

std::pair<std::string, std::string> CudaCalcMOLINKForceKernel::getModuleState(ContextImpl& context, int module, bool withData) {
    ContextSelector selector(cu);
    if (withData)
        checkCu(cuCtxSynchronize(), "cuCtxSynchronize");
    return backend->moduleState(module, withData);
}

void CudaCalcMOLINKForceKernel::setModuleState(ContextImpl& context, int module, const std::string& format, const std::string& data) {
    ContextSelector selector(cu);
    checkCu(cuCtxSynchronize(), "cuCtxSynchronize");
    backend->setModuleState(module, format, data);
}

void CudaCalcMOLINKForceKernel::setObserving(bool on) {
    if (on && !backend->supportsScatterTarget())
        throw OpenMMException("MOLINKForce: observe needs backend 'abi.module'");
    observing = on;
}

std::string CudaCalcMOLINKForceKernel::getModuleInfo(ContextImpl& context, int module) {
    return backend->moduleInfo(module);
}

std::string CudaCalcMOLINKForceKernel::getModuleTimings(ContextImpl& context, bool reset) {
    ContextSelector selector(cu);
    return backend->moduleTimings(reset);
}

std::vector<double> CudaCalcMOLINKForceKernel::getModuleQuantity(ContextImpl& context, int module, const std::string& name) {
    ContextSelector selector(cu);
    checkCu(cuCtxSynchronize(), "cuCtxSynchronize");  // 模块可能在侧流 / 自己的 stream 上
    return backend->moduleQuantity(module, name);
}
