#include "HostCalcMOLINKForceKernel.h"
#include "backends/MolinkCudaBackend.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"
#include <dlfcn.h>
#include <string>

using namespace OpenMM;

namespace {

void checkRt(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw OpenMMException(std::string("MOLINKForce (host staging): ") + what + ": " + cudaGetErrorString(e));
}

// 作用域内把记下的 CUDA context 推为当前(只用 driver API 推 / 弹; 作用域内用 runtime API)。
struct PushContext {
    explicit PushContext(CUcontext c) : active(c != nullptr) {
        if (active)
            cuCtxPushCurrent(c);
    }
    ~PushContext() {
        if (active) {
            CUcontext popped = nullptr;
            cuCtxPopCurrent(&popped);
        }
    }
    bool active;
};

template <class F>
F symbol(void* handle, const char* name) {
    void* p = dlsym(handle, name);
    if (p == nullptr)
        throw OpenMMException(std::string("MOLINKForce: module lacks symbol ") + name);
    return reinterpret_cast<F>(p);
}

} // namespace

HostCalcMOLINKForceKernel::HostCalcMOLINKForceKernel(std::string name, const Platform& platform) :
    CalcMOLINKForceKernel(name, platform) {
}

HostCalcMOLINKForceKernel::~HostCalcMOLINKForceKernel() {
    // 析构不抛异常, 错误忽略。
    PushContext push(cudaContext);
    if (module != nullptr && destroyFn != nullptr)
        destroyFn(module);
    for (void* p : {(void*) posDevice, (void*) forcesDevice, (void*) energyDevice, (void*) paramsDevice, (void*) tablesDevice})
        if (p != nullptr)
            cudaFree(p);
    if (stream != nullptr)
        cudaStreamDestroy(stream);
    if (handle != nullptr)
        dlclose(handle);
}

void HostCalcMOLINKForceKernel::check(molink_status s, const char* what) {
    if (s != MOLINK_OK)
        throw OpenMMException(std::string("MOLINKForce: abi.module (host staging) ") + what + " failed (status " +
                              std::to_string((int) s) + "): " + lastErrorFn(module));
}

void HostCalcMOLINKForceKernel::initialize(const System& system, const MOLINKForce& force) {
    if (force.getBackend() != "abi.module")
        throw OpenMMException("MOLINKForce: backend '" + force.getBackend() + "' has no " + getPlatform().getName() +
                             " implementation (on CPU / Reference only 'abi.module' runs, through its CUDA module)");
    if (force.usesPeriodicBoundaryConditions())
        throw OpenMMException("MOLINKForce: backend 'abi.module' has no minimum-image mode (C ABI modules get unwrapped "
                              "coordinates); do not call setUsesPeriodicBoundaryConditions(true)");
    force.resolveExecutionOrder();  // 只做合法性检查: 这里只有一条路径(拷入 -> 模块 -> 拷出)
    const std::string& path = force.getModuleLibrary();
    if (path.empty())
        throw OpenMMException("MOLINKForce: backend 'abi.module' needs setModuleLibrary(<path to the module .so>)");
    numAtoms = system.getNumParticles();
    numParams = force.getNumPerParticleParameters();
    periodic = system.usesPeriodicBoundaryConditions();
    for (int i = 0; i < force.getNumGlobalParameters(); ++i)
        globalNames.push_back(force.getGlobalParameterName(i));
    globalValues.assign(globalNames.size(), 0.0);

    // 记下当前 context: 初始化 runtime 后取当前的(有当前 context 就是它, 否则是设备的 primary context)。
    checkRt(cudaFree(nullptr), "CUDA runtime initialization");
    if (cuCtxGetCurrent(&cudaContext) != CUDA_SUCCESS || cudaContext == nullptr)
        throw OpenMMException("MOLINKForce (host staging): no current CUDA context");
    PushContext push(cudaContext);

    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr)
        throw OpenMMException(std::string("MOLINKForce: cannot load module: ") + dlerror());
    auto createFn = symbol<molink_status (*)(const molink_manifest_desc*, molink_module**)>(handle, "molink_module_create");
    auto selectFn = symbol<molink_status (*)(molink_module*, const char*)>(handle, "molink_module_select_variant");
    destroyFn = symbol<decltype(destroyFn)>(handle, "molink_module_destroy");
    bindFn = symbol<decltype(bindFn)>(handle, "molink_module_bind_buffers");
    enqueueFn = symbol<decltype(enqueueFn)>(handle, "molink_module_enqueue");
    lastErrorFn = symbol<decltype(lastErrorFn)>(handle, "molink_module_last_error");
    manifest = molinkModuleCreateJson(force, system);
    molink_manifest_desc desc{};
    desc.manifest_json = manifest.c_str();
    desc.manifest_len = manifest.size();
    desc.variant_id = "native_cuda";
    desc.abi_version = MOLINK_ABI_VERSION;
    if (createFn(&desc, &module) != MOLINK_OK || module == nullptr) {
        module = nullptr;
        std::string reason;  // 可选符号(§2.5)
        auto createErrorFn = reinterpret_cast<const char* (*)()>(dlsym(handle, "molink_module_create_error"));
        if (createErrorFn != nullptr && createErrorFn() != nullptr)
            reason = std::string(": ") + createErrorFn();
        throw OpenMMException("MOLINKForce: molink_module_create failed for " + path + reason);
    }
    check(selectFn(module, "native_cuda"), "select_variant(native_cuda)");

    checkRt(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    checkRt(cudaMalloc(&posDevice, 3 * (size_t) numAtoms * sizeof(float)), "cudaMalloc positions");
    checkRt(cudaMalloc(&forcesDevice, 3 * (size_t) numAtoms * sizeof(float)), "cudaMalloc forces");
    checkRt(cudaMalloc(&energyDevice, sizeof(double)), "cudaMalloc energy");
    hostPos.resize(3 * (size_t) numAtoms);
    hostForces.resize(3 * (size_t) numAtoms);
    hostParams.assign((size_t) numParams * numAtoms, 0.0);
    if (!hostParams.empty())
        checkRt(cudaMalloc(&paramsDevice, hostParams.size() * sizeof(double)), "cudaMalloc particle_params");
    size_t numTableValues = 0;
    std::vector<double> values;
    for (int t = 0; t < force.getNumTables(); ++t) {
        force.getTableValues(t, values);
        numTableValues += values.size();
    }
    hostTables.assign(numTableValues, 0.0);
    if (!hostTables.empty())
        checkRt(cudaMalloc(&tablesDevice, hostTables.size() * sizeof(double)), "cudaMalloc tables");
    uploadParameters(force);
}

void HostCalcMOLINKForceKernel::uploadParameters(const MOLINKForce& force) {
    std::vector<double> p;
    for (int i = 0; i < force.getNumParticles() && i < numAtoms; ++i) {
        force.getParticleParameters(i, p);
        std::copy(p.begin(), p.end(), hostParams.begin() + (size_t) i * numParams);
    }
    size_t offset = 0;
    for (int t = 0; t < force.getNumTables(); ++t) {
        force.getTableValues(t, p);
        if (offset + p.size() > hostTables.size())
            throw OpenMMException("MOLINKForce: tables were added or reshaped after the Context was created "
                                  "(only their values can be updated)");
        std::copy(p.begin(), p.end(), hostTables.begin() + offset);
        offset += p.size();
    }
    if (offset != hostTables.size())
        throw OpenMMException("MOLINKForce: tables were added or reshaped after the Context was created "
                              "(only their values can be updated)");
    PushContext push(cudaContext);
    if (paramsDevice != nullptr)
        checkRt(cudaMemcpy(paramsDevice, hostParams.data(), hostParams.size() * sizeof(double), cudaMemcpyHostToDevice),
                "upload particle_params");
    if (tablesDevice != nullptr)
        checkRt(cudaMemcpy(tablesDevice, hostTables.data(), hostTables.size() * sizeof(double), cudaMemcpyHostToDevice),
                "upload tables");
}

double HostCalcMOLINKForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    if (!includeForces && !includeEnergy)
        return 0.0;
    // CPU 平台与 Reference 平台共用 ReferencePlatform::PlatformData(CpuPlatform.h 的注释): system 序、未折回的坐标与力数组。
    ReferencePlatform::PlatformData& data = *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    const std::vector<Vec3>& positions = *data.positions;
    for (int i = 0; i < numAtoms; ++i)
        for (int d = 0; d < 3; ++d)
            hostPos[3 * i + d] = (float) positions[i][d];
    for (size_t i = 0; i < globalNames.size(); ++i)
        globalValues[i] = context.getParameter(globalNames[i]);
    if (periodic) {
        Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        for (int d = 0; d < 3; ++d) {
            hostBox[d] = a[d];
            hostBox[3 + d] = b[d];
            hostBox[6 + d] = c[d];
        }
    }
    double energy = 0.0;
    {
        PushContext push(cudaContext);
        checkRt(cudaMemcpyAsync(posDevice, hostPos.data(), hostPos.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
                "upload positions");
        // 标准缓冲区表(docs/ABI_MODULE_LOADER_DESIGN.md §2.3), 与 CUDA 后端绑定同一组名字。
        molink_buffer_slot slots[7];
        size_t n = 0;
        slots[n++] = {"positions", posDevice, hostPos.size() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
        slots[n++] = {"forces", forcesDevice, hostForces.size() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
        slots[n++] = {"energy", energyDevice, sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
        if (!globalValues.empty())
            slots[n++] = {"globals", globalValues.data(), globalValues.size() * sizeof(double), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
        if (paramsDevice != nullptr)
            slots[n++] = {"particle_params", paramsDevice, hostParams.size() * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
        if (periodic)
            slots[n++] = {"box", hostBox, sizeof(hostBox), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
        if (tablesDevice != nullptr)
            slots[n++] = {"tables", tablesDevice, hostTables.size() * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
        molink_buffer_map map{slots, n};
        check(bindFn(module, &map), "bind_buffers");
        check(enqueueFn(module, (molink_stream) stream, nullptr, 0, nullptr), "enqueue");
        checkRt(cudaMemcpyAsync(hostForces.data(), forcesDevice, hostForces.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "download forces");
        checkRt(cudaMemcpyAsync(&energy, energyDevice, sizeof(double), cudaMemcpyDeviceToHost, stream), "download energy");
        checkRt(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
    if (includeForces) {
        std::vector<Vec3>& forces = *data.forces;
        for (int i = 0; i < numAtoms; ++i)
            forces[i] += Vec3(hostForces[3 * i], hostForces[3 * i + 1], hostForces[3 * i + 2]);
    }
    return includeEnergy ? energy : 0.0;
}

void HostCalcMOLINKForceKernel::copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle,
                                                        int lastParticle) {
    uploadParameters(force);
}
