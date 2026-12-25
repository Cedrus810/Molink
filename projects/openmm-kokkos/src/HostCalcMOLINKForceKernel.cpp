#include "HostCalcMOLINKForceKernel.h"
#include "backends/MolinkCudaBackend.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"
#include <cmath>
#include <map>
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
    // 析构不抛异常, 错误忽略。后建的模块先销毁。
    PushContext push(cudaContext);
    for (auto it = mods.rbegin(); it != mods.rend(); ++it) {
        if (it->module != nullptr && it->destroyFn != nullptr)
            it->destroyFn(it->module);
        for (void* p : {(void*) it->forcesDevice, (void*) it->energyDevice, (void*) it->paramsDevice, (void*) it->tablesDevice,
                        (void*) it->pairsDevice, (void*) it->countsDevice, (void*) it->virialDevice,
                        (void*) it->atomEnergiesDevice, (void*) it->paramDerivsDevice})
            if (p != nullptr)
                cudaFree(p);
    }
    if (posDevice != nullptr)
        cudaFree(posDevice);
    for (void* p : sharedDevice)
        if (p != nullptr)
            cudaFree(p);
    if (stream != nullptr)
        cudaStreamDestroy(stream);
    for (auto it = mods.rbegin(); it != mods.rend(); ++it)
        if (it->handle != nullptr)
            dlclose(it->handle);
}

void HostCalcMOLINKForceKernel::check(const HostModule& hm, molink_status s, const char* what) {
    if (s != MOLINK_OK)
        throw OpenMMException(std::string("MOLINKForce: abi.module (host staging) ") + what + " failed (status " +
                              std::to_string((int) s) + "): " + hm.lastErrorFn(hm.module));
}

void HostCalcMOLINKForceKernel::initialize(const System& system, const MOLINKForce& force) {
    if (force.getBackend() != "abi.module")
        throw OpenMMException("MOLINKForce: backend '" + force.getBackend() + "' has no " + getPlatform().getName() +
                             " implementation (on CPU / Reference only 'abi.module' runs, through its CUDA module)");
    if (force.usesPeriodicBoundaryConditions())
        throw OpenMMException("MOLINKForce: backend 'abi.module' has no minimum-image mode (C ABI modules get unwrapped "
                              "coordinates); do not call setUsesPeriodicBoundaryConditions(true)");
    force.resolveExecutionOrder();  // 只做合法性检查: 这里只有一条路径(拷入 -> 模块 -> 拷出)
    if (force.getModuleLibrary().empty())
        throw OpenMMException("MOLINKForce: backend 'abi.module' needs setModuleLibrary(<path to the module .so>)");
    order = force.getModuleOrder();  // 共享缓冲的合法性与执行顺序(docs/MODULE_DATAFLOW_DESIGN.md §3)
    numAtoms = system.getNumParticles();
    periodic = system.usesPeriodicBoundaryConditions();

    // 记下当前 context: 初始化 runtime 后取当前的(有当前 context 就是它, 否则是设备的 primary context)。
    checkRt(cudaFree(nullptr), "CUDA runtime initialization");
    if (cuCtxGetCurrent(&cudaContext) != CUDA_SUCCESS || cudaContext == nullptr)
        throw OpenMMException("MOLINKForce (host staging): no current CUDA context");
    PushContext push(cudaContext);
    checkRt(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    checkRt(cudaMalloc(&posDevice, 3 * (size_t) numAtoms * sizeof(float)), "cudaMalloc positions");
    hostPos.resize(3 * (size_t) numAtoms);
    for (int i = 0; i < force.getNumSharedBuffers(); ++i) {  // 分配后清零一次(§4)
        sharedNames.push_back(force.getSharedBufferName(i));
        sharedBytes.push_back((size_t) force.getSharedBufferBytes(i));
        sharedDevice.push_back(nullptr);
        checkRt(cudaMalloc(&sharedDevice.back(), sharedBytes.back()), "cudaMalloc shared buffer");
        checkRt(cudaMemset(sharedDevice.back(), 0, sharedBytes.back()), "clear shared buffer");
    }
    for (int i = 0; i < force.getNumEnergyParameterDerivatives(); ++i)
        derivatives.push_back(force.getEnergyParameterDerivativeName(i));
    mods.resize(force.getNumModules());
    for (int m = 0; m < force.getNumModules(); ++m)
        loadModule(system, force, m);
    if (force.getNumSharedBuffers() > 0) {  // 共享缓冲的语义契约(docs/MODULE_DATAFLOW_DESIGN.md §9)
        std::vector<std::map<std::string, std::string>> contracts;
        for (int m = 0; m < (int) mods.size(); ++m)
            contracts.push_back(bufferContracts(force, m));
        molinkCheckBufferContracts(force, contracts);
    }
    for (int s = 0; s < force.getNumStatistics(); ++s) {
        statistics.emplace_back();
        for (int t = 0; t < force.getNumStatisticsTerms(s); ++t)
            statistics.back().push_back(force.getStatisticsTerm(s, t));
    }
    uploadParameters(force);
}

// 模块的力分量(kJ/mol/nm), 读宿主副本
double HostCalcMOLINKForceKernel::force(const HostModule& hm, int i, int d) const {
    const void* raw = hm.hostForces.data();
    return hm.caps.format == MOLINK_FORCE_FIXED64 ? (double) ((const long long*) raw)[i + d * (size_t) numAtoms] / 4294967296.0
           : hm.caps.format == MOLINK_FORCE_F64   ? ((const double*) raw)[3 * i + d]
                                                  : (double) ((const float*) raw)[3 * i + d];
}

// 按 force 里模块 m 的 library / config 装载并 create(抛异常时由调用方 close)
void HostCalcMOLINKForceKernel::createInstance(const System& system, const MOLINKForce& force, int m, HostModule& hm) {
    hm.path = force.getModuleLibrary(m);
    hm.config = force.getModuleConfig(m);
    hm.handle = dlopen(hm.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (hm.handle == nullptr)
        throw OpenMMException(std::string("MOLINKForce: cannot load module: ") + dlerror());
    auto createFn = symbol<molink_status (*)(const molink_manifest_desc*, molink_module**)>(hm.handle, "molink_module_create");
    auto selectFn = symbol<molink_status (*)(molink_module*, const char*)>(hm.handle, "molink_module_select_variant");
    hm.destroyFn = symbol<decltype(hm.destroyFn)>(hm.handle, "molink_module_destroy");
    hm.bindFn = symbol<decltype(hm.bindFn)>(hm.handle, "molink_module_bind_buffers");
    hm.enqueueFn = symbol<decltype(hm.enqueueFn)>(hm.handle, "molink_module_enqueue");
    hm.lastErrorFn = symbol<decltype(hm.lastErrorFn)>(hm.handle, "molink_module_last_error");
    hm.caps = molinkModuleCaps(hm.handle, force, m);
    hm.checkStatusFn = reinterpret_cast<MolinkCheckStatusFn>(dlsym(hm.handle, "molink_module_check_status"));
    if (periodic) {
        Vec3 v[3];
        system.getDefaultPeriodicBoxVectors(v[0], v[1], v[2]);
        for (int k = 0; k < 9; ++k)
            hostBox[k] = v[k / 3][k % 3];
        molinkCheckTriclinic(hm.caps, hostBox, m, hm.path);
    }
    hm.manifest = molinkModuleCreateJson(force, system, m, &hm.caps, numAtoms);
    molink_manifest_desc desc{};
    desc.manifest_json = hm.manifest.c_str();
    desc.manifest_len = hm.manifest.size();
    desc.variant_id = "native_cuda";
    desc.abi_version = MOLINK_ABI_VERSION;
    if (createFn(&desc, &hm.module) != MOLINK_OK || hm.module == nullptr) {
        hm.module = nullptr;
        std::string reason;  // 可选符号(§2.5); 紧接着这次 create 读
        auto createErrorFn = reinterpret_cast<const char* (*)()>(dlsym(hm.handle, "molink_module_create_error"));
        if (createErrorFn != nullptr && createErrorFn() != nullptr)
            reason = std::string(": ") + createErrorFn();
        throw OpenMMException("MOLINKForce: molink_module_create failed for " + hm.path +
                              (mods.size() > 1 ? " module " + std::to_string(m) : std::string()) + reason);
    }
    check(hm, selectFn(hm.module, "native_cuda"), "select_variant(native_cuda)");
}

std::map<std::string, std::string> HostCalcMOLINKForceKernel::bufferContracts(const MOLINKForce& force, int m) const {
    std::map<std::string, std::string> out;
    auto fn = reinterpret_cast<const char* (*)(const molink_module*, const char*)>(dlsym(mods[m].handle, "molink_module_buffer_contract"));
    if (fn != nullptr)
        for (int pass = 0; pass < 2; ++pass)
            for (const std::string& b : pass == 0 ? force.getModuleOutputs(m) : force.getModuleInputs(m))
                if (const char* c = fn(mods[m].module, b.c_str()))
                    out[b] = c;
    return out;
}

std::string HostCalcMOLINKForceKernel::replaceModule(ContextImpl& context, const MOLINKForce& force, int m) {
    PushContext push(cudaContext);
    checkRt(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    HostModule& hm = mods.at(m);
    HostModule fresh;
    auto swapInstance = [&]() {  // 只换与库、实例有关的字段
        std::swap(hm.path, fresh.path);
        std::swap(hm.manifest, fresh.manifest);
        std::swap(hm.config, fresh.config);
        std::swap(hm.handle, fresh.handle);
        std::swap(hm.module, fresh.module);
        std::swap(hm.destroyFn, fresh.destroyFn);
        std::swap(hm.bindFn, fresh.bindFn);
        std::swap(hm.enqueueFn, fresh.enqueueFn);
        std::swap(hm.lastErrorFn, fresh.lastErrorFn);
        std::swap(hm.caps, fresh.caps);
        std::swap(hm.checkStatusFn, fresh.checkStatusFn);
    };
    auto closeFresh = [&]() {
        if (fresh.module != nullptr && fresh.destroyFn != nullptr)
            fresh.destroyFn(fresh.module);
        if (fresh.handle != nullptr)
            dlclose(fresh.handle);
    };
    bool swapped = false;
    try {
        createInstance(context.getSystem(), force, m, fresh);
        if (fresh.caps.format != hm.caps.format)
            throw OpenMMException("MOLINKForce: replaceModule: " + fresh.path + " writes another force buffer type than module " +
                                  std::to_string(m) + " (" + hm.path + ")");
        swapInstance();
        swapped = true;
        if (!sharedNames.empty()) {
            std::vector<std::map<std::string, std::string>> contracts;
            for (int i = 0; i < (int) mods.size(); ++i)
                contracts.push_back(bufferContracts(force, i));
            molinkCheckBufferContracts(force, contracts);
        }
    }
    catch (...) {
        if (swapped)
            swapInstance();
        closeFresh();
        throw;
    }
    std::string status;
    if (fresh.checkStatusFn != nullptr)
        status = molinkCallCheckStatus(fresh.checkStatusFn, fresh.module, m, fresh.path);
    closeFresh();
    hm.evaluated = 0;
    ++hm.generation;
    return status;
}

void HostCalcMOLINKForceKernel::loadModule(const System& system, const MOLINKForce& force, int m) {
    HostModule& hm = mods[m];
    hm.path = force.getModuleLibrary(m);
    hm.numParams = force.getNumPerParticleParameters(m);
    for (int i = 0; i < force.getNumGlobalParameters(m); ++i)
        hm.globalNames.push_back(force.getGlobalParameterName(i, m));
    hm.globalValues.assign(hm.globalNames.size(), 0.0);
    for (int l = 0; l < force.getNumNeighborLists(m); ++l) {
        hm.nbGroupA.push_back(force.getNeighborListGroupA(l, m));
        hm.nbGroupB.push_back(force.getNeighborListGroupB(l, m));
        hm.nbCutoff.push_back(force.getNeighborListCutoff(l, m));
        for (const std::vector<int>* g : {&hm.nbGroupA.back(), &hm.nbGroupB.back()})
            for (int i : *g)
                if (i >= numAtoms)
                    throw OpenMMException("MOLINKForce: neighbor list '" + force.getNeighborListName(l, m) + "' has atom " +
                                          std::to_string(i) + " >= the number of particles");
    }
    createInstance(system, force, m, hm);
    hm.producesForces = force.getModuleProducesForces(m);
    hm.weight = force.getModuleWeight(m);
    hm.weightParameter = force.getModuleWeightParameter(m);
    hm.observeOnly = force.getModuleObserveOnly(m);
    for (int pass = 0; pass < 2; ++pass)
        for (const std::string& b : pass == 0 ? force.getModuleOutputs(m) : force.getModuleInputs(m))
            for (size_t i = 0; i < sharedNames.size(); ++i)
                if (sharedNames[i] == b)
                    (pass == 0 ? hm.outputs : hm.inputs).push_back((int) i);
    const size_t forceBytes = hm.caps.forceBytes(numAtoms, numAtoms);
    checkRt(cudaMalloc(&hm.forcesDevice, forceBytes), "cudaMalloc forces");
    if (hm.producesForces && force.getReportVirial())
        checkRt(cudaMalloc(&hm.virialDevice, 9 * sizeof(double)), "cudaMalloc virial");
    if (hm.producesForces && force.getReportAtomEnergies())
        checkRt(cudaMalloc(&hm.atomEnergiesDevice, (size_t) numAtoms * sizeof(double)), "cudaMalloc atom_energies");
    if (force.needsParameterDerivatives(m)) {
        hm.paramDerivs.assign(hm.globalNames.size(), 0.0);
        checkRt(cudaMalloc(&hm.paramDerivsDevice, hm.paramDerivs.size() * sizeof(double)), "cudaMalloc parameter_derivatives");
    }
    checkRt(cudaMalloc(&hm.energyDevice, sizeof(double)), "cudaMalloc energy");
    hm.hostForces.resize(forceBytes);
    hm.hostParams.assign((size_t) hm.numParams * numAtoms, 0.0);
    if (!hm.hostParams.empty())
        checkRt(cudaMalloc(&hm.paramsDevice, hm.hostParams.size() * sizeof(double)), "cudaMalloc particle_params");
    size_t numTableValues = 0;
    std::vector<double> values;
    for (int t = 0; t < force.getNumTables(m); ++t) {
        force.getTableValues(t, values, m);
        numTableValues += values.size();
    }
    hm.hostTables.assign(numTableValues, 0.0);
    if (!hm.hostTables.empty())
        checkRt(cudaMalloc(&hm.tablesDevice, hm.hostTables.size() * sizeof(double)), "cudaMalloc tables");
    if (!hm.nbCutoff.empty())
        checkRt(cudaMalloc(&hm.countsDevice, 2 * hm.nbCutoff.size() * sizeof(int)), "cudaMalloc neighbor_counts");
}

void HostCalcMOLINKForceKernel::buildNeighborPairs(HostModule& hm, const std::vector<Vec3>& positions) {
    // 最小镜像: 分数坐标取整(与 abi_probe 同一做法); 非周期体系直接取差。
    Vec3 a(hostBox[0], hostBox[1], hostBox[2]), b(hostBox[3], hostBox[4], hostBox[5]), c(hostBox[6], hostBox[7], hostBox[8]);
    Vec3 ia, ib, ic;
    if (periodic) {
        const Vec3 bxc = b.cross(c), cxa = c.cross(a), axb = a.cross(b);
        const double inv = 1.0 / a.dot(bxc);
        ia = bxc * inv;
        ib = cxa * inv;
        ic = axb * inv;
    }
    auto close = [&](int i, int j, double cut2) {
        Vec3 d = positions[i] - positions[j];
        if (periodic) {
            double fx = ia.dot(d), fy = ib.dot(d), fz = ic.dot(d);
            fx -= std::rint(fx);
            fy -= std::rint(fy);
            fz -= std::rint(fz);
            d = a * fx + b * fy + c * fz;
        }
        return d.dot(d) < cut2;
    };
    hm.hostPairs.clear();
    hm.hostCounts.assign(2 * hm.nbCutoff.size(), 0);
    for (size_t l = 0; l < hm.nbCutoff.size(); ++l) {
        const double cut2 = hm.nbCutoff[l] * hm.nbCutoff[l];
        const std::vector<int>& ga = hm.nbGroupA[l];
        const std::vector<int>& gb = hm.nbGroupB[l];
        hm.hostCounts[2 * l] = (int) (hm.hostPairs.size() / 2);
        for (size_t p = 0; p < ga.size(); ++p) {
            if (gb.empty()) {
                for (size_t q = p + 1; q < ga.size(); ++q)
                    if (close(ga[p], ga[q], cut2))
                        hm.hostPairs.insert(hm.hostPairs.end(), {ga[p], ga[q]});
            }
            else
                for (int j : gb)
                    if (j != ga[p] && close(ga[p], j, cut2))
                        hm.hostPairs.insert(hm.hostPairs.end(), {ga[p], j});
        }
        hm.hostCounts[2 * l + 1] = (int) (hm.hostPairs.size() / 2) - hm.hostCounts[2 * l];
    }
    if (hm.hostPairs.empty())
        hm.hostPairs.assign(2, 0);  // 缓冲至少一对, 免得大小为 0
    if (hm.hostPairs.size() > hm.pairsDeviceCapacity) {
        if (hm.pairsDevice != nullptr)
            checkRt(cudaFree(hm.pairsDevice), "cudaFree neighbor_pairs");
        hm.pairsDeviceCapacity = hm.hostPairs.size();
        checkRt(cudaMalloc(&hm.pairsDevice, hm.pairsDeviceCapacity * sizeof(int)), "cudaMalloc neighbor_pairs");
    }
}

void HostCalcMOLINKForceKernel::uploadParameters(const MOLINKForce& force) {
    if (force.getNumModules() != (int) mods.size())
        throw OpenMMException("MOLINKForce: modules were added after the Context was created");
    std::vector<double> p;
    for (int m = 0; m < (int) mods.size(); ++m) {
        HostModule& hm = mods[m];
        for (int i = 0; i < force.getNumParticles(m) && i < numAtoms; ++i) {
            force.getParticleParameters(i, p, m);
            std::copy(p.begin(), p.end(), hm.hostParams.begin() + (size_t) i * hm.numParams);
        }
        size_t offset = 0;
        for (int t = 0; t < force.getNumTables(m); ++t) {
            force.getTableValues(t, p, m);
            if (offset + p.size() > hm.hostTables.size())
                throw OpenMMException("MOLINKForce: tables were added or reshaped after the Context was created "
                                      "(only their values can be updated)");
            std::copy(p.begin(), p.end(), hm.hostTables.begin() + offset);
            offset += p.size();
        }
        if (offset != hm.hostTables.size())
            throw OpenMMException("MOLINKForce: tables were added or reshaped after the Context was created "
                                  "(only their values can be updated)");
        PushContext push(cudaContext);
        if (hm.paramsDevice != nullptr)
            checkRt(cudaMemcpy(hm.paramsDevice, hm.hostParams.data(), hm.hostParams.size() * sizeof(double),
                               cudaMemcpyHostToDevice), "upload particle_params");
        if (hm.tablesDevice != nullptr)
            checkRt(cudaMemcpy(hm.tablesDevice, hm.hostTables.data(), hm.hostTables.size() * sizeof(double),
                               cudaMemcpyHostToDevice), "upload tables");
    }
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
    for (HostModule& hm : mods)
        for (size_t i = 0; i < hm.globalNames.size(); ++i)
            hm.globalValues[i] = context.getParameter(hm.globalNames[i]);
    if (periodic) {
        Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        for (int d = 0; d < 3; ++d) {
            hostBox[d] = a[d];
            hostBox[3 + d] = b[d];
            hostBox[6 + d] = c[d];
        }
        for (int m = 0; m < (int) mods.size(); ++m)
            molinkCheckTriclinic(mods[m].caps, hostBox, m, mods[m].path);
    }
    std::vector<double> energies(mods.size(), 0.0);
    ++evaluation;
    {
        PushContext push(cudaContext);
        checkRt(cudaMemcpyAsync(posDevice, hostPos.data(), hostPos.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
                "upload positions");
        for (int m : order) {  // 依赖图的拓扑序(没有共享缓冲时 = 下标顺序)
            HostModule& hm = mods[m];
            if (hm.observeOnly && !observing)
                continue;
            hm.evaluated = evaluation;
            // 标准缓冲区表(docs/ABI_MODULE_LOADER_DESIGN.md §2.3), 与 CUDA 后端绑定同一组名字; 再加共享缓冲。
            std::vector<molink_buffer_slot> slots(12 + hm.outputs.size() + hm.inputs.size());
            size_t n = 0;
            slots[n++] = {"positions", posDevice, hostPos.size() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (hm.producesForces) {
                const bool fixed = hm.caps.format == MOLINK_FORCE_FIXED64;
                if (fixed)  // 模块往里累加: 每次先清零
                    checkRt(cudaMemsetAsync(hm.forcesDevice, 0, hm.hostForces.size(), stream), "clear fixed-point forces");
                slots[n++] = {hm.caps.forceBuffer(), hm.forcesDevice, hm.hostForces.size(), MOLINK_LOC_DEVICE,
                              fixed ? MOLINK_ACCESS_READWRITE : MOLINK_ACCESS_WRITE};
                if (hm.virialDevice != nullptr)
                    slots[n++] = {"virial", hm.virialDevice, 9 * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
                if (hm.atomEnergiesDevice != nullptr)
                    slots[n++] = {"atom_energies", hm.atomEnergiesDevice, (size_t) numAtoms * sizeof(double), MOLINK_LOC_DEVICE,
                                  MOLINK_ACCESS_WRITE};
                if (hm.paramDerivsDevice != nullptr)
                    slots[n++] = {"parameter_derivatives", hm.paramDerivsDevice, hm.paramDerivs.size() * sizeof(double),
                                  MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
                slots[n++] = {"energy", hm.energyDevice, sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            }
            for (int i : hm.outputs)
                slots[n++] = {sharedNames[i].c_str(), sharedDevice[i], sharedBytes[i], MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            for (int i : hm.inputs)
                slots[n++] = {sharedNames[i].c_str(), sharedDevice[i], sharedBytes[i], MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (!hm.globalValues.empty())
                slots[n++] = {"globals", hm.globalValues.data(), hm.globalValues.size() * sizeof(double), MOLINK_LOC_HOST,
                              MOLINK_ACCESS_READ};
            if (hm.paramsDevice != nullptr)
                slots[n++] = {"particle_params", hm.paramsDevice, hm.hostParams.size() * sizeof(double), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            if (periodic)
                slots[n++] = {"box", hostBox, sizeof(hostBox), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
            if (hm.tablesDevice != nullptr)
                slots[n++] = {"tables", hm.tablesDevice, hm.hostTables.size() * sizeof(double), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            if (!hm.nbCutoff.empty()) {
                buildNeighborPairs(hm, positions);
                checkRt(cudaMemcpyAsync(hm.pairsDevice, hm.hostPairs.data(), hm.hostPairs.size() * sizeof(int),
                                        cudaMemcpyHostToDevice, stream), "upload neighbor_pairs");
                checkRt(cudaMemcpyAsync(hm.countsDevice, hm.hostCounts.data(), hm.hostCounts.size() * sizeof(int),
                                        cudaMemcpyHostToDevice, stream), "upload neighbor_counts");
                slots[n++] = {"neighbor_pairs", hm.pairsDevice, hm.pairsDeviceCapacity * sizeof(int), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
                slots[n++] = {"neighbor_counts", hm.countsDevice, hm.hostCounts.size() * sizeof(int), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            }
            molink_buffer_map map{slots.data(), n};
            check(hm, hm.bindFn(hm.module, &map), "bind_buffers");
            check(hm, hm.enqueueFn(hm.module, (molink_stream) stream, nullptr, 0, nullptr), "enqueue");
            if (hm.producesForces) {
                checkRt(cudaMemcpyAsync(hm.hostForces.data(), hm.forcesDevice, hm.hostForces.size(),
                                        cudaMemcpyDeviceToHost, stream), "download forces");
                checkRt(cudaMemcpyAsync(&energies[m], hm.energyDevice, sizeof(double), cudaMemcpyDeviceToHost, stream),
                        "download energy");
                if (hm.paramDerivsDevice != nullptr)
                    checkRt(cudaMemcpyAsync(hm.paramDerivs.data(), hm.paramDerivsDevice, hm.paramDerivs.size() * sizeof(double),
                                            cudaMemcpyDeviceToHost, stream), "download parameter_derivatives");
            }
            // 宿主的 hostPairs 可能被下一个模块的 buildNeighborPairs 改写: 每个模块的拷贝要在下一个模块之前完成。
            checkRt(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            hm.energy = energies[m];
            const double w = hm.observeOnly ? 0.0
                             : hm.weightParameter.empty() ? hm.weight : hm.weight * context.getParameter(hm.weightParameter);
            energies[m] = w == 0.0 ? 0.0 : w * energies[m];
            if (hm.producesForces && !hm.observeOnly)  // dU/dλ(docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md); 系数为 0 的项不算
                for (const std::string& p : derivatives) {
                    double d = hm.weightParameter == p && hm.weight != 0.0 ? hm.weight * hm.energy : 0.0;
                    for (size_t g = 0; w != 0.0 && g < hm.paramDerivs.size(); ++g)
                        if (hm.globalNames[g] == p)
                            d += w * hm.paramDerivs[g];
                    (*data.energyParameterDerivatives)[p] += d;
                }
            if (includeForces && hm.producesForces && w != 0.0) {
                std::vector<Vec3>& forces = *data.forces;
                for (int i = 0; i < numAtoms; ++i)
                    for (int d = 0; d < 3; ++d)
                        forces[i][d] += w * force(hm, i, d);
            }
        }
    }
    evaluated = true;
    if (observing)
        observedAt = evaluation;
    double energy = 0.0;
    for (double e : energies)
        energy += e;
    return includeEnergy ? energy : 0.0;
}

void HostCalcMOLINKForceKernel::copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle,
                                                        int lastParticle) {
    uploadParameters(force);
}

int HostCalcMOLINKForceKernel::checkModuleStatuses(ContextImpl& context) {
    PushContext push(cudaContext);
    int n = 0;
    std::string problems;
    for (int m = 0; m < (int) mods.size(); ++m)
        if (mods[m].checkStatusFn != nullptr) {
            ++n;
            problems += molinkCallCheckStatus(mods[m].checkStatusFn, mods[m].module, m, mods[m].path);
        }
    if (!problems.empty())
        throw OpenMMException("MOLINKForce: module status check failed:" + problems);
    return n;
}

std::string HostCalcMOLINKForceKernel::getModuleInfo(ContextImpl& context, int m) {
    return molinkModuleInfoJson(mods.at(m).caps, mods[m].path, mods[m].checkStatusFn != nullptr, mods[m].config, mods[m].generation,
                                getModuleState(context, m, false).first);
}

std::pair<std::string, std::string> HostCalcMOLINKForceKernel::getModuleState(ContextImpl& context, int m, bool withData) {
    PushContext push(cudaContext);
    HostModule& hm = mods.at(m);
    checkRt(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    return molinkSaveModuleState(hm.handle, hm.module, withData, m, hm.path, hm.lastErrorFn);
}

void HostCalcMOLINKForceKernel::setModuleState(ContextImpl& context, int m, const std::string& format, const std::string& data) {
    PushContext push(cudaContext);
    HostModule& hm = mods.at(m);
    checkRt(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    molinkLoadModuleState(hm.handle, hm.module, format, data, m, hm.path, hm.lastErrorFn);
    hm.evaluated = 0;
}

std::vector<double> HostCalcMOLINKForceKernel::getModuleQuantity(ContextImpl& context, int m, const std::string& name) {
    if (name == "energies") {
        std::vector<double> e;
        for (const HostModule& hm : mods)
            e.push_back(hm.producesForces && evaluation > 0 && hm.evaluated == evaluation ? hm.energy : std::nan(""));
        return e;
    }
    if (name == "forces") {
        const HostModule& hm = mods.at(m);
        if (!hm.producesForces || hm.evaluated == 0 || hm.evaluated != evaluation)
            throw OpenMMException("MOLINKForce: no forces of module " + std::to_string(m) +
                                  (hm.producesForces ? ": it did not run in the last force evaluation" : ": it gives none"));
        std::vector<double> v(3 * (size_t) numAtoms);
        for (int i = 0; i < numAtoms; ++i)
            for (int d = 0; d < 3; ++d)
                v[3 * (size_t) i + d] = force(hm, i, d);
        return v;
    }
    if (name == "parameter_derivatives") {
        const HostModule& hm = mods.at(m);
        if (hm.paramDerivs.empty() || hm.evaluated == 0 || hm.evaluated != evaluation)
            throw OpenMMException("MOLINKForce: no parameter derivatives of module " + std::to_string(m) +
                                  ": needs addEnergyParameterDerivative of one of its global parameters before the Context, and one "
                                  "force evaluation");
        return hm.paramDerivs;
    }
    if (name == "deviation" || name == "mean_forces") {
        const auto& terms = statistics.at(m);
        if (observedAt == 0 || observedAt != evaluation)
            throw OpenMMException("MOLINKForce: statistics are computed by observe(context); the last force evaluation was not one");
        std::vector<double> mean(3 * (size_t) numAtoms), dev(numAtoms), f(terms.size());
        for (int i = 0; i < numAtoms; ++i) {
            double s2 = 0;
            for (int d = 0; d < 3; ++d) {
                double a = 0;
                for (size_t t = 0; t < terms.size(); ++t) {
                    f[t] = 0;
                    for (int k : terms[t])
                        f[t] += force(mods[k], i, d);
                    a += f[t];
                }
                a /= terms.size();
                mean[3 * (size_t) i + d] = a;
                for (double x : f)
                    s2 += (x - a) * (x - a);
            }
            dev[i] = std::sqrt(s2 / terms.size());
        }
        return name == "deviation" ? dev : mean;
    }
    const bool virial = name == "virial";
    const double* src = virial ? mods.at(m).virialDevice : mods.at(m).atomEnergiesDevice;
    if (src == nullptr || !evaluated)
        throw OpenMMException("MOLINKForce: no " + name + " of module " + std::to_string(m) + ": needs setReport" +
                              (virial ? "Virial" : "AtomEnergies") +
                              "(true) before the Context, a module that gives forces, and one force evaluation");
    std::vector<double> v(virial ? 9 : numAtoms);
    PushContext push(cudaContext);
    checkRt(cudaMemcpy(v.data(), src, v.size() * sizeof(double), cudaMemcpyDeviceToHost), "download module quantity");
    return v;
}
