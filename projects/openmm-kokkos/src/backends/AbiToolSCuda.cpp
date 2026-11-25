/* "abi.tool_s" 的 CUDA 后端: 把 Tool S C ABI 模块(sdk/examples/tool_s, abi.h)挂到 MOLINKForce 下
 * (docs/MERGE_KOKKOS_PLAN.md §3.2 M3)。
 *
 * 模块只认 abi.h 的约定(system 序的 float[3N] 坐标/力、double[3N] 参考位置、double 能量),
 * 不知道 OpenMM 的内部布局。所以每次力评估在 OpenMM 当前 stream 上依次做:
 *   gather   posq(+mixed 的 posqCorrection) 按 atomIndex 排回 system 序 -> 后端自有 float[3N]
 *   enqueue  bind_buffers(每次重绑, 规则 B1) + enqueue, 同一条 stream, 不同步 host
 *   scatter  模块的 float[3N] 力按 2^32 定点原子加进 OpenMM 力缓冲, double 能量加进 energyBuffer
 * ref_positions 直接绑 MOLINKForce 参数数组(OpenMM CudaArray, N x 3 double, system 序)。
 *
 * 在 OpenMM 自己的 context 里执行(2026-11-02, docs/MERGE_KOKKOS_PLAN.md §3.5): gather / scatter 是普通 CUDA kernel,
 * 缓冲是 OpenMM CudaArray, 模块(只用 CUDA runtime、不调 cudaSetDevice)在 OpenMM context 为当前 context 时被调用。
 * 之前 gather / scatter 用 Kokkos(只能跑在 primary context), 每次力评估前后各有约 108 µs GPU 空等(context 切换,
 * DHFR mixed nsys, experiments/2026-11-02_tool_s_nsys)。数值运算与 Kokkos 版逐项相同。
 *
 * 周期体系(2026-11-02): OpenMM 在 reorder 时把分子平移进盒子, 平移量按内部行记在宿主侧
 * posCellOffsets(ComputeContext.h), posq 里存的是平移后的坐标。Tool S 用裸坐标(manifest: pbc 未使用),
 * 所以 gather 先把平移还原, 给模块的坐标与 getState(Positions) 返回的相同:
 *   x = posq (+ posqCorrection) - ox*a - oy*b - oz*c   (运算顺序与上游 CommonUpdateStateDataKernel::getPositions 一致)
 * posCellOffsets 只在宿主侧变(reorder、setPositions 清零、barostat 还原、读 checkpoint), 后两者之一不通知
 * reorder listener, 所以照上游 CommonCalcConstantPotentialForceKernel 的做法: 每次力评估比对宿主副本,
 * 变了才上传(CudaArray::upload, 与上游同一做法)。不做最小镜像: setUsesPeriodicBoundaryConditions(true) 对本后端报错。
 */

#include "backends/MolinkCudaBackend.h"
#include "backends/NeighborPairsCuda.h"
#include "MOLINKForce.h"
#include "molink/abi.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace OpenMM;

namespace {

const int kThreads = 256;

// 内部行 -> system 序: pos[3*sys + d] = posq(row).d (+ posqCorrection(row).d) - 平移(周期体系)。
template <class PosT>
__global__ void gatherKernel(const PosT* __restrict__ posq, const MolinkFloat4* __restrict__ posqCorrection,
                             const int* __restrict__ atomIndex, const mm_int4* __restrict__ cellOffsets,
                             double ax, double ay, double az, double bx, double by, double bz,
                             double cx, double cy, double cz, float* __restrict__ pos, int numAtoms) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        const int sys = atomIndex[row];
        double x = (double) posq[row].x;
        double y = (double) posq[row].y;
        double z = (double) posq[row].z;
        if (posqCorrection != nullptr) {
            x += (double) posqCorrection[row].x;
            y += (double) posqCorrection[row].y;
            z += (double) posqCorrection[row].z;
        }
        if (cellOffsets != nullptr) {
            const mm_int4 o = cellOffsets[row];
            x = x - ax * o.x - bx * o.y - cx * o.z;
            y = y - ay * o.x - by * o.y - cy * o.z;
            z = z - az * o.x - bz * o.y - cz * o.z;
        }
        pos[3 * sys] = (float) x;
        pos[3 * sys + 1] = (float) y;
        pos[3 * sys + 2] = (float) z;
    }
}

// system 序 -> 内部行: 力以 2^32 定点原子加进 SoA 三面; 能量只由第 0 行加一次。
// store = true(异步执行写私有缓冲, docs/MOLINK_ASYNC_EXECUTION_DESIGN.md): 每行只有一个线程写, 直接存, 不需要事先清零;
// 存的值与"原子加到 0 上"逐位相同。
template <class EnergyT>
__global__ void scatterKernel(const int* __restrict__ atomIndex, const float* __restrict__ forces,
                              const double* __restrict__ energy, unsigned long long* __restrict__ forceBuffers,
                              EnergyT* __restrict__ energyBuffer, bool includeForces, bool includeEnergy,
                              int padded, int numAtoms, bool store) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0) {
            if (store)
                energyBuffer[0] = (EnergyT) energy[0];
            else
                atomicAdd(&energyBuffer[0], (EnergyT) energy[0]);
        }
        if (includeForces) {
            const int sys = atomIndex[row];
            const double fx = forces[3 * sys], fy = forces[3 * sys + 1], fz = forces[3 * sys + 2];
            // CUDA 平台力缓冲协议: 定点缩放 2^32, 截断转 long long, SoA 三面(同 OpenMM 自己的写法)。
            const unsigned long long ix = (unsigned long long) (long long) (fx * 0x100000000ull);
            const unsigned long long iy = (unsigned long long) (long long) (fy * 0x100000000ull);
            const unsigned long long iz = (unsigned long long) (long long) (fz * 0x100000000ull);
            if (store) {
                forceBuffers[row] = ix;
                forceBuffers[row + padded] = iy;
                forceBuffers[row + 2 * (long long) padded] = iz;
            }
            else {
                atomicAdd(&forceBuffers[row], ix);
                atomicAdd(&forceBuffers[row + padded], iy);
                atomicAdd(&forceBuffers[row + 2 * (long long) padded], iz);
            }
        }
    }
}

// 多个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3 第 4 条): 每个模块的力分量各自按 2^32 定点截断(与 scatterKernel 同一写法),
// 整数相加后每个分量只做一次原子加。整数加法满足结合律(模 2^64), 所以力缓冲的结果与每个模块单独一个 Force 逐位相同。
// 能量: 第 0 行按模块顺序把各模块能量加进 energyBuffer[0](与分开 Force 时进同一个元素)。
template <class EnergyT>
__global__ void scatterMultiKernel(const int* __restrict__ atomIndex, const float* const* __restrict__ forces,
                                   const double* const* __restrict__ energies, int numModules,
                                   unsigned long long* __restrict__ forceBuffers, EnergyT* __restrict__ energyBuffer,
                                   bool includeForces, bool includeEnergy, int padded, int numAtoms, bool store) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0) {
            if (store) {  // 与"按模块顺序原子加到 0 上"同一串加法
                EnergyT s = 0;
                for (int m = 0; m < numModules; ++m)
                    s += (EnergyT) energies[m][0];
                energyBuffer[0] = s;
            }
            else
                for (int m = 0; m < numModules; ++m)
                    atomicAdd(&energyBuffer[0], (EnergyT) energies[m][0]);
        }
        if (includeForces) {
            const int sys = atomIndex[row];
            unsigned long long sx = 0, sy = 0, sz = 0;
            for (int m = 0; m < numModules; ++m) {
                const float* f = forces[m];
                const double fx = f[3 * sys], fy = f[3 * sys + 1], fz = f[3 * sys + 2];
                sx += (unsigned long long) (long long) (fx * 0x100000000ull);
                sy += (unsigned long long) (long long) (fy * 0x100000000ull);
                sz += (unsigned long long) (long long) (fz * 0x100000000ull);
            }
            if (store) {
                forceBuffers[row] = sx;
                forceBuffers[row + padded] = sy;
                forceBuffers[row + 2 * (long long) padded] = sz;
            }
            else {
                atomicAdd(&forceBuffers[row], sx);
                atomicAdd(&forceBuffers[row + padded], sy);
                atomicAdd(&forceBuffers[row + 2 * (long long) padded], sz);
            }
        }
    }
}

// JSON 字符串字面量(名字里的引号、反斜杠、控制字符转义)。
std::string jsonString(const std::string& v) {
    std::string out = "\"";
    for (char ch : v) {
        if (ch == '"' || ch == '\\')
            out += '\\', out += ch;
        else if ((unsigned char) ch < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char) ch);
            out += buf;
        }
        else
            out += ch;
    }
    return out + "\"";
}


void checkLaunch(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw OpenMMException(std::string("MOLINKForce: tool_s ") + what + ": " + cudaGetErrorString(e));
}

class AbiToolSCudaBackend : public MolinkCudaBackend {
public:
    // genericModule = true: "abi.module"(实验, §3.9), 通用缓冲区名 + manifest 透传 + host globals; 否则 "abi.tool_s"。
    explicit AbiToolSCudaBackend(bool genericModule) : generic(genericModule), name(genericModule ? "abi.module" : "abi.tool_s") {
    }

    ~AbiToolSCudaBackend() override {
        // 公共层保证此时 OpenMM context 是当前 context(模块的设备内存属于它)。析构不抛异常。后建的先销毁。
        for (auto it = mods.rbegin(); it != mods.rend(); ++it) {
            if (it->module != nullptr && it->destroyFn != nullptr)
                it->destroyFn(it->module);
            if (it->handle != nullptr)
                dlclose(it->handle);
        }
    }

    bool usesOpenMMContext() const override {
        return true;
    }

    bool supportsScatterTarget() const override {
        return true;
    }

    void initializeInContext(CudaContext& cu, const MOLINKForce& force, const System& system) override {
        if (force.usesPeriodicBoundaryConditions())
            throw OpenMMException("MOLINKForce: backend '" + name + "' has no minimum-image mode (" +
                                  (generic ? "C ABI modules get" : "Tool S uses") +
                                  " unwrapped coordinates); do not call setUsesPeriodicBoundaryConditions(true)");
        // 每个模块各自装载、create(docs/MULTI_MODULE_FORCE_DESIGN.md §3.1: 模块各拿自己的 create JSON)。Tool S 只有模块 0。
        const int numModules = generic ? force.getNumModules() : 1;
        mods.resize(numModules);
        for (int m = 0; m < numModules; ++m)
            loadModule(force, system, m);
        numAtoms = system.getNumParticles();
        if (generic)  // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md): 须在 OpenMM 的 NonbondedUtilities::initialize 之前注册, 这里赶得上
            neighbors.initialize(cu, force, system);
        unwrap = system.usesPeriodicBoundaryConditions();
    }

    // 手写顺序: gather -> module(全部模块, 按模块下标) -> scatter。
    void launch(const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) override {
        for (int task = 0; task < 3; ++task)
            launchTask(task, exec, b, includeForces, includeEnergy);
    }

    // 任务下标对应 MOLINKForce.cpp 后端表: 0 gather, 1 module, 2 scatter。exec 为 nullptr(OpenMM context 后端)。
    void launchTask(int task, const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces,
                    bool includeEnergy) override {
        CudaContext& cu = b.cu;
        ensureBuffers(cu);
        if (task == 0) {
            if (unwrap)
                syncCellOffsets(cu);
            if (cu.getUseDoublePrecision())
                gather<MolinkDouble4>(cu, b.stream);
            else
                gather<MolinkFloat4>(cu, b.stream);
        }
        else if (task == 1)
            enqueueModules(b);
        else if (task == 2) {
            if (cu.getEnergyBuffer().getElementSize() == (int) sizeof(double))
                scatter<double>(cu, b, includeForces, includeEnergy);
            else
                scatter<float>(cu, b, includeForces, includeEnergy);
        }
        else
            throw OpenMMException("MOLINKForce: backend '" + name + "' has no task " + std::to_string(task));
    }

private:
    // 一个装载的模块: 库句柄、函数、实例, 以及它自己的力与能量缓冲(模块写满, scatter 读)。
    struct Loaded {
        std::string path;
        std::string manifest;  // create 时交给模块; 保留到析构
        void* handle = nullptr;
        molink_module* module = nullptr;
        molink_status (*destroyFn)(molink_module*) = nullptr;
        molink_status (*bindFn)(molink_module*, const molink_buffer_map*) = nullptr;
        molink_status (*enqueueFn)(molink_module*, molink_stream, const molink_event*, size_t, molink_event*) = nullptr;
        const char* (*lastErrorFn)(const molink_module*) = nullptr;
        int numLists = 0;  // 本模块声明的邻居表数
        CudaArray forces, energy;
    };

    // 模块下标(报错用): 只有一个模块时不写, 与以前的报错文字相同。
    std::string moduleLabel(int m) const {
        return mods.size() > 1 ? " module " + std::to_string(m) : std::string();
    }

    void loadModule(const MOLINKForce& force, const System& system, int m) {
        Loaded& L = mods[m];
        L.path = force.getModuleLibrary(m);
        if (L.path.empty())
            throw OpenMMException("MOLINKForce: backend '" + name + "' needs setModuleLibrary(<path to " +
                                  (generic ? "the module .so" : "libmolink_tool_s_cuda.so") + ">)");
        // RTLD_LOCAL: CPU / CUDA 两个变体导出同名符号, 不进全局符号表。同一个库装两次得到同一个句柄(引用计数), 各自 dlclose。
        L.handle = dlopen(L.path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (L.handle == nullptr)
            throw OpenMMException(std::string("MOLINKForce: cannot load module: ") + dlerror());
        auto createFn = sym<molink_status (*)(const molink_manifest_desc*, molink_module**)>(L.handle, "molink_module_create");
        L.destroyFn = sym<decltype(L.destroyFn)>(L.handle, "molink_module_destroy");
        auto selectFn = sym<molink_status (*)(molink_module*, const char*)>(L.handle, "molink_module_select_variant");
        L.bindFn = sym<decltype(L.bindFn)>(L.handle, "molink_module_bind_buffers");
        L.enqueueFn = sym<decltype(L.enqueueFn)>(L.handle, "molink_module_enqueue");
        L.lastErrorFn = sym<decltype(L.lastErrorFn)>(L.handle, "molink_module_last_error");
        // Tool S 不读 manifest; "abi.module" 交给模块 §2.4 的 create JSON(实例配置 + 参数名 + 原子数), 每个模块只含自己的。
        L.manifest = generic ? molinkModuleCreateJson(force, system, m) : std::string();
        L.numLists = generic ? force.getNumNeighborLists(m) : 0;
        molink_manifest_desc desc{};
        desc.manifest_json = L.manifest.c_str();
        desc.manifest_len = L.manifest.size();
        desc.variant_id = "native_cuda";
        desc.abi_version = MOLINK_ABI_VERSION;
        if (createFn(&desc, &L.module) != MOLINK_OK || L.module == nullptr) {
            L.module = nullptr;
            // create 失败时没有模块句柄, last_error 用不了; 模块可另导出可选符号 molink_module_create_error()
            // (返回本线程上次 create 失败的原因, 没有为 NULL; docs/ABI_MODULE_LOADER_DESIGN.md §2.5), 有就附上。
            // 必须紧接着这次 create 读: 下一个模块的 create 会清掉它(docs/MULTI_MODULE_FORCE_DESIGN.md §6)。
            std::string reason;
            auto createErrorFn = reinterpret_cast<const char* (*)()>(dlsym(L.handle, "molink_module_create_error"));
            if (createErrorFn != nullptr && createErrorFn() != nullptr)
                reason = std::string(": ") + createErrorFn();
            throw OpenMMException("MOLINKForce: molink_module_create failed for " + L.path + moduleLabel(m) + reason);
        }
        check(m, selectFn(L.module, "native_cuda"), "select_variant(native_cuda)");
    }

    // 缓冲在第一次力评估时分配(此时 OpenMM context 是当前 context, CudaArray 属于它)。
    void ensureBuffers(CudaContext& cu) {
        if (pos.isInitialized())
            return;
        pos.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSPos");
        for (Loaded& L : mods) {
            L.forces.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSForces");
            L.energy.initialize<double>(cu, 1, "molinkToolSEnergy");
        }
        if (mods.size() > 1) {
            std::vector<unsigned long long> f, e;
            for (Loaded& L : mods) {
                f.push_back((unsigned long long) (size_t) molinkDevPtr(L.forces));
                e.push_back((unsigned long long) (size_t) molinkDevPtr(L.energy));
            }
            forcePtrs.initialize<unsigned long long>(cu, f.size(), "molinkModuleForcePtrs");
            energyPtrs.initialize<unsigned long long>(cu, e.size(), "molinkModuleEnergyPtrs");
            forcePtrs.upload(f);
            energyPtrs.upload(e);
        }
        if (unwrap) {
            hostCellOffsets.assign(cu.getPosCellOffsets().size(), mm_int4(0, 0, 0, 0));
            cellOffsets.initialize<mm_int4>(cu, hostCellOffsets.size(), "molinkToolSCellOffsets");
            cellOffsets.upload(hostCellOffsets);
        }
    }

    void enqueueModules(const MolinkCudaBindings& b) {
        if (!generic) {
            Loaded& L = mods[0];
            molink_buffer_slot slots[4] = {
                {"positions", molinkDevPtr(pos), (size_t) pos.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ},
                {"ref_positions", molinkDevPtr(b.params), (size_t) b.params.getSize() * sizeof(double),
                 MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ},
                {"forces_s", molinkDevPtr(L.forces), (size_t) L.forces.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
                {"energy_s", molinkDevPtr(L.energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
            };
            molink_buffer_map map{slots, 4};
            check(0, L.bindFn(L.module, &map), "bind_buffers");
            check(0, L.enqueueFn(L.module, (molink_stream) b.stream, nullptr, 0, nullptr), "enqueue");
            return;
        }
        if (b.layout == nullptr || (int) b.layout->numParams.size() != (int) mods.size())
            throw OpenMMException("MOLINKForce: abi.module: module layout missing or inconsistent (internal error)");
        const MolinkModuleLayout& lay = *b.layout;
        if (unwrap) {
            Vec3 va, vb, vc;
            b.cu.getPeriodicBoxVectors(va, vb, vc);
            for (int d = 0; d < 3; ++d) {
                hostBox[d] = va[d];
                hostBox[3 + d] = vb[d];
                hostBox[6 + d] = vc[d];
            }
        }
        // 每次都从 OpenMM 当前的邻居表转换(不缓存, 设计稿 §2.2), 整个 Force 一次, 排在模块之前、同一条 stream。
        if (neighbors.active())
            neighbors.build(b.cu, b.stream);
        for (int m = 0; m < (int) mods.size(); ++m) {
            Loaded& L = mods[m];
            // 标准缓冲区表(docs/ABI_MODULE_LOADER_DESIGN.md §2.3): positions / forces / energy 总是绑定;
            // globals(host, 本次力评估时的 Context 参数值)、particle_params(device, N x P, system 序)、
            // box(host, 当前盒矢量 a, b, c)、tables(device, 本模块的表首尾相接, §2.9)、邻居表按模块的声明绑定。
            // 多模块时 positions 共用一份, 其余是本模块自己那一段(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3)。
            molink_buffer_slot slots[9];
            size_t n = 0;
            slots[n++] = {"positions", molinkDevPtr(pos), (size_t) pos.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            slots[n++] = {"forces", molinkDevPtr(L.forces), (size_t) L.forces.getSize() * sizeof(float), MOLINK_LOC_DEVICE,
                          MOLINK_ACCESS_WRITE};
            slots[n++] = {"energy", molinkDevPtr(L.energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            if (lay.numGlobals[m] > 0)
                slots[n++] = {"globals", (void*) (b.globals + lay.globalOffset[m]), (size_t) lay.numGlobals[m] * sizeof(double),
                              MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
            if (lay.numParams[m] > 0)
                slots[n++] = {"particle_params", (void*) ((double*) molinkDevPtr(b.params) + lay.paramOffset[m]),
                              (size_t) numAtoms * lay.numParams[m] * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (unwrap)
                slots[n++] = {"box", hostBox, sizeof(hostBox), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
            if (lay.numTableValues[m] > 0)
                slots[n++] = {"tables", (void*) ((double*) molinkDevPtr(b.tables) + lay.tableOffset[m]),
                              lay.numTableValues[m] * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (L.numLists > 0) {
                slots[n++] = {"neighbor_pairs", neighbors.pairsPointer(), neighbors.pairsBytes(), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
                slots[n++] = {"neighbor_counts", neighbors.countsPointer(m), neighbors.countsBytes(m), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            }
            molink_buffer_map map{slots, n};
            check(m, L.bindFn(L.module, &map), "bind_buffers");
            check(m, L.enqueueFn(L.module, (molink_stream) b.stream, nullptr, 0, nullptr), "enqueue");
        }
    }

    template <class F>
    static F sym(void* handle, const char* name) {
        void* p = dlsym(handle, name);
        if (p == nullptr)
            throw OpenMMException(std::string("MOLINKForce: module lacks symbol ") + name);
        return reinterpret_cast<F>(p);
    }

    void check(int m, molink_status s, const char* what) {
        if (s != MOLINK_OK)
            throw OpenMMException("MOLINKForce: " + name + moduleLabel(m) + " " + what + " failed (status " +
                                  std::to_string((int) s) + "): " + mods[m].lastErrorFn(mods[m].module));
    }

    // 宿主侧 posCellOffsets 与上次上传的副本不同才上传。
    void syncCellOffsets(CudaContext& cu) {
        const std::vector<mm_int4>& current = cu.getPosCellOffsets();
        bool changed = current.size() != hostCellOffsets.size();
        for (int i = 0; !changed && i < numAtoms; ++i)
            changed = current[i].x != hostCellOffsets[i].x || current[i].y != hostCellOffsets[i].y ||
                      current[i].z != hostCellOffsets[i].z;
        if (!changed)
            return;
        hostCellOffsets = current;
        cellOffsets.upload(hostCellOffsets);
    }

    int blocks() const {
        return (numAtoms + kThreads - 1) / kThreads;
    }

    template <class PosT>
    void gather(CudaContext& cu, cudaStream_t stream) {
        const MolinkFloat4* correction =
            cu.getUseMixedPrecision() ? (const MolinkFloat4*) molinkDevPtr(cu.getPosqCorrection()) : nullptr;
        double a[3] = {0, 0, 0}, bv[3] = {0, 0, 0}, c[3] = {0, 0, 0};
        if (unwrap) {
            // 与 getPositions 同一来源的盒矢量(CudaContext 宿主侧 double)。
            Vec3 va, vb, vc;
            cu.getPeriodicBoxVectors(va, vb, vc);
            for (int d = 0; d < 3; ++d) {
                a[d] = va[d];
                bv[d] = vb[d];
                c[d] = vc[d];
            }
        }
        gatherKernel<PosT><<<blocks(), kThreads, 0, stream>>>(
            (const PosT*) molinkDevPtr(cu.getPosq()), correction, (const int*) molinkDevPtr(cu.getAtomIndexArray()),
            unwrap ? (const mm_int4*) molinkDevPtr(cellOffsets) : nullptr,
            a[0], a[1], a[2], bv[0], bv[1], bv[2], c[0], c[1], c[2], (float*) molinkDevPtr(pos), numAtoms);
        checkLaunch("gather");
    }

    // 目标缓冲: 默认 OpenMM 的力缓冲 / energyBuffer; 异步执行时是公共层的私有缓冲(同布局, docs/MOLINK_ASYNC_EXECUTION_DESIGN.md)。
    template <class EnergyT>
    void scatter(CudaContext& cu, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) {
        unsigned long long* forceOut =
            b.forceTarget != nullptr ? b.forceTarget : (unsigned long long*) molinkDevPtr(cu.getLongForceBuffer());
        EnergyT* energyOut = b.energyTarget != nullptr ? (EnergyT*) b.energyTarget : (EnergyT*) molinkDevPtr(cu.getEnergyBuffer());
        if (mods.size() == 1)  // 只有一个模块: 与以前同一个 kernel
            scatterKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const float*) molinkDevPtr(mods[0].forces),
                (const double*) molinkDevPtr(mods[0].energy), forceOut, energyOut, includeForces, includeEnergy,
                cu.getPaddedNumAtoms(), numAtoms, b.forceTarget != nullptr);
        else
            scatterMultiKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const float* const*) molinkDevPtr(forcePtrs),
                (const double* const*) molinkDevPtr(energyPtrs), (int) mods.size(), forceOut, energyOut,
                includeForces, includeEnergy, cu.getPaddedNumAtoms(), numAtoms, b.forceTarget != nullptr);
        checkLaunch("scatter");
    }

    const bool generic;
    const std::string name;
    double hostBox[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // "box" 槽: 每次 enqueue 前填当前盒矢量
    std::vector<Loaded> mods;
    int numAtoms = 0;
    bool unwrap = false;  // System 是周期体系: gather 还原 posCellOffsets 的平移
    CudaArray pos, cellOffsets;
    CudaArray forcePtrs, energyPtrs;  // 多模块时: 各模块力 / 能量缓冲的设备指针(scatterMultiKernel 读)
    MolinkNeighborPairs neighbors;  // 只有 "abi.module" 且声明了邻居表时 active
    std::vector<mm_int4> hostCellOffsets;  // 上次上传的内容
};

} // namespace

// 各模块在公共层共享数组里的布局(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3)。模块 0 在最前, 块大小沿用以前的公式。
MolinkModuleLayout OpenMM::molinkModuleLayout(const MOLINKForce& force, int numAtoms) {
    MolinkModuleLayout lay;
    size_t params = 0, tables = 0;
    int globals = 0;
    for (int m = 0; m < force.getNumModules(); ++m) {
        const int p = force.getNumPerParticleParameters(m);
        lay.numParams.push_back(p);
        lay.paramOffset.push_back(params);
        params += m == 0 ? (size_t) std::max(p, 1) * std::max(numAtoms, 1) : (size_t) p * numAtoms;
        size_t t = 0;
        for (int k = 0; k < force.getNumTables(m); ++k) {
            size_t size = 1;
            for (int n : force.getTableShape(k, m))
                size *= (size_t) n;
            t += size;
        }
        lay.numTableValues.push_back(t);
        lay.tableOffset.push_back(tables);
        tables += t;
        lay.numGlobals.push_back(force.getNumGlobalParameters(m));
        lay.globalOffset.push_back(globals);
        globals += force.getNumGlobalParameters(m);
    }
    lay.totalParams = params;
    lay.totalTables = tables;
    return lay;
}

// "abi.module" 在 create 时交给模块的 JSON(docs/ABI_MODULE_LOADER_DESIGN.md §2.4)。config 原样嵌入, runtime 不解析。
// 多模块时每个模块只拿到自己的 globals / per_particle / tables / neighbor_lists / config(docs/MULTI_MODULE_FORCE_DESIGN.md §3.1)。
std::string OpenMM::molinkModuleCreateJson(const MOLINKForce& force, const System& system, int module) {
    std::string globals, perParticle;
    for (int i = 0; i < force.getNumGlobalParameters(module); ++i)
        globals += (i ? ", " : "") + jsonString(force.getGlobalParameterName(i, module));
    for (int i = 0; i < force.getNumPerParticleParameters(module); ++i)
        perParticle += (i ? ", " : "") + jsonString(force.getPerParticleParameterName(i, module));
    // 表(§2.9): 名字、形状、在本模块 "tables" 缓冲里的起点(以 double 计)。
    std::string tables;
    size_t offset = 0;
    for (int t = 0; t < force.getNumTables(module); ++t) {
        std::string shape;
        size_t size = 1;
        for (int n : force.getTableShape(t, module)) {
            shape += (shape.empty() ? "" : ", ") + std::to_string(n);
            size *= (size_t) n;
        }
        tables += (t ? ", " : "") + std::string("{\"name\": ") + jsonString(force.getTableName(t, module)) + ", \"shape\": [" +
                  shape + "], \"offset\": " + std::to_string(offset) + "}";
        offset += size;
    }
    // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md §2.3): 名字、两组大小、本模块声明的 d_max; 对在缓冲里的位置每次经 neighbor_counts 给出。
    std::string lists;
    for (int l = 0; l < force.getNumNeighborLists(module); ++l) {
        char dmax[32];
        std::snprintf(dmax, sizeof(dmax), "%.17g", force.getNeighborListCutoff(l, module));
        lists += (l ? ", " : "") + std::string("{\"name\": ") + jsonString(force.getNeighborListName(l, module)) +
                 ", \"n_a\": " + std::to_string(force.getNeighborListGroupA(l, module).size()) +
                 ", \"n_b\": " + std::to_string(force.getNeighborListGroupB(l, module).size()) + ", \"d_max\": " + dmax + "}";
    }
    const std::string& config = force.getModuleConfig(module);
    return "{\"molink_abi_module\": 1, \"n_atoms\": " + std::to_string(system.getNumParticles()) +
           ", \"periodic\": " + (system.usesPeriodicBoundaryConditions() ? "true" : "false") +
           ", \"globals\": [" + globals + "], \"per_particle\": [" + perParticle + "], \"tables\": [" + tables +
           "], \"neighbor_lists\": [" + lists + "], \"config\": " + (config.empty() ? std::string("{}") : config) + "}";
}

std::unique_ptr<MolinkCudaBackend> OpenMM::createAbiToolSCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new AbiToolSCudaBackend(false));
}

std::unique_ptr<MolinkCudaBackend> OpenMM::createAbiModuleCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new AbiToolSCudaBackend(true));
}
