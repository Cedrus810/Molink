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
template <class EnergyT>
__global__ void scatterKernel(const int* __restrict__ atomIndex, const float* __restrict__ forces,
                              const double* __restrict__ energy, unsigned long long* __restrict__ forceBuffers,
                              EnergyT* __restrict__ energyBuffer, bool includeForces, bool includeEnergy,
                              int padded, int numAtoms) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0)
            atomicAdd(&energyBuffer[0], (EnergyT) energy[0]);
        if (includeForces) {
            const int sys = atomIndex[row];
            const double fx = forces[3 * sys], fy = forces[3 * sys + 1], fz = forces[3 * sys + 2];
            // CUDA 平台力缓冲协议: 定点缩放 2^32, 截断转 long long, SoA 三面(同 OpenMM 自己的写法)。
            atomicAdd(&forceBuffers[row], (unsigned long long) (long long) (fx * 0x100000000ull));
            atomicAdd(&forceBuffers[row + padded], (unsigned long long) (long long) (fy * 0x100000000ull));
            atomicAdd(&forceBuffers[row + 2 * (long long) padded], (unsigned long long) (long long) (fz * 0x100000000ull));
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
        // 公共层保证此时 OpenMM context 是当前 context(模块的设备内存属于它)。析构不抛异常。
        if (module != nullptr && destroyFn != nullptr)
            destroyFn(module);
        if (handle != nullptr)
            dlclose(handle);
    }

    bool usesOpenMMContext() const override {
        return true;
    }

    void initializeInContext(CudaContext& cu, const MOLINKForce& force, const System& system) override {
        if (force.usesPeriodicBoundaryConditions())
            throw OpenMMException("MOLINKForce: backend '" + name + "' has no minimum-image mode (" +
                                  (generic ? "C ABI modules get" : "Tool S uses") +
                                  " unwrapped coordinates); do not call setUsesPeriodicBoundaryConditions(true)");
        const std::string& path = force.getModuleLibrary();
        if (path.empty())
            throw OpenMMException("MOLINKForce: backend '" + name + "' needs setModuleLibrary(<path to " +
                                  (generic ? "the module .so" : "libmolink_tool_s_cuda.so") + ">)");
        // RTLD_LOCAL: CPU / CUDA 两个变体导出同名符号, 不进全局符号表。
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr)
            throw OpenMMException(std::string("MOLINKForce: cannot load module: ") + dlerror());
        createFn = sym<decltype(createFn)>("molink_module_create");
        destroyFn = sym<decltype(destroyFn)>("molink_module_destroy");
        selectFn = sym<decltype(selectFn)>("molink_module_select_variant");
        bindFn = sym<decltype(bindFn)>("molink_module_bind_buffers");
        enqueueFn = sym<decltype(enqueueFn)>("molink_module_enqueue");
        lastErrorFn = sym<decltype(lastErrorFn)>("molink_module_last_error");

        // Tool S 不读 manifest; "abi.module" 交给模块 §2.4 的 create JSON(实例配置 + 参数名 + 原子数)。
        manifest = generic ? molinkModuleCreateJson(force, system) : std::string();
        molink_manifest_desc desc{};
        desc.manifest_json = manifest.c_str();
        desc.manifest_len = manifest.size();
        desc.variant_id = "native_cuda";
        desc.abi_version = MOLINK_ABI_VERSION;
        if (createFn(&desc, &module) != MOLINK_OK || module == nullptr) {
            module = nullptr;
            // create 失败时没有模块句柄, last_error 用不了; 模块可另导出可选符号 molink_module_create_error()
            // (返回本线程上次 create 失败的原因, 没有为 NULL; docs/ABI_MODULE_LOADER_DESIGN.md §2.5), 有就附上。
            std::string reason;
            auto createErrorFn = reinterpret_cast<const char* (*)()>(dlsym(handle, "molink_module_create_error"));
            if (createErrorFn != nullptr && createErrorFn() != nullptr)
                reason = std::string(": ") + createErrorFn();
            throw OpenMMException("MOLINKForce: molink_module_create failed for " + path + reason);
        }
        check(selectFn(module, "native_cuda"), "select_variant(native_cuda)");
        numAtoms = system.getNumParticles();
        if (generic)  // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md): 须在 OpenMM 的 NonbondedUtilities::initialize 之前注册, 这里赶得上
            neighbors.initialize(cu, force, system);
        unwrap = system.usesPeriodicBoundaryConditions();
    }

    // 手写顺序: gather -> module -> scatter。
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
            enqueueModule(b);
        else if (task == 2) {
            if (cu.getEnergyBuffer().getElementSize() == (int) sizeof(double))
                scatter<double>(cu, b.stream, includeForces, includeEnergy);
            else
                scatter<float>(cu, b.stream, includeForces, includeEnergy);
        }
        else
            throw OpenMMException("MOLINKForce: backend '" + name + "' has no task " + std::to_string(task));
    }

private:
    // 缓冲在第一次力评估时分配(此时 OpenMM context 是当前 context, CudaArray 属于它)。
    void ensureBuffers(CudaContext& cu) {
        if (pos.isInitialized())
            return;
        pos.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSPos");
        forces.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSForces");
        energy.initialize<double>(cu, 1, "molinkToolSEnergy");
        if (unwrap) {
            hostCellOffsets.assign(cu.getPosCellOffsets().size(), mm_int4(0, 0, 0, 0));
            cellOffsets.initialize<mm_int4>(cu, hostCellOffsets.size(), "molinkToolSCellOffsets");
            cellOffsets.upload(hostCellOffsets);
        }
    }

    void enqueueModule(const MolinkCudaBindings& b) {
        if (generic) {
            // 标准缓冲区表(docs/ABI_MODULE_LOADER_DESIGN.md §2.3): positions / forces / energy 总是绑定;
            // globals(host, 本次力评估时的 Context 参数值)、particle_params(device, N x P, system 序)、
            // box(host, 当前盒矢量 a, b, c)、tables(device, 全部表首尾相接, §2.9)按实例绑定。
            molink_buffer_slot slots[9];
            size_t n = 0;
            slots[n++] = {"positions", molinkDevPtr(pos), (size_t) pos.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            slots[n++] = {"forces", molinkDevPtr(forces), (size_t) forces.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            slots[n++] = {"energy", molinkDevPtr(energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            if (b.numGlobals > 0)
                slots[n++] = {"globals", (void*) b.globals, (size_t) b.numGlobals * sizeof(double), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
            if (b.numParams > 0)
                slots[n++] = {"particle_params", molinkDevPtr(b.params), (size_t) numAtoms * b.numParams * sizeof(double),
                              MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (unwrap) {
                Vec3 va, vb, vc;
                b.cu.getPeriodicBoxVectors(va, vb, vc);
                for (int d = 0; d < 3; ++d) {
                    hostBox[d] = va[d];
                    hostBox[3 + d] = vb[d];
                    hostBox[6 + d] = vc[d];
                }
                slots[n++] = {"box", hostBox, sizeof(hostBox), MOLINK_LOC_HOST, MOLINK_ACCESS_READ};
            }
            if (b.numTableValues > 0)
                slots[n++] = {"tables", molinkDevPtr(b.tables), b.numTableValues * sizeof(double), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            if (neighbors.active()) {
                // 每次都从 OpenMM 当前的邻居表转换(不缓存, 设计稿 §2.2), 排在模块之前、同一条 stream。
                neighbors.build(b.cu, b.stream);
                slots[n++] = {"neighbor_pairs", neighbors.pairsPointer(), neighbors.pairsBytes(), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
                slots[n++] = {"neighbor_counts", neighbors.countsPointer(), neighbors.countsBytes(), MOLINK_LOC_DEVICE,
                              MOLINK_ACCESS_READ};
            }
            molink_buffer_map map{slots, n};
            check(bindFn(module, &map), "bind_buffers");
            check(enqueueFn(module, (molink_stream) b.stream, nullptr, 0, nullptr), "enqueue");
            return;
        }
        molink_buffer_slot slots[4] = {
            {"positions", molinkDevPtr(pos), (size_t) pos.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ},
            {"ref_positions", molinkDevPtr(b.params), (size_t) b.params.getSize() * sizeof(double),
             MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ},
            {"forces_s", molinkDevPtr(forces), (size_t) forces.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
            {"energy_s", molinkDevPtr(energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
        };
        molink_buffer_map map{slots, 4};
        check(bindFn(module, &map), "bind_buffers");
        check(enqueueFn(module, (molink_stream) b.stream, nullptr, 0, nullptr), "enqueue");
    }

    template <class F>
    F sym(const char* name) {
        void* p = dlsym(handle, name);
        if (p == nullptr)
            throw OpenMMException(std::string("MOLINKForce: module lacks symbol ") + name);
        return reinterpret_cast<F>(p);
    }

    void check(molink_status s, const char* what) {
        if (s != MOLINK_OK)
            throw OpenMMException("MOLINKForce: " + name + " " + what + " failed (status " +
                                  std::to_string((int) s) + "): " + lastErrorFn(module));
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

    template <class EnergyT>
    void scatter(CudaContext& cu, cudaStream_t stream, bool includeForces, bool includeEnergy) {
        scatterKernel<EnergyT><<<blocks(), kThreads, 0, stream>>>(
            (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const float*) molinkDevPtr(forces),
            (const double*) molinkDevPtr(energy), (unsigned long long*) molinkDevPtr(cu.getLongForceBuffer()),
            (EnergyT*) molinkDevPtr(cu.getEnergyBuffer()), includeForces, includeEnergy, cu.getPaddedNumAtoms(),
            numAtoms);
        checkLaunch("scatter");
    }

    const bool generic;
    const std::string name;
    std::string manifest;  // create 时交给模块; 保留到析构
    double hostBox[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // "box" 槽: 每次 enqueue 前填当前盒矢量
    void* handle = nullptr;
    molink_module* module = nullptr;
    molink_status (*createFn)(const molink_manifest_desc*, molink_module**) = nullptr;
    molink_status (*destroyFn)(molink_module*) = nullptr;
    molink_status (*selectFn)(molink_module*, const char*) = nullptr;
    molink_status (*bindFn)(molink_module*, const molink_buffer_map*) = nullptr;
    molink_status (*enqueueFn)(molink_module*, molink_stream, const molink_event*, size_t, molink_event*) = nullptr;
    const char* (*lastErrorFn)(const molink_module*) = nullptr;
    int numAtoms = 0;
    bool unwrap = false;  // System 是周期体系: gather 还原 posCellOffsets 的平移
    CudaArray pos, forces, energy, cellOffsets;
    MolinkNeighborPairs neighbors;  // 只有 "abi.module" 且声明了邻居表时 active
    std::vector<mm_int4> hostCellOffsets;  // 上次上传的内容
};

} // namespace

// "abi.module" 在 create 时交给模块的 JSON(docs/ABI_MODULE_LOADER_DESIGN.md §2.4)。config 原样嵌入, runtime 不解析。
std::string OpenMM::molinkModuleCreateJson(const MOLINKForce& force, const System& system) {
    std::string globals, perParticle;
    for (int i = 0; i < force.getNumGlobalParameters(); ++i)
        globals += (i ? ", " : "") + jsonString(force.getGlobalParameterName(i));
    for (int i = 0; i < force.getNumPerParticleParameters(); ++i)
        perParticle += (i ? ", " : "") + jsonString(force.getPerParticleParameterName(i));
    // 表(§2.9): 名字、形状、在 "tables" 缓冲里的起点(以 double 计)。
    std::string tables;
    size_t offset = 0;
    for (int t = 0; t < force.getNumTables(); ++t) {
        std::string shape;
        size_t size = 1;
        for (int n : force.getTableShape(t)) {
            shape += (shape.empty() ? "" : ", ") + std::to_string(n);
            size *= (size_t) n;
        }
        tables += (t ? ", " : "") + std::string("{\"name\": ") + jsonString(force.getTableName(t)) + ", \"shape\": [" +
                  shape + "], \"offset\": " + std::to_string(offset) + "}";
        offset += size;
    }
    // 邻居表(docs/NEIGHBOR_LIST_DESIGN.md §2.3): 名字、两组大小、d_max; 对在缓冲里的位置每次经 neighbor_counts 给出。
    std::string lists;
    for (int l = 0; l < force.getNumNeighborLists(); ++l) {
        char dmax[32];
        std::snprintf(dmax, sizeof(dmax), "%.17g", force.getNeighborListCutoff(l));
        lists += (l ? ", " : "") + std::string("{\"name\": ") + jsonString(force.getNeighborListName(l)) +
                 ", \"n_a\": " + std::to_string(force.getNeighborListGroupA(l).size()) +
                 ", \"n_b\": " + std::to_string(force.getNeighborListGroupB(l).size()) + ", \"d_max\": " + dmax + "}";
    }
    const std::string& config = force.getModuleConfig();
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
