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

#include "backends/ModuleTimer.h"
#include "backends/MolinkCudaBackend.h"
#include "backends/NeighborPairsCuda.h"
#include "MOLINKForce.h"
#include "molink/abi.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <dlfcn.h>
#include <string>
#include <utility>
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

// 有模块用 forces_f64 / forces_fixed64 时(ABI v1, abi.h 的 force_formats): 同 scatterMultiKernel, 但每个模块按自己的格式读。
// 定点力已是 2^32 缩放的 long long(system 序、三面、stride 行), 直接整数相加, 没有舍入。全是 float32 时不走这里。
template <class EnergyT>
__global__ void scatterTypedKernel(const int* __restrict__ atomIndex, const void* const* __restrict__ forces,
                                   const int* __restrict__ formats, int stride, const double* const* __restrict__ energies,
                                   int numModules, unsigned long long* __restrict__ forceBuffers,
                                   EnergyT* __restrict__ energyBuffer, bool includeForces, bool includeEnergy, int padded,
                                   int numAtoms, bool store) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0) {
            if (store) {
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
            for (int d = 0; d < 3; ++d) {
                unsigned long long sum = 0;
                for (int m = 0; m < numModules; ++m) {
                    if (formats[m] == MOLINK_FORCE_FIXED64)
                        sum += ((const unsigned long long*) forces[m])[sys + d * (long long) stride];
                    else {
                        const double f = formats[m] == MOLINK_FORCE_F64 ? ((const double*) forces[m])[3 * sys + d]
                                                                        : (double) ((const float*) forces[m])[3 * sys + d];
                        sum += (unsigned long long) (long long) (f * 0x100000000ull);
                    }
                }
                if (store)
                    forceBuffers[row + d * (long long) padded] = sum;
                else
                    atomicAdd(&forceBuffers[row + d * (long long) padded], sum);
            }
        }
    }
}

// 有模块权重时(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md): 同 scatterTypedKernel, 每个模块的贡献先乘权重再定点截断。
// 权重 1 的模块与不带权重的 kernel 逐位相同; 权重 0 的模块不读(它的 NaN 不会传进合力)。
template <class EnergyT>
__global__ void scatterWeightedKernel(const int* __restrict__ atomIndex, const void* const* __restrict__ forces,
                                      const int* __restrict__ formats, int stride, const double* const* __restrict__ energies,
                                      const double* __restrict__ weights, int numModules,
                                      unsigned long long* __restrict__ forceBuffers, EnergyT* __restrict__ energyBuffer,
                                      bool includeForces, bool includeEnergy, int padded, int numAtoms, bool store) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        if (includeEnergy && row == 0) {
            EnergyT s = 0;
            for (int m = 0; m < numModules; ++m)
                if (weights[m] != 0.0) {
                    if (store)
                        s += (EnergyT) (weights[m] * energies[m][0]);
                    else
                        atomicAdd(&energyBuffer[0], (EnergyT) (weights[m] * energies[m][0]));
                }
            if (store)
                energyBuffer[0] = s;
        }
        if (includeForces) {
            const int sys = atomIndex[row];
            for (int d = 0; d < 3; ++d) {
                unsigned long long sum = 0;
                for (int m = 0; m < numModules; ++m) {
                    const double w = weights[m];
                    if (w == 0.0)
                        continue;
                    if (formats[m] == MOLINK_FORCE_FIXED64) {
                        const unsigned long long v = ((const unsigned long long*) forces[m])[sys + d * (long long) stride];
                        sum += w == 1.0 ? v : (unsigned long long) (long long) ((double) (long long) v * w);
                    }
                    else {
                        const double f = formats[m] == MOLINK_FORCE_F64 ? ((const double*) forces[m])[3 * sys + d]
                                                                        : (double) ((const float*) forces[m])[3 * sys + d];
                        sum += (unsigned long long) (long long) (f * w * 0x100000000ull);
                    }
                }
                if (store)
                    forceBuffers[row + d * (long long) padded] = sum;
                else
                    atomicAdd(&forceBuffers[row + d * (long long) padded], sum);
            }
        }
    }
}

// 参数导数的若干项(一次传不下就分几次): out[slot[k]] += coefficient[k] · *value[k]
constexpr int kDerivBatch = 32;
struct DerivBatch {
    const double* value[kDerivBatch];
    double coefficient[kDerivBatch];
    int slot[kDerivBatch];
    int n = 0;
};

template <class T>
__global__ void derivativeKernel(DerivBatch b, T* __restrict__ out) {
    for (int k = 0; k < b.n; ++k)
        out[b.slot[k]] += (T) (b.coefficient[k] * *b.value[k]);
}

// 一组统计: term t 的力 = termModules[termStart[t] .. termStart[t + 1]) 各模块的力之和(system 序);
// mean = 各 term 的平均, deviation = sqrt(Σ_t |F_t - mean|² / M)。forces / formats 按模块下标。
__global__ void statisticsKernel(const void* const* __restrict__ forces, const int* __restrict__ formats, int stride,
                                 const int* __restrict__ termStart, const int* __restrict__ termModules, int numTerms,
                                 int numAtoms, double* __restrict__ mean, double* __restrict__ deviation) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numAtoms; i += blockDim.x * gridDim.x) {
        const auto term = [&](int t, int d) {
            double f = 0.0;
            for (int k = termStart[t]; k < termStart[t + 1]; ++k) {
                const int m = termModules[k];
                f += formats[m] == MOLINK_FORCE_FIXED64
                         ? (double) ((const long long*) forces[m])[i + d * (long long) stride] / 4294967296.0
                     : formats[m] == MOLINK_FORCE_F64 ? ((const double*) forces[m])[3 * i + d]
                                                      : (double) ((const float*) forces[m])[3 * i + d];
            }
            return f;
        };
        double s2 = 0.0;
        for (int d = 0; d < 3; ++d) {
            double a = 0.0;
            for (int t = 0; t < numTerms; ++t)
                a += term(t, d);
            a /= numTerms;
            mean[3 * i + d] = a;
            for (int t = 0; t < numTerms; ++t) {
                const double x = term(t, d) - a;
                s2 += x * x;
            }
        }
        deviation[i] = sqrt(s2 / numTerms);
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
        timer.reset();
        for (cudaEvent_t e : moduleEvents)
            cudaEventDestroy(e);
        if (startEvent != nullptr)
            cudaEventDestroy(startEvent);
        for (cudaStream_t s : moduleStreams)
            cudaStreamDestroy(s);
        for (auto it = mods.rbegin(); it != mods.rend(); ++it)
            closeInstance(*it);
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
        // 共享缓冲与依赖图(docs/MODULE_DATAFLOW_DESIGN.md): 先查合法性(不依赖模块 create), 再按拓扑序执行
        order.clear();
        if (generic)
            order = force.getModuleOrder();
        else
            order.push_back(0);
        if (generic)
            for (int i = 0; i < force.getNumSharedBuffers(); ++i) {
                sharedNames.push_back(force.getSharedBufferName(i));
                sharedBytes.push_back((size_t) force.getSharedBufferBytes(i));
            }
        mods.resize(numModules);
        forceStride = cu.getPaddedNumAtoms();
        reportVirial = generic && force.getReportVirial();
        reportAtomEnergies = generic && force.getReportAtomEnergies();
        for (int m = 0; m < numModules; ++m)
            loadModule(force, system, m);
        for (int d = 0; generic && d < force.getNumEnergyParameterDerivatives(); ++d) {
            const std::string& p = force.getEnergyParameterDerivativeName(d);
            for (int m = 0; m < numModules; ++m) {
                if (!mods[m].producesForces || mods[m].observeOnly)
                    continue;
                if (force.getModuleWeightParameter(m) == p)
                    derivTerms.push_back({p, m, -1, force.getModuleWeight(m)});
                if (force.needsParameterDerivatives(m))
                    for (int g = 0; g < force.getNumGlobalParameters(m); ++g)
                        if (force.getGlobalParameterName(g, m) == p)
                            derivTerms.push_back({p, m, g, 0.0});
            }
        }
        for (const Loaded& L : mods)
            typedForces = typedForces || (L.producesForces && L.caps.format != MOLINK_FORCE_F32);
        if (generic && system.usesPeriodicBoundaryConditions()) {  // OpenMM 的 CUDA 平台不许长方盒中途换成三斜盒, 查这一次就够
            Vec3 v[3];
            system.getDefaultPeriodicBoxVectors(v[0], v[1], v[2]);
            for (int k = 0; k < 9; ++k)
                hostBox[k] = v[k / 3][k % 3];
            for (int m = 0; m < numModules; ++m)
                molinkCheckTriclinic(mods[m].caps, hostBox, m, mods[m].path);
        }
        if (generic && force.getNumSharedBuffers() > 0)  // P3.6: 共享缓冲的语义契约(§9)
            molinkCheckBufferContracts(force, queryContracts(force));
        // P3.3(docs/MODULE_DATAFLOW_DESIGN.md §7): 每个模块的生产者(按共享缓冲); 并发时按它们放 event 等待
        concurrent = generic && force.getConcurrentModules() && numModules > 1;
        producers.assign(numModules, {});
        for (int c = 0; c < numModules; ++c)
            for (int i : mods[c].inputs)
                for (int p = 0; p < numModules; ++p)
                    if (std::find(mods[p].outputs.begin(), mods[p].outputs.end(), i) != mods[p].outputs.end() &&
                        std::find(producers[c].begin(), producers[c].end(), p) == producers[c].end())
                        producers[c].push_back(p);
        weighted = generic && force.hasModuleWeights();
        if (generic) {
            stats.resize(force.getNumStatistics());
            for (int s = 0; s < force.getNumStatistics(); ++s) {
                Statistics& st = stats[s];
                st.start.push_back(0);
                for (int t = 0; t < force.getNumStatisticsTerms(s); ++t) {
                    const std::vector<int>& members = force.getStatisticsTerm(s, t);
                    st.modules.insert(st.modules.end(), members.begin(), members.end());
                    st.start.push_back((int) st.modules.size());
                }
            }
        }
        if (generic && force.getProfiling()) {
            std::vector<bool> skip;
            for (const Loaded& L : mods)
                skip.push_back(L.observeOnly);
            timer.reset(new ModuleTimer(numModules, skip));
        }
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
        ModuleTimer* t = b.observing ? nullptr : timer.get();  // observe() 不计时
        if (task == 0) {
            ++evaluation;
            if (t)
                t->begin(b.stream);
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
            if (!derivTerms.empty())
                addDerivatives(cu, b);
            if (b.observing)
                launchStatistics(b.stream);
            if (t)
                t->end(b.stream);
        }
        else
            throw OpenMMException("MOLINKForce: backend '" + name + "' has no task " + std::to_string(task));
    }

    int checkModuleStatuses() override {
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

    std::string replaceModule(const MOLINKForce& force, const System& system, int m) override {
        if (!generic)
            throw OpenMMException("MOLINKForce: replaceModule needs backend 'abi.module'");
        Loaded& L = mods.at(m);
        Loaded fresh;
        std::string status;
        bool swapped = false;
        try {
            createInstance(force, system, m, fresh);
            if (L.producesForces && fresh.caps.format != L.caps.format)  // 力缓冲已按旧类型分配, 指针表也已上传
                throw OpenMMException("MOLINKForce: replaceModule: " + fresh.path + " writes another force buffer type than module " +
                                      std::to_string(m) + " (" + L.path + ")");
            if (unwrap)
                molinkCheckTriclinic(fresh.caps, hostBox, m, fresh.path);
            swapInstance(L, fresh);
            swapped = true;
            if (!sharedNames.empty())
                molinkCheckBufferContracts(force, queryContracts(force));
        }
        catch (...) {
            if (swapped)
                swapInstance(L, fresh);
            closeInstance(fresh);
            throw;
        }
        if (fresh.checkStatusFn != nullptr)
            status = molinkCallCheckStatus(fresh.checkStatusFn, fresh.module, m, fresh.path);
        closeInstance(fresh);
        L.evaluated = 0;  // 能量 / 力缓冲里是旧模块的结果
        ++L.generation;
        return status;
    }

    std::string moduleInfo(int m) override {
        return molinkModuleInfoJson(mods.at(m).caps, mods[m].path, mods[m].checkStatusFn != nullptr, mods[m].config, mods[m].generation,
                                    moduleState(m, false).first);
    }

    std::pair<std::string, std::string> moduleState(int m, bool withData) override {
        Loaded& L = mods.at(m);
        return generic ? molinkSaveModuleState(L.handle, L.module, withData, m, L.path, L.lastErrorFn) : std::pair<std::string, std::string>();
    }

    void setModuleState(int m, const std::string& format, const std::string& data) override {
        Loaded& L = mods.at(m);
        molinkLoadModuleState(L.handle, L.module, format, data, m, L.path, L.lastErrorFn);
        L.evaluated = 0;  // 能量 / 力缓冲里是旧状态的结果
    }

    std::string moduleTimings(bool reset) override {
        if (!timer)
            throw OpenMMException("MOLINKForce: getModuleTimings needs setProfiling(true) before the Context is created");
        std::vector<std::string> libs;
        for (const Loaded& L : mods)
            libs.push_back(L.path);
        return timer->json(libs, reset);
    }

    std::vector<double> moduleQuantity(int m, const std::string& what) override {
        if (what == "energies") {
            std::vector<double> e(mods.size(), std::nan(""));
            for (size_t i = 0; i < mods.size(); ++i)
                if (mods[i].producesForces && evaluation > 0 && mods[i].evaluated == evaluation)
                    mods[i].energy.download(&e[i]);
            return e;
        }
        if (what == "forces")
            return moduleForces(m);
        if (what == "deviation" || what == "mean_forces") {
            Statistics& st = stats.at(m);
            if (st.evaluated == 0 || st.evaluated != evaluation)
                throw OpenMMException("MOLINKForce: statistics are computed by observe(context); the last force evaluation was not one");
            std::vector<double> v;
            (what == "deviation" ? st.deviation : st.mean).download(v);
            return v;
        }
        if (what == "parameter_derivatives") {
            Loaded& L = mods.at(m);
            if (L.numParamDerivs == 0 || L.evaluated == 0 || L.evaluated != evaluation)
                throw OpenMMException("MOLINKForce: no parameter derivatives of module " + std::to_string(m) +
                                      ": needs addEnergyParameterDerivative of one of its global parameters before the Context, and one "
                                      "force evaluation");
            std::vector<double> v;
            L.paramDerivs.download(v);
            return v;
        }
        CudaArray& a = what == "virial" ? mods.at(m).virial : mods.at(m).atomEnergies;
        if (!a.isInitialized() || (mods[m].observeOnly && mods[m].evaluated != evaluation))
            throw OpenMMException("MOLINKForce: no " + what + " of module " + std::to_string(m) + ": needs setReport" +
                                  (what == "virial" ? "Virial" : "AtomEnergies") +
                                  "(true) before the Context, a module that gives forces, and one force evaluation");
        std::vector<double> v;
        a.download(v);
        return v;
    }

private:
    // 一个装载的模块: 库句柄、函数、实例, 以及它自己的力与能量缓冲(模块写满, scatter 读)。
    struct Loaded {
        std::string path;
        std::string manifest;  // create 时交给模块; 保留到析构
        std::string config;    // 建这个实例时 Force 的 config
        long long generation = 1;  // 第几个实例(留在原处, 不随 swapInstance 换)
        void* handle = nullptr;
        molink_module* module = nullptr;
        molink_status (*destroyFn)(molink_module*) = nullptr;
        molink_status (*bindFn)(molink_module*, const molink_buffer_map*) = nullptr;
        molink_status (*enqueueFn)(molink_module*, molink_stream, const molink_event*, size_t, molink_event*) = nullptr;
        const char* (*lastErrorFn)(const molink_module*) = nullptr;
        int numLists = 0;  // 本模块声明的邻居表数
        MolinkModuleCaps caps;                        // 自报的能力与选定的力缓冲(没有该符号时 = v0.1)
        MolinkCheckStatusFn checkStatusFn = nullptr;  // 可选 molink_module_check_status
        CudaArray forces, energy;
        CudaArray virial, atomEnergies;               // 只有 setReport* 开着时分配
        CudaArray paramDerivs;                        // 只有 needsParameterDerivatives 时分配: ∂E/∂g, 按本模块全局参数的顺序
        int numParamDerivs = 0;                       // 0 = 不要
        bool producesForces = true;          // false: 不绑定 forces / energy, 不进 scatter(docs/MODULE_DATAFLOW_DESIGN.md)
        bool observeOnly = false;            // 只在 observe() 时执行, 不进 scatter
        long long evaluated = 0;             // 最近一次执行是第几次力评估(0 = 没有)
        std::vector<int> outputs, inputs;    // 共享缓冲下标
    };

    // 一组统计(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §2)
    struct Statistics {
        std::vector<int> start, modules;  // term t = modules[start[t] .. start[t + 1])
        CudaArray startDevice, modulesDevice, mean, deviation;
        long long evaluated = 0;
    };

    std::vector<double> moduleForces(int m) {
        Loaded& L = mods.at(m);
        if (!L.producesForces || L.evaluated == 0 || L.evaluated != evaluation)
            throw OpenMMException("MOLINKForce: no forces of module " + std::to_string(m) +
                                  (L.producesForces ? ": it did not run in the last force evaluation" : ": it gives none"));
        std::vector<double> v(3 * (size_t) numAtoms);
        if (L.caps.format == MOLINK_FORCE_F64)
            L.forces.download(v);
        else if (L.caps.format == MOLINK_FORCE_FIXED64) {
            std::vector<long long> f;
            L.forces.download(f);
            for (int i = 0; i < numAtoms; ++i)
                for (int d = 0; d < 3; ++d)
                    v[3 * (size_t) i + d] = (double) f[i + d * (size_t) forceStride] / 4294967296.0;
        }
        else {
            std::vector<float> f;
            L.forces.download(f);
            std::copy(f.begin(), f.end(), v.begin());
        }
        return v;
    }

    void launchStatistics(cudaStream_t stream) {
        for (Statistics& st : stats) {
            statisticsKernel<<<blocks(), kThreads, 0, stream>>>(
                (const void* const*) molinkDevPtr(allForcePtrs), (const int*) molinkDevPtr(allForceFormats), forceStride,
                (const int*) molinkDevPtr(st.startDevice), (const int*) molinkDevPtr(st.modulesDevice), (int) st.start.size() - 1,
                numAtoms, (double*) molinkDevPtr(st.mean), (double*) molinkDevPtr(st.deviation));
            checkLaunch("statistics");
            st.evaluated = evaluation;
        }
    }

    // 模块下标(报错用): 只有一个模块时不写, 与以前的报错文字相同。
    std::string moduleLabel(int m) const {
        return mods.size() > 1 ? " module " + std::to_string(m) : std::string();
    }

    static void closeInstance(Loaded& L) {
        if (L.module != nullptr && L.destroyFn != nullptr)
            L.destroyFn(L.module);
        if (L.handle != nullptr)
            dlclose(L.handle);
        L.module = nullptr;
        L.handle = nullptr;
    }

    // 只换与库、实例有关的字段; 缓冲与声明(输入输出、是否给力……)留在原处
    static void swapInstance(Loaded& a, Loaded& b) {
        std::swap(a.path, b.path);
        std::swap(a.manifest, b.manifest);
        std::swap(a.config, b.config);
        std::swap(a.handle, b.handle);
        std::swap(a.module, b.module);
        std::swap(a.destroyFn, b.destroyFn);
        std::swap(a.bindFn, b.bindFn);
        std::swap(a.enqueueFn, b.enqueueFn);
        std::swap(a.lastErrorFn, b.lastErrorFn);
        std::swap(a.caps, b.caps);
        std::swap(a.checkStatusFn, b.checkStatusFn);
    }

    void loadModule(const MOLINKForce& force, const System& system, int m) {
        Loaded& L = mods[m];
        createInstance(force, system, m, L);
        L.numLists = generic ? force.getNumNeighborLists(m) : 0;
        if (generic) {
            L.producesForces = force.getModuleProducesForces(m);
            L.observeOnly = force.getModuleObserveOnly(m);
            L.numParamDerivs = force.needsParameterDerivatives(m) ? force.getNumGlobalParameters(m) : 0;
            for (const std::string& b : force.getModuleOutputs(m))
                L.outputs.push_back(sharedIndex(b));
            for (const std::string& b : force.getModuleInputs(m))
                L.inputs.push_back(sharedIndex(b));
        }
    }

    // 按 force 里模块 m 的 library / config 装载并 create(抛异常时 L 由调用方 closeInstance)
    void createInstance(const MOLINKForce& force, const System& system, int m, Loaded& L) {
        L.path = force.getModuleLibrary(m);
        L.config = generic ? force.getModuleConfig(m) : std::string();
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
        if (generic) {
            L.caps = molinkModuleCaps(L.handle, force, m);
            L.checkStatusFn = reinterpret_cast<MolinkCheckStatusFn>(dlsym(L.handle, "molink_module_check_status"));
        }
        L.manifest = generic ? molinkModuleCreateJson(force, system, m, &L.caps, forceStride) : std::string();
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
        const molink_status s = selectFn(L.module, "native_cuda");
        if (s != MOLINK_OK)
            throw OpenMMException("MOLINKForce: select_variant(native_cuda) failed for " + L.path + moduleLabel(m) + ": " + L.lastErrorFn(L.module));
    }

    // 每个模块对自己读写的共享缓冲自报的契约(可选符号 molink_module_buffer_contract; 没有该符号或返回 NULL = 不声明)
    std::vector<std::map<std::string, std::string>> queryContracts(const MOLINKForce& force) const {
        std::vector<std::map<std::string, std::string>> out(mods.size());
        for (int m = 0; m < (int) mods.size(); ++m) {
            auto fn = reinterpret_cast<const char* (*)(const molink_module*, const char*)>(
                dlsym(mods[m].handle, "molink_module_buffer_contract"));
            if (fn == nullptr)
                continue;
            for (int pass = 0; pass < 2; ++pass)
                for (const std::string& b : pass == 0 ? force.getModuleOutputs(m) : force.getModuleInputs(m)) {
                    const char* c = fn(mods[m].module, b.c_str());
                    if (c != nullptr)
                        out[m][b] = c;
                }
        }
        return out;
    }

    int sharedIndex(const std::string& name) const {
        for (size_t i = 0; i < sharedNames.size(); ++i)
            if (sharedNames[i] == name)
                return (int) i;
        throw OpenMMException("MOLINKForce: shared buffer '" + name + "' not declared (internal error)");
    }

    // 缓冲在第一次力评估时分配(此时 OpenMM context 是当前 context, CudaArray 属于它)。
    void ensureBuffers(CudaContext& cu) {
        if (pos.isInitialized())
            return;
        pos.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSPos");
        forceModules.clear();
        for (int m = 0; m < (int) mods.size(); ++m) {
            Loaded& L = mods[m];
            if (!L.producesForces)
                continue;
            if (L.caps.format == MOLINK_FORCE_F64)
                L.forces.initialize<double>(cu, 3 * (size_t) numAtoms, "molinkModuleForcesF64");
            else if (L.caps.format == MOLINK_FORCE_FIXED64)
                L.forces.initialize<long long>(cu, 3 * (size_t) forceStride, "molinkModuleForcesFixed64");
            else
                L.forces.initialize<float>(cu, 3 * (size_t) numAtoms, "molinkToolSForces");
            if (reportVirial)
                L.virial.initialize<double>(cu, 9, "molinkModuleVirial");
            if (reportAtomEnergies)
                L.atomEnergies.initialize<double>(cu, numAtoms, "molinkModuleAtomEnergies");
            if (L.numParamDerivs > 0)
                L.paramDerivs.initialize<double>(cu, L.numParamDerivs, "molinkModuleParamDerivs");
            L.energy.initialize<double>(cu, 1, "molinkToolSEnergy");
            if (!L.observeOnly)
                forceModules.push_back(m);  // 下标顺序(与以前相同的能量加法顺序)
        }
        if (concurrent) {  // P3.3: 每个模块一条 stream + 一个 event(不计时), 在 OpenMM context 里建
            moduleStreams.assign(mods.size(), nullptr);
            moduleEvents.assign(mods.size(), nullptr);
            for (size_t m = 0; m < mods.size(); ++m) {
                if (cudaStreamCreateWithFlags(&moduleStreams[m], cudaStreamNonBlocking) != cudaSuccess ||
                    cudaEventCreateWithFlags(&moduleEvents[m], cudaEventDisableTiming) != cudaSuccess)
                    checkLaunch("module stream / event");
            }
            if (cudaEventCreateWithFlags(&startEvent, cudaEventDisableTiming) != cudaSuccess)
                checkLaunch("start event");
        }
        // 共享缓冲: 分配后清零一次; 之后由生产者每次写满(docs/MODULE_DATAFLOW_DESIGN.md §4)
        shared.resize(sharedNames.size());
        for (size_t i = 0; i < sharedNames.size(); ++i) {
            shared[i].initialize<unsigned char>(cu, sharedBytes[i], "molinkShared_" + sharedNames[i]);
            if (cudaMemset(molinkDevPtr(shared[i]), 0, sharedBytes[i]) != cudaSuccess)
                checkLaunch("shared buffer clear");
        }
        if (weighted) {
            hostWeights.assign(std::max(forceModules.size(), (size_t) 1), 0.0);
            weights.initialize<double>(cu, hostWeights.size(), "molinkModuleWeights");
            weights.upload(hostWeights);
        }
        if (!stats.empty()) {
            std::vector<unsigned long long> f;
            std::vector<int> formats;
            for (Loaded& L : mods) {
                f.push_back(L.producesForces ? (unsigned long long) (size_t) molinkDevPtr(L.forces) : 0);
                formats.push_back(L.caps.format);
            }
            allForcePtrs.initialize<unsigned long long>(cu, f.size(), "molinkAllForcePtrs");
            allForcePtrs.upload(f);
            allForceFormats.initialize<int>(cu, formats.size(), "molinkAllForceFormats");
            allForceFormats.upload(formats);
            for (Statistics& st : stats) {
                st.startDevice.initialize<int>(cu, st.start.size(), "molinkStatisticsStart");
                st.startDevice.upload(st.start);
                st.modulesDevice.initialize<int>(cu, st.modules.size(), "molinkStatisticsModules");
                st.modulesDevice.upload(st.modules);
                st.mean.initialize<double>(cu, 3 * (size_t) numAtoms, "molinkStatisticsMean");
                st.deviation.initialize<double>(cu, numAtoms, "molinkStatisticsDeviation");
            }
        }
        if (typedForces || weighted) {
            std::vector<int> formats;
            for (int m : forceModules)
                formats.push_back(mods[m].caps.format);
            if (formats.empty())
                formats.push_back(0);
            forceFormats.initialize<int>(cu, formats.size(), "molinkModuleForceFormats");
            forceFormats.upload(formats);
        }
        if (mods.size() > 1 || forceModules.empty() || typedForces || weighted) {
            std::vector<unsigned long long> f, e;
            for (int m : forceModules) {
                f.push_back((unsigned long long) (size_t) molinkDevPtr(mods[m].forces));
                e.push_back((unsigned long long) (size_t) molinkDevPtr(mods[m].energy));
            }
            if (f.empty()) {  // 没有给力的模块: scatter 照样写 0(异步执行的私有缓冲不清零, 要写满)
                f.push_back(0);
                e.push_back(0);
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
        if (concurrent && cudaEventRecord(startEvent, b.stream) != cudaSuccess)  // gather / 邻居表之后
            checkLaunch("record start event");
        ModuleTimer* t = b.observing ? nullptr : timer.get();
        if (t)
            t->modulesBegin(b.stream);
        for (int m : order) {  // 依赖图的拓扑序; 没有共享缓冲时 = 下标顺序
            Loaded& L = mods[m];
            if (L.observeOnly && !b.observing)
                continue;
            L.evaluated = evaluation;
            cudaStream_t stream = b.stream;
            if (concurrent) {  // P3.3: 自己的 stream, 先等 gather 与各生产者
                stream = moduleStreams[m];
                bool ok = cudaStreamWaitEvent(stream, startEvent, 0) == cudaSuccess;
                for (int p : producers[m])
                    ok = ok && cudaStreamWaitEvent(stream, moduleEvents[p], 0) == cudaSuccess;
                if (!ok)
                    checkLaunch("module stream wait");
            }
            if (t)
                t->moduleBegin(m, stream);
            // 标准缓冲区表(docs/ABI_MODULE_LOADER_DESIGN.md §2.3): positions / forces / energy 总是绑定;
            // globals(host, 本次力评估时的 Context 参数值)、particle_params(device, N x P, system 序)、
            // box(host, 当前盒矢量 a, b, c)、tables(device, 本模块的表首尾相接, §2.9)、邻居表按模块的声明绑定。
            // 多模块时 positions 共用一份, 其余是本模块自己那一段(docs/MULTI_MODULE_FORCE_DESIGN.md §3.3)。
            slots.resize(12 + L.outputs.size() + L.inputs.size());
            size_t n = 0;
            slots[n++] = {"positions", molinkDevPtr(pos), (size_t) pos.getSize() * sizeof(float), MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
            if (L.producesForces) {
                if (L.caps.format == MOLINK_FORCE_FIXED64 &&  // 模块往里累加: 每次先清零(在它自己的 stream 上)
                    cudaMemsetAsync(molinkDevPtr(L.forces), 0, L.caps.forceBytes(numAtoms, forceStride), stream) != cudaSuccess)
                    checkLaunch("clear fixed-point forces");
                slots[n++] = {L.caps.forceBuffer(), molinkDevPtr(L.forces), L.caps.forceBytes(numAtoms, forceStride),
                              MOLINK_LOC_DEVICE,
                              L.caps.format == MOLINK_FORCE_FIXED64 ? MOLINK_ACCESS_READWRITE : MOLINK_ACCESS_WRITE};
                if (reportVirial)
                    slots[n++] = {"virial", molinkDevPtr(L.virial), 9 * sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
                if (reportAtomEnergies)
                    slots[n++] = {"atom_energies", molinkDevPtr(L.atomEnergies), (size_t) numAtoms * sizeof(double),
                                  MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
                if (L.numParamDerivs > 0)
                    slots[n++] = {"parameter_derivatives", molinkDevPtr(L.paramDerivs), (size_t) L.numParamDerivs * sizeof(double),
                                  MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
                slots[n++] = {"energy", molinkDevPtr(L.energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            }
            for (int i : L.outputs)
                slots[n++] = {sharedNames[i].c_str(), molinkDevPtr(shared[i]), sharedBytes[i], MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE};
            for (int i : L.inputs)
                slots[n++] = {sharedNames[i].c_str(), molinkDevPtr(shared[i]), sharedBytes[i], MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ};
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
            molink_buffer_map map{slots.data(), n};
            check(m, L.bindFn(L.module, &map), "bind_buffers");
            check(m, L.enqueueFn(L.module, (molink_stream) stream, nullptr, 0, nullptr), "enqueue");
            if (t)
                t->moduleEnd(m, stream);
            if (concurrent && cudaEventRecord(moduleEvents[m], stream) != cudaSuccess)
                checkLaunch("record module event");
        }
        if (concurrent)  // 汇合: scatter(主 stream)等全部模块; 下一次 gather 也因此排在这些模块之后
            for (int m = 0; m < (int) mods.size(); ++m)
                if (cudaStreamWaitEvent(b.stream, moduleEvents[m], 0) != cudaSuccess)
                    checkLaunch("join module streams");
        if (t)
            t->modulesEnd(b.stream);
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
        if (weighted) {
            if (b.weights == nullptr)
                throw OpenMMException("MOLINKForce: module weights missing (internal error)");
            std::vector<double> w;
            for (int m : forceModules)
                w.push_back(b.weights[m]);
            if (w != hostWeights && !w.empty()) {  // 权重参数变了: 在同一条 stream 上更新, 排在上一次 scatter 之后(宿主内存先拷进暂存区)
                hostWeights = w;
                if (cudaMemcpyAsync(molinkDevPtr(weights), hostWeights.data(), hostWeights.size() * sizeof(double),
                                    cudaMemcpyHostToDevice, b.stream) != cudaSuccess)
                    checkLaunch("upload module weights");
            }
            scatterWeightedKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const void* const*) molinkDevPtr(forcePtrs),
                (const int*) molinkDevPtr(forceFormats), forceStride, (const double* const*) molinkDevPtr(energyPtrs),
                (const double*) molinkDevPtr(weights), (int) forceModules.size(), forceOut, energyOut, includeForces, includeEnergy,
                cu.getPaddedNumAtoms(), numAtoms, b.forceTarget != nullptr);
        }
        else if (typedForces)
            scatterTypedKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const void* const*) molinkDevPtr(forcePtrs),
                (const int*) molinkDevPtr(forceFormats), forceStride, (const double* const*) molinkDevPtr(energyPtrs),
                (int) forceModules.size(), forceOut, energyOut, includeForces, includeEnergy, cu.getPaddedNumAtoms(), numAtoms,
                b.forceTarget != nullptr);
        else if (mods.size() == 1 && mods[0].producesForces && !mods[0].observeOnly)  // 只有一个模块: 与以前同一个 kernel
            scatterKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const float*) molinkDevPtr(mods[0].forces),
                (const double*) molinkDevPtr(mods[0].energy), forceOut, energyOut, includeForces, includeEnergy,
                cu.getPaddedNumAtoms(), numAtoms, b.forceTarget != nullptr);
        else
            scatterMultiKernel<EnergyT><<<blocks(), kThreads, 0, b.stream>>>(
                (const int*) molinkDevPtr(cu.getAtomIndexArray()), (const float* const*) molinkDevPtr(forcePtrs),
                (const double* const*) molinkDevPtr(energyPtrs), (int) forceModules.size(), forceOut, energyOut,
                includeForces, includeEnergy, cu.getPaddedNumAtoms(), numAtoms, b.forceTarget != nullptr);
        checkLaunch("scatter");
    }

    // dU/dλ(docs/DESIGN_2026-12-23_PARAMETER_DERIVATIVES.md): 登记的每个参数, 权重里有它的模块 c_m·E_m、自己的全局参数里有它的 w_m·∂E_m/∂g,
    // 加进 OpenMM 的参数导数缓冲(每次力评估由 OpenMM 清零)。系数为 0 的项跳过(同 scatterWeightedKernel: 权重 0 的模块可以是 inf)。
    void addDerivatives(CudaContext& cu, const MolinkCudaBindings& b) {
        CudaArray& target = cu.getEnergyParamDerivBuffer();
        const std::vector<std::string>& names = cu.getEnergyParamDerivNames();
        DerivBatch batch;
        const auto flush = [&]() {
            if (batch.n == 0)
                return;
            if (target.getElementSize() == (int) sizeof(double))
                derivativeKernel<double><<<1, 1, 0, b.stream>>>(batch, (double*) molinkDevPtr(target));
            else
                derivativeKernel<float><<<1, 1, 0, b.stream>>>(batch, (float*) molinkDevPtr(target));
            checkLaunch("parameter derivatives");
            batch.n = 0;
        };
        for (const DerivTerm& t : derivTerms) {
            Loaded& L = mods[t.module];
            const double c = t.global < 0 ? t.constant : (b.weights != nullptr ? b.weights[t.module] : 1.0);
            if (c == 0)
                continue;
            batch.value[batch.n] = t.global < 0 ? (const double*) molinkDevPtr(L.energy) : (const double*) molinkDevPtr(L.paramDerivs) + t.global;
            batch.coefficient[batch.n] = c;
            batch.slot[batch.n] = (int) (std::find(names.begin(), names.end(), t.name) - names.begin());
            if (++batch.n == kDerivBatch)
                flush();
        }
        flush();
    }

    struct DerivTerm {
        std::string name;
        int module, global;  // global < 0: 权重项, 用能量
        double constant;     // 权重项的常数因子
    };
    std::vector<DerivTerm> derivTerms;
    const bool generic;
    const std::string name;
    double hostBox[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // "box" 槽: 每次 enqueue 前填当前盒矢量
    std::vector<Loaded> mods;
    int numAtoms = 0;
    bool unwrap = false;  // System 是周期体系: gather 还原 posCellOffsets 的平移
    CudaArray pos, cellOffsets;
    // ABI v1: 有模块不用 float32 力时 typedForces, scatter 走 scatterTypedKernel; 定点力三面的行距 = OpenMM 的 paddedNumAtoms
    bool typedForces = false, reportVirial = false, reportAtomEnergies = false;
    int forceStride = 0;
    CudaArray forceFormats;
    // 权重与统计(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md)
    bool weighted = false;
    std::vector<double> hostWeights;           // 设备上 weights 的当前内容, 顺序同 forceModules
    CudaArray weights;
    std::vector<Statistics> stats;
    CudaArray allForcePtrs, allForceFormats;   // 按模块下标(statisticsKernel 读)
    long long evaluation = 0;                  // 第几次力评估
    CudaArray forcePtrs, energyPtrs;  // 多模块时: 各模块力 / 能量缓冲的设备指针(scatterMultiKernel 读)
    MolinkNeighborPairs neighbors;  // 只有 "abi.module" 且声明了邻居表时 active
    std::vector<int> order;                 // 模块执行顺序(依赖图拓扑序, docs/MODULE_DATAFLOW_DESIGN.md §3)
    std::vector<int> forceModules;          // 给力的模块, 下标顺序(scatter 读它们)
    std::vector<std::string> sharedNames;   // 共享缓冲(下标 = MOLINKForce 里的下标)
    std::vector<size_t> sharedBytes;
    std::vector<CudaArray> shared;
    std::vector<molink_buffer_slot> slots;  // enqueueModules 的绑定表(复用, 不每次分配)
    bool concurrent = false;                // P3.3: setConcurrentModules(true) 且多于一个模块
    std::vector<std::vector<int>> producers;  // 每个模块的生产者模块
    std::vector<cudaStream_t> moduleStreams;
    std::vector<cudaEvent_t> moduleEvents;
    cudaEvent_t startEvent = nullptr;
    std::unique_ptr<ModuleTimer> timer;     // setProfiling(true) 时非空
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
std::string OpenMM::molinkModuleCreateJson(const MOLINKForce& force, const System& system, int module,
                                           const MolinkModuleCaps* caps, int forceStride) {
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
        // 有共享输出、且只有一组(组内自配)时另给出是哪些原子: 升序区间 "0-21,50"(docs/MODULE_DATAFLOW_DESIGN.md §13)。
        std::string atoms;
        if (!force.getModuleOutputs(module).empty() && force.getNeighborListGroupB(l, module).empty()) {
            std::vector<int> a = force.getNeighborListGroupA(l, module);
            std::sort(a.begin(), a.end());
            a.erase(std::unique(a.begin(), a.end()), a.end());
            for (size_t i = 0; i < a.size();) {
                size_t j = i;
                while (j + 1 < a.size() && a[j + 1] == a[j] + 1)
                    ++j;
                atoms += (atoms.empty() ? "" : ",") + std::to_string(a[i]) + (j > i ? "-" + std::to_string(a[j]) : std::string());
                i = j + 1;
            }
            atoms = ", \"a_atoms\": \"" + atoms + "\"";
        }
        lists += (l ? ", " : "") + std::string("{\"name\": ") + jsonString(force.getNeighborListName(l, module)) + atoms +
                 ", \"n_a\": " + std::to_string(force.getNeighborListGroupA(l, module).size()) +
                 ", \"n_b\": " + std::to_string(force.getNeighborListGroupB(l, module).size()) + ", \"d_max\": " + dmax + "}";
    }
    // 共享缓冲(docs/MODULE_DATAFLOW_DESIGN.md §4): 只有声明了共享缓冲或不给力的模块才加这两个键, 其余模块的 JSON 逐字不变。
    std::string dataflow;
    const std::vector<std::string>& outs = force.getModuleOutputs(module);
    const std::vector<std::string>& ins = force.getModuleInputs(module);
    if (!outs.empty() || !ins.empty() || !force.getModuleProducesForces(module)) {
        auto entries = [&](const std::vector<std::string>& names) {
            std::string s;
            for (const std::string& name : names)
                for (int i = 0; i < force.getNumSharedBuffers(); ++i)
                    if (force.getSharedBufferName(i) == name)
                        s += (s.empty() ? "" : ", ") + std::string("{\"name\": ") + jsonString(name) + ", \"dtype\": " +
                             jsonString(force.getSharedBufferType(i)) + ", \"count\": " +
                             std::to_string(force.getSharedBufferCount(i)) + "}";
            return s;
        };
        dataflow = ", \"shared_buffers\": {\"inputs\": [" + entries(ins) + "], \"outputs\": [" + entries(outs) +
                   "]}, \"produces_forces\": " + (force.getModuleProducesForces(module) ? "true" : "false");
    }
    // ABI v1: 只有自报能力的模块才加这几个键, 其余模块的 JSON 逐字不变。
    std::string v1;
    if (caps != nullptr && !caps->text.empty() && force.getModuleProducesForces(module)) {
        v1 = std::string(", \"force_buffer\": \"") + caps->forceBuffer() + "\"";
        if (caps->format == MOLINK_FORCE_FIXED64)
            v1 += ", \"force_stride\": " + std::to_string(forceStride);
        v1 += std::string(", \"quantities\": [\"energy\"") + (force.getReportVirial() ? ", \"virial\"" : "") +
              (force.getReportAtomEnergies() ? ", \"atom_energies\"" : "") +
              (force.needsParameterDerivatives(module) ? ", \"parameter_derivatives\"" : "") + "]";
    }
    const std::string& config = force.getModuleConfig(module);
    return "{\"molink_abi_module\": 1, \"n_atoms\": " + std::to_string(system.getNumParticles()) +
           ", \"periodic\": " + (system.usesPeriodicBoundaryConditions() ? "true" : "false") +
           ", \"globals\": [" + globals + "], \"per_particle\": [" + perParticle + "], \"tables\": [" + tables +
           "], \"neighbor_lists\": [" + lists + "]" + dataflow + v1 + ", \"config\": " +
           (config.empty() ? std::string("{}") : config) + "}";
}

// ---- 共享缓冲的语义契约(docs/MODULE_DATAFLOW_DESIGN.md §9)
namespace {

// 扁平 JSON 对象 {"k": "s" | 数 | true | false | ["s", ...], ...} -> {k: 规范化的值}(字符串加 "s:" 前缀, 数 "n:" + %.17g, 布尔 "b:",
// 字符串列表 "a:" + 各项以换行相接)。what 只用在报错里。
std::map<std::string, std::string> parseFlatJson(const std::string& text, const std::string& who,
                                                 const std::string& what = "buffer contract") {
    std::map<std::string, std::string> out;
    size_t p = text.find('{');
    if (p == std::string::npos)
        throw OpenMMException("MOLINKForce: " + what + " of " + who + " is not a JSON object: " + text);
    auto skip = [&]() {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\n' || text[p] == '\t' || text[p] == '\r' || text[p] == ','))
            ++p;
    };
    auto str = [&]() {
        if (p >= text.size() || text[p] != '"')
            throw OpenMMException("MOLINKForce: " + what + " of " + who + ": expected a string at " + std::to_string(p));
        const size_t e = text.find('"', p + 1);
        if (e == std::string::npos)
            throw OpenMMException("MOLINKForce: " + what + " of " + who + ": unterminated string");
        std::string s = text.substr(p + 1, e - p - 1);
        p = e + 1;
        return s;
    };
    ++p;
    for (skip(); p < text.size() && text[p] != '}'; skip()) {
        const std::string key = str();
        skip();
        if (p >= text.size() || text[p] != ':')
            throw OpenMMException("MOLINKForce: " + what + " of " + who + ": expected ':' after \"" + key + "\"");
        ++p;
        while (p < text.size() && text[p] == ' ')
            ++p;
        std::string value;
        if (p < text.size() && text[p] == '"')
            value = "s:" + str();
        else if (p < text.size() && text[p] == '[') {
            ++p;
            value = "a:";
            for (skip(); p < text.size() && text[p] != ']'; skip())
                value += (value.size() > 2 ? "\n" : "") + str();
            ++p;
        }
        else if (text.compare(p, 4, "true") == 0) {
            value = "b:true";
            p += 4;
        }
        else if (text.compare(p, 5, "false") == 0) {
            value = "b:false";
            p += 5;
        }
        else {
            char* end = nullptr;
            const double v = std::strtod(text.c_str() + p, &end);
            if (end == text.c_str() + p)
                throw OpenMMException("MOLINKForce: " + what + " of " + who + ": value of \"" + key +
                                      "\" must be a string, number, boolean or list of strings");
            char buf[40];
            std::snprintf(buf, sizeof(buf), "n:%.17g", v);
            value = buf;
            p = end - text.c_str();
        }
        out[key] = value;
    }
    return out;
}

// 两个 "n:" 值在 1e-12 相对容差内相等(同 jax_mlp / edge_builder 的 d_max 检查;两边都是配置值,只差十进制往返的末位)
bool sameNumber(const std::string& a, const std::string& b) {
    if (a.compare(0, 2, "n:") != 0 || b.compare(0, 2, "n:") != 0)
        return false;
    const double x = std::strtod(a.c_str() + 2, nullptr), y = std::strtod(b.c_str() + 2, nullptr);
    return std::fabs(x - y) <= 1e-12 * std::max(1.0, std::max(std::fabs(x), std::fabs(y)));
}

// 原子集合 "s:0-21,50" → 区间; 不是这个格式时为空。
std::vector<std::pair<long, long>> atomRanges(const std::string& v) {
    std::vector<std::pair<long, long>> out;
    if (v.compare(0, 2, "s:") != 0)
        return out;
    const char* p = v.c_str() + 2;
    while (*p >= '0' && *p <= '9') {
        char* end = nullptr;
        const long a = std::strtol(p, &end, 10);
        long b = a;
        if (*end == '-') {
            p = end + 1;
            if (*p < '0' || *p > '9')
                return {};
            b = std::strtol(p, &end, 10);
        }
        out.emplace_back(a, b);
        if (*end == 0)
            return out;
        if (*end != ',')
            return {};
        p = end + 1;
    }
    return {};
}

// 生产者的原子集合包含消费者要的(§13)
bool coversAtoms(const std::string& give, const std::string& need) {
    if (give == "s:all")
        return true;
    const auto have = atomRanges(give), want = atomRanges(need);
    return !want.empty() && std::all_of(want.begin(), want.end(), [&](const std::pair<long, long>& w) {
        return std::any_of(have.begin(), have.end(), [&](const std::pair<long, long>& h) { return h.first <= w.first && w.second <= h.second; });
    });
}

std::string shown(const std::string& v) {
    return v.size() > 2 ? v.substr(2) : v;
}

} // namespace

MolinkModuleCaps OpenMM::molinkModuleCaps(void* library, const MOLINKForce& force, int module) {
    MolinkModuleCaps caps;
    const std::string who = "module " + std::to_string(module) + " (" + force.getModuleLibrary(module) + ")";
    auto fn = reinterpret_cast<const char* (*)(const molink_module*)>(dlsym(library, "molink_module_capabilities"));
    const char* text = fn != nullptr ? fn(nullptr) : nullptr;
    std::map<std::string, std::string> kv;
    if (text != nullptr) {
        caps.text = text;
        kv = parseFlatJson(caps.text, who, "capabilities");
    }
    const auto list = [&](const char* key) {
        std::vector<std::string> out;
        auto it = kv.find(key);
        if (it == kv.end())
            return out;
        if (it->second.compare(0, 2, "a:") != 0)
            throw OpenMMException("MOLINKForce: capabilities of " + who + ": \"" + key + "\" must be a list of strings");
        for (size_t p = 2; p < it->second.size();) {
            const size_t e = std::min(it->second.find('\n', p), it->second.size());
            out.push_back(it->second.substr(p, e - p));
            p = e + 1;
        }
        return out;
    };
    const std::vector<std::string> formats = list("force_formats");
    bool known = formats.empty();
    for (size_t i = 0; i < formats.size() && !known; ++i) {
        known = true;
        if (formats[i] == "int64_fixed_2p32")
            caps.format = MOLINK_FORCE_FIXED64;
        else if (formats[i] == "float64")
            caps.format = MOLINK_FORCE_F64;
        else if (formats[i] != "float32")
            known = false;
    }
    if (!known)
        throw OpenMMException("MOLINKForce: " + who + ": none of its force_formats is supported (float32, float64, "
                              "int64_fixed_2p32)");
    for (const std::string& q : list("outputs")) {
        caps.virial = caps.virial || q == "virial";
        caps.atomEnergies = caps.atomEnergies || q == "atom_energies";
        caps.parameterDerivatives = caps.parameterDerivatives || q == "parameter_derivatives";
    }
    auto tri = kv.find("triclinic");
    caps.noTriclinic = tri != kv.end() && tri->second == "b:false";
    if (force.getModuleProducesForces(module)) {
        if (force.getReportVirial() && !caps.virial)
            throw OpenMMException("MOLINKForce: setReportVirial(true), but " + who + " does not list \"virial\" in its "
                                  "capabilities outputs");
        if (force.getReportAtomEnergies() && !caps.atomEnergies)
            throw OpenMMException("MOLINKForce: setReportAtomEnergies(true), but " + who + " does not list \"atom_energies\" in "
                                  "its capabilities outputs");
        if (force.needsParameterDerivatives(module) && !caps.parameterDerivatives)
            throw OpenMMException("MOLINKForce: addEnergyParameterDerivative of a global parameter of " + who + ", but it does not list "
                                  "\"parameter_derivatives\" in its capabilities outputs");
    }
    return caps;
}

void OpenMM::molinkCheckTriclinic(const MolinkModuleCaps& caps, const double* box, int module, const std::string& path) {
    if (caps.noTriclinic && (box[1] != 0 || box[2] != 0 || box[3] != 0 || box[5] != 0 || box[6] != 0 || box[7] != 0))
        throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " (" + path + ") states \"triclinic\": false, "
                              "but the periodic box is not rectangular");
}

std::string OpenMM::molinkModuleInfoJson(const MolinkModuleCaps& caps, const std::string& path, bool hasCheckStatus,
                                         const std::string& config, long long generation, const std::string& stateFormat) {
    return "{\"library\": " + jsonString(path) + ", \"config\": " + jsonString(config) + ", \"generation\": " + std::to_string(generation) +
           ", \"state_format\": " + (stateFormat.empty() ? std::string("null") : jsonString(stateFormat)) + ", \"force_buffer\": \"" +
           caps.forceBuffer() + "\", \"check_status\": " + (hasCheckStatus ? "true" : "false") + ", \"capabilities\": " +
           (caps.text.empty() ? std::string("null") : caps.text) + "}";
}

std::pair<std::string, std::string> OpenMM::molinkSaveModuleState(void* library, molink_module* m, bool withData, int module,
                                                                  const std::string& path, MolinkLastErrorFn lastError) {
    auto formatFn = reinterpret_cast<const char* (*)(const molink_module*)>(dlsym(library, "molink_module_state_format"));
    auto saveFn = reinterpret_cast<molink_status (*)(molink_module*, void*, size_t*)>(dlsym(library, "molink_module_save_state"));
    const char* format = formatFn != nullptr && saveFn != nullptr ? formatFn(m) : nullptr;
    if (format == nullptr || format[0] == 0)
        return {};
    std::pair<std::string, std::string> out(format, "");
    if (!withData)
        return out;
    const auto check = [&](molink_status s) {
        if (s != MOLINK_OK)
            throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " (" + path + ") cannot save its state (status " +
                                  std::to_string((int) s) + "): " + lastError(m));
    };
    size_t n = 0;
    check(saveFn(m, nullptr, &n));
    out.second.resize(n);
    size_t written = n;
    if (n > 0)
        check(saveFn(m, &out.second[0], &written));
    if (written > n)
        throw OpenMMException("MOLINKForce: module " + std::to_string(module) + " (" + path + ") changed the size of its state while saving");
    out.second.resize(written);
    return out;
}

void OpenMM::molinkLoadModuleState(void* library, molink_module* m, const std::string& format, const std::string& data, int module,
                                   const std::string& path, MolinkLastErrorFn lastError) {
    auto loadFn = reinterpret_cast<molink_status (*)(molink_module*, const char*, const void*, size_t)>(dlsym(library, "molink_module_load_state"));
    const std::string who = "module " + std::to_string(module) + " (" + path + ")";
    if (loadFn == nullptr)
        throw OpenMMException("MOLINKForce: " + who + " keeps no state, so it cannot take the state \"" + format + "\"");
    const molink_status s = loadFn(m, format.c_str(), data.data(), data.size());
    if (s != MOLINK_OK)
        throw OpenMMException("MOLINKForce: " + who + " does not take the state \"" + format + "\" (status " + std::to_string((int) s) + "): " +
                              lastError(m));
}

std::string OpenMM::molinkCallCheckStatus(MolinkCheckStatusFn fn, molink_module* m, int module, const std::string& path) {
    char msg[1024] = "";
    const molink_status s = fn(m, msg, sizeof(msg));
    msg[sizeof(msg) - 1] = 0;
    return s == MOLINK_OK ? std::string() : "\n  module " + std::to_string(module) + " (" + path + ", status " +
                                                std::to_string((int) s) + "): " + msg;
}

void OpenMM::molinkCheckBufferContracts(const MOLINKForce& force,
                                        const std::vector<std::map<std::string, std::string>>& contracts) {
    const int K = force.getNumModules();
    std::string problems;
    for (int c = 0; c < K; ++c)
        for (const std::string& b : force.getModuleInputs(c)) {
            auto cc = contracts[c].find(b);
            if (cc == contracts[c].end())
                continue;  // 消费者不要求
            int p = -1;
            for (int m = 0; m < K && p < 0; ++m)
                for (const std::string& o : force.getModuleOutputs(m))
                    if (o == b)
                        p = m;
            auto pc = p >= 0 ? contracts[p].find(b) : contracts[c].end();
            if (p < 0)
                continue;  // getModuleOrder 已报
            if (pc == contracts[p].end()) {
                problems += "\n  shared buffer '" + b + "': consumer module " + std::to_string(c) + " requires " + cc->second +
                            ", producer module " + std::to_string(p) + " declares no contract for it";
                continue;
            }
            const auto need = parseFlatJson(cc->second, "module " + std::to_string(c) + " for '" + b + "'");
            const auto give = parseFlatJson(pc->second, "module " + std::to_string(p) + " for '" + b + "'");
            // §12(2026-12-22): 消费者自己按 cutoff 挑边(accepts_superset_rcut)且生产者允许(superset_allowed)时, 生产者的
            // rcut_nm 可以更大。其余键照旧逐项相等。
            const auto yes = [](const std::map<std::string, std::string>& kv, const char* key) {
                auto it = kv.find(key);
                return it != kv.end() && it->second == "b:true";
            };
            const bool superset = yes(need, "accepts_superset_rcut") && yes(give, "superset_allowed");
            const bool moreAtoms = yes(need, "accepts_superset_atoms") && yes(give, "superset_allowed");  // §13: 区域模型自己挑边
            for (const auto& kv : need) {
                auto g = give.find(kv.first);
                if (kv.first == "accepts_superset_rcut" || kv.first == "accepts_superset_atoms" || kv.first == "reduce_weight" || kv.first == "reduce_weight_parameter")
                    continue;  // 消费者自己的性质, 不向生产者要(reduce_weight* 在下面与模块权重比)
                if (superset && kv.first == "rcut_nm" && g != give.end() && g->second.compare(0, 2, "n:") == 0 &&
                    std::strtod(g->second.c_str() + 2, nullptr) >= std::strtod(kv.second.c_str() + 2, nullptr))
                    continue;
                if (moreAtoms && kv.first == "atoms" && g != give.end() && coversAtoms(g->second, kv.second))
                    continue;
                if (g == give.end())
                    problems += "\n  shared buffer '" + b + "': consumer module " + std::to_string(c) + " requires " + kv.first +
                                " = " + shown(kv.second) + ", producer module " + std::to_string(p) + " does not state " + kv.first;
                else if (g->second != kv.second && !sameNumber(g->second, kv.second))
                    problems += "\n  shared buffer '" + b + "': consumer module " + std::to_string(c) + " requires " + kv.first +
                                " = " + shown(kv.second) + ", producer module " + std::to_string(p) + " gives " + shown(g->second);
            }
        }
    // "reduce": "once"(§11, 2026-12-22): 生产者写的是要汇总成力的量(如 dE/dvec), 必须恰好有一个消费者按这个键接收;
    // 没有 = 力丢失, 两个 = 力重复计。不带这个键的读者(例如只读来分析的模块)不计数。
    const auto reduces = [&](int m, const std::string& b, const char* role) {
        auto it = contracts[m].find(b);
        if (it == contracts[m].end())
            return false;
        const auto kv = parseFlatJson(it->second, std::string(role) + " module " + std::to_string(m) + " for '" + b + "'");
        auto r = kv.find("reduce");
        return r != kv.end() && r->second == "s:once";
    };
    for (int p = 0; p < K; ++p)
        for (const std::string& b : force.getModuleOutputs(p)) {
            if (!reduces(p, b, "producer"))
                continue;
            // 只数驱动路径(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §4): 每步执行的生产者不计只观测的消费者。
            // 汇总时用的权重要与生产者模块的权重相同, 否则能量与力不一致; 只观测的汇总用原始力(权重 1)。
            int n = 0;
            for (int c = 0; c < K; ++c)
                for (const std::string& i : force.getModuleInputs(c))
                    if (i == b && reduces(c, b, "consumer")) {
                        const bool drives = !force.getModuleObserveOnly(c);
                        n += drives || force.getModuleObserveOnly(p) ? 1 : 0;
                        const auto kv = parseFlatJson(contracts[c].at(b), "module " + std::to_string(c) + " for '" + b + "'");
                        auto w = kv.find("reduce_weight"), wp = kv.find("reduce_weight_parameter");
                        const double got = w == kv.end() ? 1.0 : std::strtod(w->second.c_str() + 2, nullptr);
                        const std::string gotName = wp == kv.end() ? std::string() : wp->second.substr(2);
                        const double want = drives ? force.getModuleWeight(p) : 1.0;
                        const std::string wantName = drives ? force.getModuleWeightParameter(p) : std::string();
                        const auto show = [](double x, const std::string& name) {
                            char buf[40];
                            std::snprintf(buf, sizeof(buf), "%.17g", x);
                            return std::string(buf) + (name.empty() ? "" : " x " + name);
                        };
                        if (got != want || gotName != wantName)
                            problems += "\n  shared buffer '" + b + "': consumer module " + std::to_string(c) + " reduces it with weight " +
                                        show(got, gotName) + ", but " + (drives ? "producer module " + std::to_string(p) + " has weight "
                                                                                : std::string("an observe-only reduction needs ")) + show(want, wantName);
                        if (drives && (force.getModuleWeight(c) != 1.0 || !force.getModuleWeightParameter(c).empty()))
                            problems += "\n  module " + std::to_string(c) + " reduces shared buffer '" + b +
                                        "' into forces and has a module weight of its own: weight the producers instead";
                    }
            if (n != 1)
                problems += "\n  shared buffer '" + b + "' of producer module " + std::to_string(p) +
                            " must be reduced into forces exactly once (reduce = once), it is reduced by " + std::to_string(n) +
                            " modules";
        }
    if (!problems.empty())
        throw OpenMMException("MOLINKForce: shared buffer contracts do not match (docs/MODULE_DATAFLOW_DESIGN.md §9, §11):" + problems);
}

std::unique_ptr<MolinkCudaBackend> OpenMM::createAbiToolSCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new AbiToolSCudaBackend(false));
}

std::unique_ptr<MolinkCudaBackend> OpenMM::createAbiModuleCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new AbiToolSCudaBackend(true));
}
