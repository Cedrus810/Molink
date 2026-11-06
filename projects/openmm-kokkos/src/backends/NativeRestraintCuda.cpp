/* "kokkos.restraint" 的 CUDA 后端, native_cuda 变体(CUDA 平台默认; 2026-11-02, docs/MERGE_KOKKOS_PLAN.md §3.6):
 * 每粒子谐和位置约束, 参数 (k, x0, y0, z0)。在 OpenMM 自己的 context 里、排在 OpenMM 当前 stream 上执行
 * (usesOpenMMContext), 不切换 context、不桥接。
 *
 * 运算与 Kokkos 变体(KokkosRestraintCuda.cpp 的 CudaRestraintFunctor)逐项相同, 最小镜像直接复用
 * kokkos/RestraintOps.h 的 minimumImage(KOKKOS_INLINE_FUNCTION, 设备端可调用)。Kokkos 变体保留为可移植版本
 * (MOLINKForce::setVariant("kokkos"))。
 */

#include "backends/MolinkCudaBackend.h"
#include "openmm/OpenMMException.h"
#include <cuda_runtime.h>
#include <string>

using namespace OpenMM;
using OpenMMKokkos::BoxVectors;
using OpenMMKokkos::minimumImage;

namespace {

const int kThreads = 256;

// 按内部行迭代, 经 atomIndex 映射到用户原子取参数; 力以 2^32 定点原子加进 force 的三个分量面,
// 能量原子加进 energyBuffer(row % numEnergySlots)。PosT = MolinkFloat4 / MolinkDouble4; EnergyT = float / double。
template <class PosT, class EnergyT>
__global__ void restraintKernel(const PosT* __restrict__ posq, const MolinkFloat4* __restrict__ posqCorrection,
                                const int* __restrict__ atomIndex, const double* __restrict__ params, int numParams,
                                unsigned long long* __restrict__ forceBuffers, EnergyT* __restrict__ energyBuffer,
                                int numEnergySlots, BoxVectors box, bool periodic, bool includeForces,
                                bool includeEnergy, int padded, int numAtoms, double scale) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < numAtoms; row += blockDim.x * gridDim.x) {
        const int sysIdx = atomIndex[row];
        const double* p = params + (size_t) sysIdx * numParams;
        double k = p[0];
        if (k <= 0.0)
            continue;
        k *= scale;  // 全局槽 "scale"; scale == 1 时乘法精确, 结果与无此槽时逐位相同
        double x = (double) posq[row].x;
        double y = (double) posq[row].y;
        double z = (double) posq[row].z;
        if (posqCorrection != nullptr) {  // mixed: 全精度位置 = posq + posqCorrection(与平台约定一致)
            x += (double) posqCorrection[row].x;
            y += (double) posqCorrection[row].y;
            z += (double) posqCorrection[row].z;
        }
        double dx = x - p[1];
        double dy = y - p[2];
        double dz = z - p[3];
        if (periodic)
            minimumImage(dx, dy, dz, box);
        if (includeEnergy)
            atomicAdd(&energyBuffer[row % numEnergySlots], (EnergyT) (0.5 * k * (dx * dx + dy * dy + dz * dz)));
        if (includeForces) {
            const double fx = -k * dx, fy = -k * dy, fz = -k * dz;
            // CUDA 平台力缓冲协议: 定点缩放 2^32, 截断转 long long, SoA 三面。
            atomicAdd(&forceBuffers[row], (unsigned long long) (long long) (fx * 0x100000000ull));
            atomicAdd(&forceBuffers[row + padded], (unsigned long long) (long long) (fy * 0x100000000ull));
            atomicAdd(&forceBuffers[row + 2 * (long long) padded], (unsigned long long) (long long) (fz * 0x100000000ull));
        }
    }
}

template <class PosT, class EnergyT>
void launchRestraint(const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) {
    CudaContext& cu = b.cu;
    const int numAtoms = cu.getNumAtoms();
    CudaArray& energy = cu.getEnergyBuffer();
    const MolinkFloat4* correction =
        cu.getUseMixedPrecision() ? (const MolinkFloat4*) molinkDevPtr(cu.getPosqCorrection()) : nullptr;
    restraintKernel<PosT, EnergyT><<<(numAtoms + kThreads - 1) / kThreads, kThreads, 0, b.stream>>>(
        (const PosT*) molinkDevPtr(cu.getPosq()), correction, (const int*) molinkDevPtr(cu.getAtomIndexArray()),
        (const double*) molinkDevPtr(b.params), b.numParams,
        (unsigned long long*) molinkDevPtr(cu.getLongForceBuffer()), (EnergyT*) molinkDevPtr(energy),
        (int) energy.getSize(), b.box, b.periodic, includeForces, includeEnergy, cu.getPaddedNumAtoms(), numAtoms,
        b.globals[0]);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw OpenMMException(std::string("MOLINKForce: kokkos.restraint (native_cuda) launch: ") + cudaGetErrorString(e));
}

template <class PosT>
void launchForPrecision(const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) {
    if (b.cu.getEnergyBuffer().getElementSize() == (int) sizeof(double))
        launchRestraint<PosT, double>(b, includeForces, includeEnergy);
    else
        launchRestraint<PosT, float>(b, includeForces, includeEnergy);
}

class NativeRestraintCudaBackend : public MolinkCudaBackend {
public:
    bool usesOpenMMContext() const override {
        return true;
    }

    void launch(const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) override {
        if (b.cu.getUseDoublePrecision())
            launchForPrecision<MolinkDouble4>(b, includeForces, includeEnergy);
        else
            launchForPrecision<MolinkFloat4>(b, includeForces, includeEnergy);
    }

    // 只有一个任务 "kokkos.restraint/restraint"。
    void launchTask(int task, const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces,
                    bool includeEnergy) override {
        launch(exec, b, includeForces, includeEnergy);
    }
};

} // namespace

std::unique_ptr<MolinkCudaBackend> OpenMM::createNativeRestraintCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new NativeRestraintCudaBackend());
}
