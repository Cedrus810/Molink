/* "kokkos.restraint" 的 CUDA 后端, Kokkos 变体(MOLINKForce::setVariant("kokkos")): 每粒子谐和位置约束, 参数 (k, x0, y0, z0)。
 * 2026-11-02 起 CUDA 平台默认用 OpenMM context 里的 native_cuda 变体(NativeRestraintCuda.cpp, 不切换 context);
 * 本变体保留为可移植版本(同一份 functor 可编到 HIP / Serial / OpenMP), 走 primary context + event 桥接。
 * functor 与 launch 逻辑原样取自 P1 的 CudaCalcKokkosForceKernel(M2 只搬位置, 不改数值路径)。
 */

#include "backends/MolinkCudaBackend.h"

using namespace OpenMM;
using OpenMMKokkos::BoxVectors;
using OpenMMKokkos::minimumImage;

namespace {

using MemS = Kokkos::CudaSpace;
using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

// CUDA 侧 functor: 按内部行迭代, 经 atomIndex 映射到用户原子取参数;
// 力以 2^32 定点原子加进 force 的三个分量面, 能量原子加进 energyBuffer。
// PosT = MolinkFloat4/MolinkDouble4; EnergyT = energyBuffer 元素类型(float/double, 随精度)。
template <class PosT, class EnergyT>
struct CudaRestraintFunctor {
    Kokkos::View<const PosT*, MemS, Unmanaged> posq;
    Kokkos::View<const MolinkFloat4*, MemS, Unmanaged> posqCorrection;  // 仅 mixed 精度绑定
    Kokkos::View<const int*, MemS, Unmanaged> atomIndex;
    Kokkos::View<const double**, Kokkos::LayoutRight, MemS, Unmanaged> params;
    Kokkos::View<long long*, MemS, Unmanaged> forceBuffers;
    Kokkos::View<EnergyT*, MemS, Unmanaged> energyBuffer;
    BoxVectors box;
    bool periodic;
    bool hasCorrection;
    bool includeForces;
    bool includeEnergy;
    int padded;
    int numEnergySlots;
    double scale;  // 全局槽 "scale"

    KOKKOS_FUNCTION
    void operator()(const int row) const {
        const int sysIdx = atomIndex(row);
        double k = params(sysIdx, 0);
        if (k <= 0.0)
            return;
        k *= scale;  // scale == 1 时乘法精确, 结果与无此槽时逐位相同
        double x = (double) posq(row).x;
        double y = (double) posq(row).y;
        double z = (double) posq(row).z;
        if (hasCorrection) {  // mixed: 全精度位置 = posq + posqCorrection(与平台约定一致)
            x += (double) posqCorrection(row).x;
            y += (double) posqCorrection(row).y;
            z += (double) posqCorrection(row).z;
        }
        double dx = x - params(sysIdx, 1);
        double dy = y - params(sysIdx, 2);
        double dz = z - params(sysIdx, 3);
        if (periodic)
            minimumImage(dx, dy, dz, box);
        if (includeEnergy)
            Kokkos::atomic_add(&energyBuffer(row % numEnergySlots), (EnergyT) (0.5 * k * (dx * dx + dy * dy + dz * dz)));
        if (includeForces) {
            const double fx = -k * dx, fy = -k * dy, fz = -k * dz;
            // CUDA 平台力缓冲协议: 定点缩放 2^32, 截断转 long long, SoA 三面。
            Kokkos::atomic_add(&forceBuffers(row), (long long) (fx * 0x100000000ull));
            Kokkos::atomic_add(&forceBuffers(row + padded), (long long) (fy * 0x100000000ull));
            Kokkos::atomic_add(&forceBuffers(row + 2 * (long long) padded), (long long) (fz * 0x100000000ull));
        }
    }
};

template <class PosT, class EnergyT>
void launchRestraint(const Kokkos::Cuda& exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) {
    using F = CudaRestraintFunctor<PosT, EnergyT>;
    CudaContext& cu = b.cu;
    const int padded = cu.getPaddedNumAtoms();
    F f;
    f.posq = decltype(f.posq)((const PosT*) molinkDevPtr(cu.getPosq()), padded);
    f.hasCorrection = cu.getUseMixedPrecision();
    if (f.hasCorrection)
        f.posqCorrection = decltype(f.posqCorrection)((const MolinkFloat4*) molinkDevPtr(cu.getPosqCorrection()), padded);
    f.atomIndex = decltype(f.atomIndex)((const int*) molinkDevPtr(cu.getAtomIndexArray()), padded);
    f.params = decltype(f.params)((const double*) molinkDevPtr(b.params), b.params.getSize() / b.numParams, b.numParams);
    f.forceBuffers = decltype(f.forceBuffers)((long long*) molinkDevPtr(cu.getLongForceBuffer()), 3 * (long long) padded);
    CudaArray& energy = cu.getEnergyBuffer();
    f.energyBuffer = decltype(f.energyBuffer)((EnergyT*) molinkDevPtr(energy), energy.getSize());
    f.numEnergySlots = (int) energy.getSize();
    f.box = b.box;
    f.periodic = b.periodic;
    f.includeForces = includeForces;
    f.includeEnergy = includeEnergy;
    f.padded = padded;
    f.scale = b.globals[0];
    Kokkos::parallel_for("MOLINKForce::kokkos.restraint",
                         Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<int>>(exec, 0, cu.getNumAtoms()), f);
}

template <class PosT>
void launchForPrecision(const Kokkos::Cuda& exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) {
    if (b.cu.getEnergyBuffer().getElementSize() == (int) sizeof(double))
        launchRestraint<PosT, double>(exec, b, includeForces, includeEnergy);
    else
        launchRestraint<PosT, float>(exec, b, includeForces, includeEnergy);
}

class KokkosRestraintCudaBackend : public MolinkCudaBackend {
public:
    void launch(const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces, bool includeEnergy) override {
        if (b.cu.getUseDoublePrecision())
            launchForPrecision<MolinkDouble4>(*exec, b, includeForces, includeEnergy);
        else
            launchForPrecision<MolinkFloat4>(*exec, b, includeForces, includeEnergy);
    }

    // 只有一个任务 "kokkos.restraint/restraint"。
    void launchTask(int task, const Kokkos::Cuda* exec, const MolinkCudaBindings& b, bool includeForces,
                    bool includeEnergy) override {
        launch(exec, b, includeForces, includeEnergy);
    }
};

} // namespace

std::unique_ptr<MolinkCudaBackend> OpenMM::createKokkosRestraintCudaBackend() {
    return std::unique_ptr<MolinkCudaBackend>(new KokkosRestraintCudaBackend());
}
