/* "kokkos.restraint" 的 Reference 后端: Kokkos host 执行空间上的位置约束, 参数 (k, x0, y0, z0)。
 * 计算逻辑原样取自 P1 的 ReferenceCalcKokkosForceKernel::execute(M2 只搬位置, 不改数值路径)。
 */

#include "backends/MolinkReferenceBackend.h"

using namespace OpenMM;
using OpenMMKokkos::RestraintForceFunctor;

namespace {

class KokkosRestraintReferenceBackend : public MolinkReferenceBackend {
public:
    double compute(const MolinkReferenceBindings& b, bool includeForces, bool includeEnergy) override {
        using Exec = Kokkos::DefaultHostExecutionSpace;
        RestraintForceFunctor<Exec, MolinkReferenceBindings::HostVec3View, MolinkReferenceBindings::HostVec3View,
                              decltype(b.params)> functor;
        functor.pos = b.pos;
        functor.force = b.force;
        functor.params = b.params;
        functor.box = b.box;
        functor.periodic = b.periodic;
        functor.includeForces = includeForces;
        functor.scale = b.globals[0];  // 全局槽 "scale"

        const int n = (int) b.pos.extent(0);
        double energy = 0.0;
        if (includeEnergy) {
            Kokkos::parallel_reduce(Kokkos::RangePolicy<Exec>(0, n), functor, energy);
        } else {
            // 不需要能量: 同一 functor, 只把归约结果丢弃。
            double discard = 0.0;
            Kokkos::parallel_reduce(Kokkos::RangePolicy<Exec>(0, n), functor, discard);
            (void) discard;
        }
        Kokkos::fence();
        return includeEnergy ? energy : 0.0;
    }
};

} // namespace

std::unique_ptr<MolinkReferenceBackend> OpenMM::createKokkosRestraintReferenceBackend() {
    return std::unique_ptr<MolinkReferenceBackend>(new KokkosRestraintReferenceBackend());
}
