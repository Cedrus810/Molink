#ifndef OPENMM_KOKKOS_KOKKOSFORCE_H_
#define OPENMM_KOKKOS_KOKKOSFORCE_H_

/* KokkosForce: MOLINKForce("kokkos.restraint") 的薄子类, 保留 P1 的位置约束 API
 * (docs/MERGE_KOKKOS_PLAN.md §3.1 M2)。计算、参数上传、force group 等全部走 MOLINKForce 公共层。
 *
 *   U = sum_i 0.5 * k_i * |D_i|^2,   D_i = x_i - xref_i (可选最小镜像)
 *   F_i = -k_i * D_i
 *
 * 后端参数顺序为 (k, x0, y0, z0)。
 */

#include "MOLINKForce.h"
#include "openmm/Vec3.h"
#include "openmm/internal/windowsExport.h"

namespace OpenMM {

class OPENMM_EXPORT KokkosForce : public MOLINKForce {
public:
    KokkosForce() : MOLINKForce("kokkos.restraint") {
    }

    using MOLINKForce::addParticle;
    using MOLINKForce::setParticleParameters;
    using MOLINKForce::getParticleParameters;

    /**
     * 增加一个受约束的粒子。k<=0 表示该粒子不受约束(但占位, 便于按 system 索引对齐)。
     */
    int addParticle(const Vec3& referencePosition, double k);

    /**
     * 修改第 index 个粒子的约束参数。
     */
    void setParticleParameters(int index, const Vec3& referencePosition, double k);

    void getParticleParameters(int index, Vec3& referencePosition, double& k) const;
};

} // namespace OpenMM

#endif /*OPENMM_KOKKOS_KOKKOSFORCE_H_*/
