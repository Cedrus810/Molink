#ifndef OPENMM_MOLINK_MOLINKKERNELS_H_
#define OPENMM_MOLINK_MOLINKKERNELS_H_

/* CalcMOLINKForceKernel: 仿照 openmm/kernels.h 的 CalcXxxForceKernel 惯例定义的
 * kernel 抽象基类。各平台(Reference / CUDA)的插件实现继承它。
 * 命名与注册键 = "CalcMOLINKForce"(Name())。
 */

#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/internal/ContextImpl.h"
#include "MOLINKForce.h"
#include <string>

namespace OpenMM {

class CalcMOLINKForceKernel : public KernelImpl {
public:
    static std::string Name() {
        return "CalcMOLINKForce";
    }
    CalcMOLINKForceKernel(std::string name, const Platform& platform) : KernelImpl(name, platform) {
    }
    virtual void initialize(const System& system, const MOLINKForce& force) = 0;
    virtual double execute(ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
    virtual void copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) = 0;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_MOLINKKERNELS_H_*/
