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
#include "openmm/OpenMMException.h"
#include <string>
#include <vector>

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
    // ABI v1(docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md); 只有 "abi.module" 有内容。
    virtual int checkModuleStatuses(ContextImpl& context) {
        return 0;
    }
    // 按 force 现在的 library / config 重建模块 module, 成功才替换; 返回旧模块的状态检查结果(空 = 正常)
    virtual std::string replaceModule(ContextImpl& context, const MOLINKForce& force, int module) {
        throw OpenMMException("MOLINKForce: replaceModule needs backend 'abi.module'");
    }
    // (格式, 数据); 没有内部状态时都为空。withData = false: 只要格式
    virtual std::pair<std::string, std::string> getModuleState(ContextImpl& context, int module, bool withData) {
        return {};
    }
    virtual void setModuleState(ContextImpl& context, int module, const std::string& format, const std::string& data) {
        throw OpenMMException("MOLINKForce: setModuleState needs backend 'abi.module'");
    }
    virtual std::string getModuleInfo(ContextImpl& context, int module) {
        throw OpenMMException("MOLINKForce: getModuleInfo needs backend 'abi.module'");
    }
    virtual std::string getModuleTimings(ContextImpl& context, bool reset) {
        throw OpenMMException("MOLINKForce: getModuleTimings needs backend 'abi.module' on the CUDA platform");
    }
    // observe()(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md): 为 true 的力评估连只观测的模块与统计一起算
    virtual void setObserving(bool on) {
        if (on)
            throw OpenMMException("MOLINKForce: observe needs backend 'abi.module'");
    }
    // name: "virial"、"atom_energies"、"forces"(module = 模块)、"energies"(全部模块)、"deviation"、"mean_forces"(module = 统计下标)
    virtual std::vector<double> getModuleQuantity(ContextImpl& context, int module, const std::string& name) {
        throw OpenMMException("MOLINKForce: module quantity '" + name + "' needs backend 'abi.module'");
    }
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_MOLINKKERNELS_H_*/
