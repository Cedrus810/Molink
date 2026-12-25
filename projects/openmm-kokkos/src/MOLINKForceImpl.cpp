#include "MOLINKForceImpl.h"
#include "MOLINKKernels.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"

using namespace OpenMM;

MOLINKForceImpl::MOLINKForceImpl(const MOLINKForce& ownerReference) :
    owner(ownerReference), kernel() {
}

MOLINKForceImpl::~MOLINKForceImpl() {
}

void MOLINKForceImpl::initialize(ContextImpl& context) {
    const std::map<std::string, double> known = getDefaultParameters();
    for (int i = 0; i < owner.getNumEnergyParameterDerivatives(); ++i)
        if (known.find(owner.getEnergyParameterDerivativeName(i)) == known.end())
            throw OpenMMException("MOLINKForce: energy parameter derivative '" + owner.getEnergyParameterDerivativeName(i) +
                                  "' is neither a global parameter nor a weight parameter of this force");
    kernel = context.getPlatform().createKernel(CalcMOLINKForceKernel::Name(), context);
    kernel.getAs<CalcMOLINKForceKernel>().initialize(context.getSystem(), owner);
}

void MOLINKForceImpl::updateContextState(ContextImpl& context, bool& forcesInvalid) {
    // 现有后端都不修改状态。
}

double MOLINKForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    if ((groups & (1 << owner.getForceGroup())) == 0)
        return 0.0;  // 本次评估不包含本 Force 的 group
    return kernel.getAs<CalcMOLINKForceKernel>().execute(context, includeForces, includeEnergy);
}

std::map<std::string, double> MOLINKForceImpl::getDefaultParameters() {
    std::map<std::string, double> parameters;
    // 全部模块(docs/MULTI_MODULE_FORCE_DESIGN.md §3.2): 同名参数是同一个 Context 参数; 默认值与以前一样后写的覆盖先写的。
    for (int m = 0; m < owner.getNumModules(); ++m)
        for (int i = 0; i < owner.getNumGlobalParameters(m); ++i)
            parameters[owner.getGlobalParameterName(i, m)] = owner.getGlobalParameterDefaultValue(i, m);
    for (int m = 0; m < owner.getNumModules(); ++m)  // 模块权重的参数(docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §2)
        if (!owner.getModuleWeightParameter(m).empty())
            parameters[owner.getModuleWeightParameter(m)] = owner.getModuleWeightParameterDefault(m);
    return parameters;
}

void MOLINKForceImpl::updateParametersInContext(ContextImpl& context) {
    for (int m = 0; m < owner.getNumModules(); ++m)
        if (owner.getNumParticles(m) > context.getSystem().getNumParticles())
            throw OpenMMException("MOLINKForce: updateParametersInContext: more particles than the System");
    kernel.getAs<CalcMOLINKForceKernel>().copyParametersToContext(context, owner, 0, owner.getNumParticles() - 1);
    context.systemChanged();
}

void MOLINKForceImpl::observe(ContextImpl& context) {
    CalcMOLINKForceKernel& k = kernel.getAs<CalcMOLINKForceKernel>();
    k.setObserving(true);
    try {
        context.calcForcesAndEnergy(true, true, 1 << owner.getForceGroup());
    }
    catch (...) {
        k.setObserving(false);
        throw;
    }
    k.setObserving(false);
}

std::string MOLINKForceImpl::replaceModule(ContextImpl& context, int module) {
    const std::string status = kernel.getAs<CalcMOLINKForceKernel>().replaceModule(context, owner, module);
    context.systemChanged();
    return status;
}

std::pair<std::string, std::string> MOLINKForceImpl::getModuleState(ContextImpl& context, int module, bool withData) {
    return kernel.getAs<CalcMOLINKForceKernel>().getModuleState(context, module, withData);
}

void MOLINKForceImpl::setModuleState(ContextImpl& context, int module, const std::string& format, const std::string& data) {
    kernel.getAs<CalcMOLINKForceKernel>().setModuleState(context, module, format, data);
    context.systemChanged();  // 已算好的力是旧状态的
}

int MOLINKForceImpl::checkModuleStatuses(ContextImpl& context) {
    return kernel.getAs<CalcMOLINKForceKernel>().checkModuleStatuses(context);
}

std::string MOLINKForceImpl::getModuleInfo(ContextImpl& context, int module) {
    return kernel.getAs<CalcMOLINKForceKernel>().getModuleInfo(context, module);
}

std::string MOLINKForceImpl::getModuleTimings(ContextImpl& context, bool reset) {
    return kernel.getAs<CalcMOLINKForceKernel>().getModuleTimings(context, reset);
}

std::vector<double> MOLINKForceImpl::getModuleQuantity(ContextImpl& context, int module, const std::string& name) {
    return kernel.getAs<CalcMOLINKForceKernel>().getModuleQuantity(context, module, name);
}

std::vector<std::string> MOLINKForceImpl::getKernelNames() {
    std::vector<std::string> names;
    names.push_back(CalcMOLINKForceKernel::Name());
    return names;
}
