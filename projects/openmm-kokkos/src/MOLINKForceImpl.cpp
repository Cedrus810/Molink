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
    for (int i = 0; i < owner.getNumGlobalParameters(); ++i)
        parameters[owner.getGlobalParameterName(i)] = owner.getGlobalParameterDefaultValue(i);
    return parameters;
}

void MOLINKForceImpl::updateParametersInContext(ContextImpl& context) {
    if (owner.getNumParticles() > context.getSystem().getNumParticles())
        throw OpenMMException("MOLINKForce: updateParametersInContext: more particles than the System");
    kernel.getAs<CalcMOLINKForceKernel>().copyParametersToContext(context, owner, 0, owner.getNumParticles() - 1);
    context.systemChanged();
}

std::vector<std::string> MOLINKForceImpl::getKernelNames() {
    std::vector<std::string> names;
    names.push_back(CalcMOLINKForceKernel::Name());
    return names;
}
