/*
 * MOLINKForceImpl.h — ForceImpl for MOLINKForce (SKELETON).
 * Phase 1 contract: implementAndComputeUsing(ContextImpl&) binds the device
 * buffers exposed by the platform, enqueues the module, and returns energy.
 */
#ifndef OPENMM_MOLINKFORCEIMPL_H
#define OPENMM_MOLINKFORCEIMPL_H

#include "openmm/ForceImpl.h"
#include "openmm/MOLINKForce.h"
#include <map>
#include <string>

namespace OpenMM {

class ContextImpl;

class MOLINKForceImpl : public ForceImpl {
public:
    MOLINKForceImpl(const MOLINKForce& owner);
    ~MOLINKForceImpl();

    void initialize(ContextImpl& context);
    double computeForceAndEnergy(ContextImpl& context);
    std::map<std::string, double> getDefaultParameters() const;
    std::vector<std::string> getKernelNames() const;
    void updateContextState(ContextImpl& context, bool& forcesInvalid);

private:
    const MOLINKForce& owner;
    void* molinkModule = nullptr; // molink_module* (C ABI), kept void to avoid abi.h here
};

} // namespace OpenMM

#endif
