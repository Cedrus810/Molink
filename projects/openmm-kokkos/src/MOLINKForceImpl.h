#ifndef OPENMM_MOLINK_MOLINKFORCEIMPL_H_
#define OPENMM_MOLINK_MOLINKFORCEIMPL_H_

#include "openmm/internal/ForceImpl.h"
#include "openmm/Kernel.h"
#include "MOLINKForce.h"
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

class MOLINKForceImpl : public ForceImpl {
public:
    explicit MOLINKForceImpl(const MOLINKForce& owner);
    ~MOLINKForceImpl() override;
    void initialize(ContextImpl& context) override;
    const Force& getOwner() const override {
        return owner;
    }
    void updateContextState(ContextImpl& context, bool& forcesInvalid) override;
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override;
    std::map<std::string, double> getDefaultParameters() override;
    std::vector<std::string> getKernelNames() override;
    void updateParametersInContext(ContextImpl& context);

private:
    const MOLINKForce& owner;
    Kernel kernel;
};

} // namespace OpenMM

#endif /*OPENMM_MOLINK_MOLINKFORCEIMPL_H_*/
