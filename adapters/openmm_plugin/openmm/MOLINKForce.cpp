/*
 * MOLINKForce.cpp + MOLINKForceImpl.cpp (SKELETON, single file for now).
 * TODO(Phase 1, W5-W6): CMake against installed OpenMM; split files; register
 * kernels per platform (Reference first, then CUDA device-resident path).
 */
#include "openmm/MOLINKForce.h"
#include "openmm/MOLINKForceImpl.h"
#include "openmm/ContextImpl.h"
#include "openmm/OpenMMException.h"

#include "molink/abi.h"

using namespace OpenMM;

MOLINKForce::MOLINKForce(const std::string& manifestPath, const std::string& variantId)
    : manifestPath(manifestPath), variantId(variantId) {
}

MOLINKForce::~MOLINKForce() = default;

ForceImpl* MOLINKForce::createImpl() const {
    return new MOLINKForceImpl(*this);
}

// ---------------------------------------------------------------- impl ----

MOLINKForceImpl::MOLINKForceImpl(const MOLINKForce& owner) : owner(owner) {
}

MOLINKForceImpl::~MOLINKForceImpl() {
    if (molinkModule) {
        molink_module_destroy(reinterpret_cast<molink_module*>(molinkModule));
        molinkModule = nullptr;
    }
}

void MOLINKForceImpl::initialize(ContextImpl& context) {
    // TODO(Phase 1): read manifest file, validate via molink_manifest_desc,
    // molink_module_create(), select variant. Fail loudly (OpenMMException)
    // if the manifest validation demotes the module to opaque AND the user
    // asked for scheduled mode.
    (void)context;
}

double MOLINKForceImpl::computeForceAndEnergy(ContextImpl& context) {
    // TODO(Phase 1, the whole point): bind platform device buffers
    // (positions/box read; module-owned forces/energy write), enqueue on the
    // platform compute stream, return energy in kJ/mol.
    (void)context;
    return 0.0;
}

std::map<std::string, double> MOLINKForceImpl::getDefaultParameters() const {
    return std::map<std::string, double>();
}

std::vector<std::string> MOLINKForceImpl::getKernelNames() const {
    return {"MOLINKModule"};
}

void MOLINKForceImpl::updateContextState(ContextImpl& context, bool& forcesInvalid) {
    (void)context;
    (void)forcesInvalid; // no state updates in v0
}
