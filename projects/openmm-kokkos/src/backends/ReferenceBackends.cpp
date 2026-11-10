#include "backends/MolinkReferenceBackend.h"
#include "openmm/OpenMMException.h"

namespace OpenMM {

std::unique_ptr<MolinkReferenceBackend> createMolinkReferenceBackend(const std::string& name) {
    if (name == "kokkos.restraint")
        return createKokkosRestraintReferenceBackend();
    throw OpenMMException("MOLINKForce: backend '" + name + "' has no Reference implementation");
}

} // namespace OpenMM
