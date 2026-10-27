/*
 * MOLINKForce.h — Tier 0 OpenMM plugin (SKELETON, unverified: no OpenMM on
 * the dev node). One MOLINKForce exposes one MOLINK module to OpenMM as a
 * Force. Scope limits per ARCH §8 Tier 0: MOLINK may only optimize inside
 * its own module; OpenMM builtins (MM/PME) stay opaque here.
 */
#ifndef OPENMM_MOLINKFORCE_H
#define OPENMM_MOLINKFORCE_H

#include "openmm/Force.h"
#include <string>

namespace OpenMM {

class OPENMM_EXPORT MOLINKForce : public Force {
public:
    MOLINKForce(const std::string& manifestPath, const std::string& variantId = "native_cuda");
    ~MOLINKForce();

    const std::string& getManifestPath() const { return manifestPath; }
    const std::string& getVariantId() const { return variantId; }

    /* Whether the module writes forces into its own buffer (module-owned)
     * instead of accumulating into OpenMM's shared force buffer. */
    bool getOwnForceBuffer() const { return ownForceBuffer; }
    void setOwnForceBuffer(bool v) { ownForceBuffer = v; }

    ForceImpl* createImpl() const override;

private:
    std::string manifestPath;
    std::string variantId;
    bool ownForceBuffer = true;
};

} // namespace OpenMM

#endif
