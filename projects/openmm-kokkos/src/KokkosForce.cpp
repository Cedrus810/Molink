#include "KokkosForce.h"

using namespace OpenMM;

int KokkosForce::addParticle(const Vec3& referencePosition, double k) {
    return MOLINKForce::addParticle({k, referencePosition[0], referencePosition[1], referencePosition[2]});
}

void KokkosForce::setParticleParameters(int index, const Vec3& referencePosition, double k) {
    MOLINKForce::setParticleParameters(index, {k, referencePosition[0], referencePosition[1], referencePosition[2]});
}

void KokkosForce::getParticleParameters(int index, Vec3& referencePosition, double& k) const {
    std::vector<double> p;
    MOLINKForce::getParticleParameters(index, p);
    k = p[0];
    referencePosition = Vec3(p[1], p[2], p[3]);
}
