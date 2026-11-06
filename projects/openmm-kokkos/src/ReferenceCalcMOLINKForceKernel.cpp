#include "ReferenceCalcMOLINKForceKernel.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"

#include <vector>

using namespace OpenMM;

ReferenceCalcMOLINKForceKernel::ReferenceCalcMOLINKForceKernel(std::string name, const Platform& platform) :
    CalcMOLINKForceKernel(name, platform), numAtoms(0), numParams(0), periodic(false) {
    OpenMMKokkos::KokkosLifetime::acquire();
}

ReferenceCalcMOLINKForceKernel::~ReferenceCalcMOLINKForceKernel() {
    // 显式清空 view(Kokkos 分配)再归还生命周期引用。
    params = Kokkos::View<double**, Kokkos::HostSpace>();
    OpenMMKokkos::KokkosLifetime::release();
}

void ReferenceCalcMOLINKForceKernel::initialize(const System& system, const MOLINKForce& force) {
    numAtoms = system.getNumParticles();
    numParams = force.getNumPerParticleParameters();
    periodic = force.usesPeriodicBoundaryConditions();
    // 只做合法性检查: Reference 后端都是单任务(kokkos.restraint), 任何合法顺序都等于手写顺序。
    force.resolveExecutionOrder();
    if (!force.getVariant().empty() && force.getVariant() != "kokkos")
        throw OpenMMException("MOLINKForce: backend '" + force.getBackend() + "' has no Reference variant '" +
                              force.getVariant() + "' (only 'kokkos')");
    globalValues.clear();
    for (const MOLINKGlobalSlot& slot : MOLINKForce::getBackendGlobalSlots(force.getBackend()))
        globalValues.push_back(slot.defaultValue);
    globalNames.clear();
    for (int i = 0; i < force.getNumGlobalParameters(); ++i)
        globalNames.push_back(force.getGlobalParameterName(i));
    backend = createMolinkReferenceBackend(force.getBackend());
    params = Kokkos::View<double**, Kokkos::HostSpace>("molinkParams", numAtoms, numParams);
    uploadParameters(force, 0, force.getNumParticles() - 1);
}

void ReferenceCalcMOLINKForceKernel::uploadParameters(const MOLINKForce& force, int first, int last) {
    // 粒子表按 system 粒子索引对齐; 表外的粒子参数全为 0。
    auto host = Kokkos::create_mirror_view(params);
    Kokkos::deep_copy(host, params);
    std::vector<double> p;
    for (int i = first; i <= last && i < numAtoms; ++i) {
        if (i < force.getNumParticles())
            force.getParticleParameters(i, p);
        else
            p.assign(numParams, 0.0);
        for (int j = 0; j < numParams; ++j)
            host(i, j) = p[j];
    }
    Kokkos::deep_copy(params, host);
}

double ReferenceCalcMOLINKForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ReferencePlatform::PlatformData& data =
        *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());

    // 零拷贝: 借用 ReferencePlatform 管理的 positions/forces 存储。
    // Vec3 是 3 个 double 的 POD, 向量内存连续 -> (N,3) 非托管 view。
    MolinkReferenceBindings b;
    b.pos = MolinkReferenceBindings::HostVec3View(reinterpret_cast<double*>(data.positions->data()), numAtoms, 3);
    b.force = MolinkReferenceBindings::HostVec3View(reinterpret_cast<double*>(data.forces->data()), numAtoms, 3);
    b.params = params;
    b.periodic = periodic;
    for (size_t i = 0; i < globalNames.size(); ++i)
        globalValues[i] = context.getParameter(globalNames[i]);
    b.globals = globalValues.data();
    b.numGlobals = (int) globalValues.size();
    if (periodic) {
        Vec3 a, bb, c;
        context.getPeriodicBoxVectors(a, bb, c);
        b.box.ax = a[0]; b.box.ay = a[1]; b.box.az = a[2];
        b.box.bx = bb[0]; b.box.by = bb[1]; b.box.bz = bb[2];
        b.box.cx = c[0]; b.box.cy = c[1]; b.box.cz = c[2];
        b.box.computeReciprocal();
    }
    return backend->compute(b, includeForces, includeEnergy);
}

void ReferenceCalcMOLINKForceKernel::copyParametersToContext(ContextImpl& context, const MOLINKForce& force, int firstParticle, int lastParticle) {
    uploadParameters(force, firstParticle, lastParticle);
}
