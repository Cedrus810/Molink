#include "backends/MolinkCudaBackend.h"
#include "openmm/OpenMMException.h"

namespace OpenMM {

// 变体: "" = 该后端在 CUDA 平台上的默认变体。
std::unique_ptr<MolinkCudaBackend> createMolinkCudaBackend(const std::string& name, const std::string& variant) {
    if (name == "kokkos.restraint") {
        if (variant.empty() || variant == "native_cuda")
            return createNativeRestraintCudaBackend();
        if (variant == "kokkos")
            return createKokkosRestraintCudaBackend();
    }
    else if (name == "abi.tool_s") {
        if (variant.empty() || variant == "native_cuda")
            return createAbiToolSCudaBackend();
    }
    else if (name == "abi.module") {
        if (variant.empty() || variant == "native_cuda")
            return createAbiModuleCudaBackend();
    }
    else
        throw OpenMMException("MOLINKForce: backend '" + name + "' has no CUDA implementation");
    throw OpenMMException("MOLINKForce: backend '" + name + "' has no CUDA variant '" + variant + "'");
}

} // namespace OpenMM
