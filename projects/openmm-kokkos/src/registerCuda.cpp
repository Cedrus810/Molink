/* CUDA 平台插件的注册入口(独立 .so: libOpenMMMOLINKCuda.so, 由 nvcc_wrapper 编)。
 * 入口 ABI 与 registerReference.cpp 相同: 无参 extern "C"。
 */

#include "MOLINKKernels.h"
#include "CudaCalcMOLINKForceKernel.h"
#include "HostCalcMOLINKForceKernel.h"
#include "registerKernels.h"
#include "openmm/Platform.h"
#include "openmm/KernelFactory.h"
#include "openmm/internal/ContextImpl.h"
#include <string>

using namespace OpenMM;

namespace OpenMM {

class MolinkCudaKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        if (name == CalcMOLINKForceKernel::Name())
            return new CudaCalcMOLINKForceKernel(name, platform, context);
        throw OpenMMException("MolinkCudaKernelFactory: unknown kernel '" + name + "'");
    }
};

// CPU / Reference 平台: "abi.module" 的宿主中转实现(HostCalcMOLINKForceKernel)。用途是 OpenMM 能量最小化在 GPU 能量溢出时
// 另建的 CPU(没有则 Reference)Context(CommonMinimizeKernel::evaluateCpu), 以及在这两个平台上直接验证模块。
class MolinkHostKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        if (name == CalcMOLINKForceKernel::Name())
            return new HostCalcMOLINKForceKernel(name, platform);
        throw OpenMMException("MolinkHostKernelFactory: unknown kernel '" + name + "'");
    }
};

void registerMolinkCudaKernels() {
    for (int i = 0; i < Platform::getNumPlatforms(); ++i) {
        Platform& p = Platform::getPlatform(i);
        if (p.getName() == "CUDA")
            p.registerKernelFactory(CalcMOLINKForceKernel::Name(), new MolinkCudaKernelFactory());
        // Reference 上若已有实现(host 构建的 Kokkos 插件 libOpenMMMOLINKRef), 不覆盖它。
        else if (p.getName() == "CPU" || (p.getName() == "Reference" && !p.supportsKernels({CalcMOLINKForceKernel::Name()})))
            p.registerKernelFactory(CalcMOLINKForceKernel::Name(), new MolinkHostKernelFactory());
    }
}

} // namespace OpenMM

extern "C" void registerPlatforms() {
}

extern "C" void registerKernelFactories() {
    OpenMM::registerMolinkCudaKernels();
}
