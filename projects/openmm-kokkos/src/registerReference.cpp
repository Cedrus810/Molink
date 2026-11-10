/* Reference 平台插件的注册入口。
 *
 * 供两种使用方式:
 *  1. 插件 .so(libOpenMMMOLINKRef.so)被 loadPluginsFromDirectory 装载时,
 *     OpenMM 调用无参 extern "C" 入口(PluginInitializer.h ABI —— 无参,
 *     与平台库同序, 带参即崩);
 *  2. 测试/应用直接链接本库并显式调用 registerMolinkReferenceKernels()。
 */

#include "MOLINKKernels.h"
#include "ReferenceCalcMOLINKForceKernel.h"
#include "registerKernels.h"
#include "openmm/Platform.h"
#include "openmm/KernelFactory.h"
#include "openmm/internal/ContextImpl.h"
#include <string>

using namespace OpenMM;

namespace OpenMM {

class MolinkReferenceKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        if (name == CalcMOLINKForceKernel::Name())
            return new ReferenceCalcMOLINKForceKernel(name, platform);
        throw OpenMMException("MolinkReferenceKernelFactory: unknown kernel '" + name + "'");
    }
};

void registerMolinkReferenceKernels() {
    for (int i = 0; i < Platform::getNumPlatforms(); ++i) {
        Platform& p = Platform::getPlatform(i);
        if (p.getName() == "Reference")
            p.registerKernelFactory(CalcMOLINKForceKernel::Name(), new MolinkReferenceKernelFactory());
    }
}

} // namespace OpenMM

extern "C" void registerPlatforms() {
    // 本插件不定义新 Platform。
}

extern "C" void registerKernelFactories() {
    OpenMM::registerMolinkReferenceKernels();
}
