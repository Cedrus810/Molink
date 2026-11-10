// P1-1 插件加载路径验证: .so 经 OpenMM 动态装载协议注册 kernel 工厂。
//
//   loadPluginLibrary(本次构建的绝对路径) -> dlopen libOpenMMMOLINKRef.so
//   -> extern "C" registerKernelFactories()(无参 ABI)
//   -> supportsKernels 确认 Reference 平台挂上了 CalcMOLINKForce 工厂
//   -> 建 Context 走注册工厂算能量, 与 CustomExternalForce 对拍
//
// 二进制同时链接插件库(KokkosForce 类型可用); .so 与链接对象双路注册同名
// kernel 是幂等的(平台按 kernel 名覆盖), 恰好顺带验证覆盖路径无害。

#include "KokkosForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/Platform.h"
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

int main() {
    // 1. 只装载本次构建的 Reference 插件, 不扫描 cwd 或生产环境的插件目录。
    // 直接链接 .so 不等于已执行插件注册入口, 故仍显式走 OpenMM 插件协议。
    bool kokkosLibLoaded = false;
    try {
        Platform::loadPluginLibrary(MOLINK_REFERENCE_PLUGIN_FILE);
        std::printf("Reference plugin: %s\n", MOLINK_REFERENCE_PLUGIN_FILE);
        kokkosLibLoaded = true;
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "Reference plugin load failed: %s\n", e.what());
    }
    check(kokkosLibLoaded, "libOpenMMMOLINKRef.so loaded via plugin protocol");
    if (!kokkosLibLoaded)
        return 1;

    Platform& refPlat = Platform::getPlatformByName("Reference");
    check(refPlat.supportsKernels({"CalcMOLINKForce"}),
          "Reference platform has CalcMOLINKForce factory after load");

    // 2. 走注册工厂的端到端: KokkosForce 体系 vs CustomExternalForce 对照。
    const int n = 16;
    System kokSys, refSys;
    for (int i = 0; i < n; ++i) {
        kokSys.addParticle(12.0);
        refSys.addParticle(12.0);
    }
    NonbondedForce* nbK = new NonbondedForce();
    NonbondedForce* nbR = new NonbondedForce();
    for (int i = 0; i < n; ++i) {
        nbK->addParticle(0.2, 0.1, 0.5);
        nbR->addParticle(0.2, 0.1, 0.5);
    }
    nbK->setNonbondedMethod(NonbondedForce::NoCutoff);
    nbR->setNonbondedMethod(NonbondedForce::NoCutoff);
    kokSys.addForce(nbK);
    refSys.addForce(nbR);

    KokkosForce* kf = new KokkosForce();
    CustomExternalForce* cef = new CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addPerParticleParameter("k");
    cef->addPerParticleParameter("x0");
    cef->addPerParticleParameter("y0");
    cef->addPerParticleParameter("z0");
    std::vector<Vec3> positions;
    for (int i = 0; i < n; ++i) {
        Vec3 p((i % 4) * 0.3 - 0.5, (i / 4 % 2) * 0.4 - 0.2, (i % 3) * 0.2 - 0.1);
        Vec3 ref = p + Vec3(0.05, -0.05, 0.02);
        double k = (i % 3 == 0) ? 800.0 : 0.0;
        kf->addParticle(ref, k);
        cef->addParticle(i, {k, ref[0], ref[1], ref[2]});
        positions.push_back(p);
    }
    kokSys.addForce(kf);
    refSys.addForce(cef);

    VerletIntegrator ik(0.001), ir(0.001);
    Context kokCtx(kokSys, ik, refPlat);
    Context refCtx(refSys, ir, refPlat);
    kokCtx.setPositions(positions);
    refCtx.setPositions(positions);
    double eK = kokCtx.getState(State::Energy | State::Forces).getPotentialEnergy();
    double eR = refCtx.getState(State::Energy | State::Forces).getPotentialEnergy();
    check(std::fabs(eK - eR) / std::max(1.0, std::fabs(eR)) < 1e-9,
          "energy via dynamically registered factory (kok=" + std::to_string(eK) + " ref=" + std::to_string(eR) + ")");

    std::printf("== test_plugin_load: %s (%d failures)\n",
                failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
