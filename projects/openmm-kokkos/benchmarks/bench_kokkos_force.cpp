// P1-4 基准: 同一体系"挂/不挂约束插件"的 µs/step 对照(设计文档 §6.1 的 1/3 组 + 原生 CEF 对照)。
//
//   bench_kokkos_force <system_dir> <single|mixed|double> <base|kokkos|cef|tool_s> <steps> <reps> [warm]
//     base    体系原样(不挂约束)
//     kokkos  + KokkosForce(位置约束, k=1000 kJ/mol/nm^2, 参考位置 = 初始坐标, 原子见 restrained.txt)
//     cef     + 等价的 CustomExternalForce(原生 OpenMM CUDA 实现)
//     kokkos_bridged  同 kokkos, 但用 Kokkos 变体(MOLINKForce::setVariant("kokkos"): primary context + event 桥接);
//             kokkos 本身 2026-11-02 起默认 native_cuda 变体(OpenMM context 里执行)
//     tool_s  + MOLINKForce("abi.tool_s")(Tool S C ABI 模块: 全体原子谐和约束到初始坐标, k=100 由模块固定;
//             与上两者不是同一物理, 只用于 nsys 拷贝计数等)。模块 .so 由环境变量 MOLINK_TOOL_S_CUDA_LIB 指定
//     ctf     + 两个 CustomTorsionForce: φ/ψ harmonic umbrella(原子 [1260,1262,1264,1275] / [1262,1264,1275,1277],
//             κ = 200 / 150, 中心 -1.2 / 2.9, 全局参数)。实验 2026-11-02, docs/MERGE_KOKKOS_PLAN.md §3.9
//     abi_module  + 同一 umbrella, 由 openmm-ES 的 C ABI 模块经 MOLINKForce("abi.module") 计算;
//             模块 .so 由环境变量 MOLINK_ABI_MODULE_LIB 指定
//
// 积分: LangevinMiddleIntegrator 300 K, 1/ps, 2 fs(体系带 HBonds 约束)。
// 计时: 热身 warm 步后, 每次重复 step(steps) + getState(Positions) 同步; 报每步 µs 的中位数/最小/最大。
// 输出一行 "BENCH ..." 便于汇总。
//
// 只链接 API 库 libOpenMMMOLINK.so; CUDA kernel 经插件目录装载(见 cuda-plugin/CMakeLists.txt)。

#include "KokkosForce.h"
#include "MOLINKForce.h"
#include "openmm/Context.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/CustomTorsionForce.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/Platform.h"
#include "openmm/State.h"
#include "openmm/System.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace OpenMM;

static void loadPlugins() {
    std::vector<std::string> dirs;
    if (const char* odir = std::getenv("OPENMM_DIR"))
        dirs.push_back(std::string(odir) + "/lib/plugins");
    dirs.push_back(Platform::getDefaultPluginsDirectory());
    dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
    for (const auto& dir : dirs)
        Platform::loadPluginsFromDirectory(dir);
}

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::printf("usage: %s <system_dir> <single|mixed|double> <base|kokkos|kokkos_bridged|cef|tool_s|ctf|abi_module> <steps> <reps> [warm]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1], precision = argv[2], variant = argv[3];
    const int steps = std::atoi(argv[4]), reps = std::atoi(argv[5]), warm = argc > 6 ? std::atoi(argv[6]) : 500;
    if (variant != "base" && variant != "kokkos" && variant != "kokkos_bridged" && variant != "cef" && variant != "tool_s" &&
        variant != "ctf" && variant != "abi_module") {
        std::printf("unknown variant %s\n", variant.c_str());
        return 2;
    }
    loadPlugins();

    std::ifstream sysIn(dir + "/system.xml"), stateIn(dir + "/state.xml"), idxIn(dir + "/restrained.txt");
    std::unique_ptr<System> system(XmlSerializer::deserialize<System>(sysIn));
    std::unique_ptr<State> state(XmlSerializer::deserialize<State>(stateIn));
    std::vector<int> restrained;
    for (int i; idxIn >> i;)
        restrained.push_back(i);
    const std::vector<Vec3>& pos = state->getPositions();
    const bool periodic = system->usesPeriodicBoundaryConditions();
    const double k = 1000.0;

    if (variant == "kokkos" || variant == "kokkos_bridged") {
        // KokkosForce 的粒子表按 system 索引对齐, 未约束原子 k=0。
        std::vector<double> kOf(system->getNumParticles(), 0.0);
        for (int i : restrained)
            kOf[i] = k;
        KokkosForce* kf = new KokkosForce();
        for (int i = 0; i < system->getNumParticles(); ++i)
            kf->addParticle(pos[i], kOf[i]);
        kf->setUsesPeriodicBoundaryConditions(periodic);
        if (variant == "kokkos_bridged")
            kf->setVariant("kokkos");
        system->addForce(kf);
    }
    else if (variant == "cef") {
        CustomExternalForce* cef = new CustomExternalForce(periodic ? "0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2"
                                                                    : "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
        cef->addGlobalParameter("k", k);
        cef->addPerParticleParameter("x0");
        cef->addPerParticleParameter("y0");
        cef->addPerParticleParameter("z0");
        for (int i : restrained)
            cef->addParticle(i, {pos[i][0], pos[i][1], pos[i][2]});
        system->addForce(cef);
    }

    else if (variant == "tool_s") {
        const char* lib = std::getenv("MOLINK_TOOL_S_CUDA_LIB");
        if (lib == nullptr) {
            std::printf("tool_s needs MOLINK_TOOL_S_CUDA_LIB\n");
            return 2;
        }
        MOLINKForce* tf = new MOLINKForce("abi.tool_s");
        tf->setModuleLibrary(lib);
        for (int i = 0; i < system->getNumParticles(); ++i)
            tf->addParticle({pos[i][0], pos[i][1], pos[i][2]});
        system->addForce(tf);
    }

    else if (variant == "ctf" || variant == "abi_module") {
        const int tor[2][4] = {{1260, 1262, 1264, 1275}, {1262, 1264, 1275, 1277}};
        const char* names[4] = {"kappa_phi", "kappa_psi", "at_phi", "at_psi"};
        const double p0[4] = {200.0, 150.0, -1.2, 2.9};
        if (variant == "ctf") {
            for (int c = 0; c < 2; ++c) {
                const std::string kappa = names[c], at = names[2 + c];
                CustomTorsionForce* f = new CustomTorsionForce(
                    "0.5*" + kappa + "*d^2; d = dt - 6.283185307179586*floor((dt + 3.141592653589793)/6.283185307179586); dt = theta - " + at);
                f->addGlobalParameter(kappa, p0[c]);
                f->addGlobalParameter(at, p0[2 + c]);
                f->addTorsion(tor[c][0], tor[c][1], tor[c][2], tor[c][3]);
                system->addForce(f);
            }
        }
        else {
            const char* lib = std::getenv("MOLINK_ABI_MODULE_LIB");
            if (lib == nullptr) {
                std::printf("abi_module needs MOLINK_ABI_MODULE_LIB\n");
                return 2;
            }
            MOLINKForce* f = new MOLINKForce("abi.module");
            f->setModuleLibrary(lib);
            f->setModuleConfig("{\"torsions\": [[1260, 1262, 1264, 1275], [1262, 1264, 1275, 1277]]}");
            for (int i = 0; i < 4; ++i)
                f->addGlobalParameter(names[i], p0[i]);
            system->addForce(f);
        }
    }

    LangevinMiddleIntegrator integ(300.0, 1.0, 0.002);
    integ.setRandomNumberSeed(1);
    std::map<std::string, std::string> props = {{"Precision", precision}};
    Context context(*system, integ, Platform::getPlatformByName("CUDA"), props);
    Vec3 a, b, c;
    state->getPeriodicBoxVectors(a, b, c);
    context.setPeriodicBoxVectors(a, b, c);
    context.setPositions(pos);
    context.setVelocitiesToTemperature(300.0, 1);

    auto t0 = std::chrono::steady_clock::now();
    integ.step(warm);
    context.getState(State::Positions);
    double warmSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<double> usPerStep;
    for (int r = 0; r < reps; ++r) {
        auto ts = std::chrono::steady_clock::now();
        integ.step(steps);
        context.getState(State::Positions);
        usPerStep.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count() / steps);
    }
    std::vector<double> sorted = usPerStep;
    std::sort(sorted.begin(), sorted.end());
    double med = sorted[sorted.size() / 2];
    std::string all;
    for (double u : usPerStep)
        all += (all.empty() ? "" : ",") + std::to_string(u);
    std::printf("BENCH system=%s atoms=%d restrained=%zu precision=%s variant=%s steps=%d reps=%d warm=%d "
                "warm_s=%.2f us_per_step_median=%.2f min=%.2f max=%.2f ns_per_day=%.1f all=[%s]\n",
                dir.substr(dir.find_last_of('/') + 1).c_str(), system->getNumParticles(), restrained.size(),
                precision.c_str(), variant.c_str(), steps, reps, warm, warmSec, med, sorted.front(), sorted.back(),
                172800.0 / med, all.c_str());
    return 0;
}
