// 实验(2026-11-02, docs/MERGE_KOKKOS_PLAN.md §3.9): openmm-ES 的 φ/ψ umbrella C ABI 模块(libost_torsion_umbrella.so)
// 经 MOLINKForce("abi.module") 在 OpenMM context 里端到端运行。只报数, 不设通过 / 不通过阈值(全局规则 §8)。
//
// 对照: OpenMM 原生 CustomTorsionForce, 每个二面角一个, 同名全局参数, 与模块同一公式:
//   U = 0.5 kappa d^2, d = dt - 2 pi floor((dt + pi) / (2 pi)), dt = theta - at   (= numpy remainder 写法)
// 偏置力放在 force group 1, 比较只取 group 1。
//
//   [1] 三方对拍: Reference CTF(真值) / CUDA CTF(原生) / CUDA MOLINKForce(模块), single/mixed/double;
//       参数 P0、setParameter 到 P1 后、MOLINKForce Context 跑 200 步(mixed, Langevin)后的坐标。
//       另报 MOLINKForce 在二面角原子以外的力(应为 0)。
//   [2] 中途改参数: mixed + DeterministicForces, Verlet 1 fs, 从静止出发 10 步, 第 5 步后 P0 -> P1;
//       CUDA CTF vs MOLINKForce vs MOLINKForce 晚一步改(对照), 报末坐标差。
//
// 用法: exp_abi_module_cuda <dhfr_dir>; 模块路径取环境变量 MOLINK_ABI_MODULE_LIB。
// 二面角原子默认取 openmm-ES manifest 的例子 [1260,1262,1264,1275] / [1262,1264,1275,1277]。

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/CustomTorsionForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/serialization/XmlSerializer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace OpenMM;

static const int biasGroup = 1, biasMask = 1 << biasGroup;
static const int torsions[2][4] = {{1260, 1262, 1264, 1275}, {1262, 1264, 1275, 1277}};
static const char* names[4] = {"kappa_phi", "kappa_psi", "at_phi", "at_psi"};  // = globals 缓冲顺序
static const double P0[4] = {200.0, 150.0, -1.2, 2.9};
static const double P1[4] = {300.0, 100.0, 0.5, -0.5};

static double maxAbsDiff(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double m = 0;
    for (unsigned i = 0; i < a.size(); ++i)
        for (int d = 0; d < 3; ++d)
            m = std::max(m, std::fabs(a[i][d] - b[i][d]));
    return m;
}

static double maxAbs(const std::vector<Vec3>& a) {
    double m = 0;
    for (const Vec3& v : a)
        for (int d = 0; d < 3; ++d)
            m = std::max(m, std::fabs(v[d]));
    return m;
}

// 实例配置(docs/ABI_MODULE_LOADER_DESIGN.md §2.4 的 "config"); 全局参数名由 runtime 按 addGlobalParameter 生成。
static std::string configJson() {
    std::string t = "[";
    for (int c = 0; c < 2; ++c) {
        t += c ? ", [" : "[";
        for (int k = 0; k < 4; ++k)
            t += (k ? ", " : "") + std::to_string(torsions[c][k]);
        t += "]";
    }
    t += "]";
    return "{\"torsions\": " + t + "}";
}

static void addCTF(System& sys) {
    for (int c = 0; c < 2; ++c) {
        const std::string kappa = names[c], at = names[2 + c];
        CustomTorsionForce* f = new CustomTorsionForce(
            "0.5*" + kappa + "*d^2; d = dt - 6.283185307179586*floor((dt + 3.141592653589793)/6.283185307179586); dt = theta - " + at);
        f->addGlobalParameter(kappa, P0[c]);
        f->addGlobalParameter(at, P0[2 + c]);
        f->addTorsion(torsions[c][0], torsions[c][1], torsions[c][2], torsions[c][3]);
        f->setForceGroup(biasGroup);
        sys.addForce(f);
    }
}

static void addMolink(System& sys, const std::string& lib) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(lib);
    f->setModuleConfig(configJson());
    for (int i = 0; i < 4; ++i)
        f->addGlobalParameter(names[i], P0[i]);
    f->setForceGroup(biasGroup);
    sys.addForce(f);
}

static void setParams(Context& ctx, const double* p) {
    for (int i = 0; i < 4; ++i)
        ctx.setParameter(names[i], p[i]);
}

struct Dhfr {
    std::unique_ptr<System> system;
    std::unique_ptr<State> state;
};

static Dhfr load(const std::string& dir) {
    std::ifstream sysIn(dir + "/system.xml"), stateIn(dir + "/state.xml");
    Dhfr d;
    d.system.reset(XmlSerializer::deserialize<System>(sysIn));
    d.state.reset(XmlSerializer::deserialize<State>(stateIn));
    return d;
}

static void initContext(Context& ctx, const State& state) {
    Vec3 a, b, c;
    state.getPeriodicBoxVectors(a, b, c);
    ctx.setPeriodicBoxVectors(a, b, c);
    ctx.setPositions(state.getPositions());
}

static void runParity(const std::string& dir, const std::string& lib, Platform& cuda, const std::string& precision) {
    std::printf("[1 parity, %s]\n", precision.c_str());
    Dhfr ref = load(dir), nat = load(dir), mol = load(dir);
    addCTF(*ref.system);
    addCTF(*nat.system);
    addMolink(*mol.system, lib);
    std::map<std::string, std::string> props = {{"Precision", precision}};
    VerletIntegrator iRef(0.001), iNat(0.001);
    LangevinMiddleIntegrator iMol(300.0, 1.0, 0.002);
    iMol.setRandomNumberSeed(1);
    Context refCtx(*ref.system, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(*nat.system, iNat, cuda, props);
    Context molCtx(*mol.system, iMol, cuda, props);
    initContext(refCtx, *ref.state);
    initContext(natCtx, *nat.state);
    initContext(molCtx, *mol.state);
    std::set<int> cvAtoms;
    for (auto& t : torsions)
        for (int a : t)
            cvAtoms.insert(a);

    auto report = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, biasMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, biasMask);
        State sMol = molCtx.getState(State::Energy | State::Forces, false, biasMask);
        double outside = 0;
        const std::vector<Vec3>& fm = sMol.getForces();
        for (int i = 0; i < (int) fm.size(); ++i)
            if (!cvAtoms.count(i))
                for (int d = 0; d < 3; ++d)
                    outside = std::max(outside, std::fabs(fm[i][d]));
        std::printf("  [INFO] %s E_ref=%.6f max|F_ref|=%.3f | |dE| molink=%.3e native=%.3e | max|dF| molink=%.3e native=%.3e"
                    " | molink max|F| outside CV atoms=%.3e\n",
                    tag.c_str(), sRef.getPotentialEnergy(), maxAbs(sRef.getForces()),
                    std::fabs(sMol.getPotentialEnergy() - sRef.getPotentialEnergy()),
                    std::fabs(sNat.getPotentialEnergy() - sRef.getPotentialEnergy()),
                    maxAbsDiff(sMol.getForces(), sRef.getForces()), maxAbsDiff(sNat.getForces(), sRef.getForces()), outside);
        std::fflush(stdout);
    };
    report("P0 initial");
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        setParams(*c, P1);
    report("P1 after setParameter");
    iMol.step(200);
    State s = molCtx.getState(State::Positions);
    refCtx.setPositions(s.getPositions());
    natCtx.setPositions(s.getPositions());
    report("P1 after 200 steps");
}

static void runMidRun(const std::string& dir, const std::string& lib, Platform& cuda) {
    std::printf("[2 parameter change mid-run, mixed, DeterministicForces, Verlet 1 fs from rest, 10 steps]\n");
    std::map<std::string, std::string> props = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};
    auto run = [&](bool molink, int changeAfter) {
        Dhfr d = load(dir);
        if (molink)
            addMolink(*d.system, lib);
        else
            addCTF(*d.system);
        VerletIntegrator integ(0.001);
        Context ctx(*d.system, integ, cuda, props);
        initContext(ctx, *d.state);
        integ.step(changeAfter);
        setParams(ctx, P1);
        integ.step(10 - changeAfter);
        return ctx.getState(State::Positions).getPositions();
    };
    std::vector<Vec3> pNat = run(false, 5), pMol = run(true, 5), pLag = run(true, 6), pNat2 = run(false, 5);
    std::printf("  [INFO] max|dx| vs CUDA CTF: molink=%.3e nm, molink changed one step late (control)=%.3e nm,"
                " CUDA CTF repeated=%.3e nm\n",
                maxAbsDiff(pMol, pNat), maxAbsDiff(pLag, pNat), maxAbsDiff(pNat2, pNat));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: exp_abi_module_cuda <dhfr_dir>\n");
        return 2;
    }
    const char* lib = std::getenv("MOLINK_ABI_MODULE_LIB");
    if (lib == nullptr) {
        std::printf("set MOLINK_ABI_MODULE_LIB\n");
        return 2;
    }
    int rc = 0;
    try {
        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        for (const auto& dir : dirs)
            Platform::loadPluginsFromDirectory(dir);
        Platform& cuda = Platform::getPlatformByName("CUDA");
        std::printf("module=%s\nconfig=%s\n", lib, configJson().c_str());
        for (const char* precision : {"single", "mixed", "double"})
            runParity(argv[1], lib, cuda, precision);
        runMidRun(argv[1], lib, cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        rc = 1;
    }
    std::printf("== exp_abi_module_cuda: exit %d\n", rc);
    return rc;
}
