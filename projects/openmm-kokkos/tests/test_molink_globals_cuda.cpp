// MOLINKForce 全局参数(2026-11-02): kokkos.restraint 的全局槽 "scale" 绑定 Context 参数 "lambda",
// U = lambda * sum_i 0.5 k_i |D_i|^2。两个 CUDA 变体(native_cuda / kokkos)各跑一遍。
//
//   [A] 槽声明与绑定: 槽表、绑满后再绑报错、无槽后端报错、Context::getParameter 取到默认值。
//   [B] 三方对拍(同 test_kokkos_force_cuda): Reference CEF "lambda*0.5*k*..."(真值) / CUDA CEF / CUDA MOLINKForce,
//       single/mixed/double × 真空/三斜 PBC; 默认值、setParameter 改值后、lambda = 0 时。
//       判据同 test_kokkos_force_cuda: 误差 <= max(2 × 原生 CUDA 误差, 舍入上界), 力的上界里 k_max 换成 lambda·k_max。
//   [C] 不绑定 == 绑定且 lambda = 1: mixed + DeterministicForces, 力逐位相同, 100 步轨迹逐位相同。
//   [D] setParameter 在下一次力评估生效(动力学中): 第 5 步后把 lambda 1 -> 3, 共 10 步, 比较末坐标。
//       对照 W = 晚一步改(模拟"滞后一步"的错误)。判据仿 runMTS: tol = max(2 × 原生差, 1e-3 × W 差),
//       要求 W 差 >= 10 tol(测试能分辨滞后一步)且被测差 <= tol。
//   [E] checkpoint: 参数值随 createCheckpoint / loadCheckpoint 保存恢复, 恢复后力逐位相同。
//
// 运行(GPU 节点): ./test_molink_globals_cuda

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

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

static const Vec3 boxA(3.2, 0, 0), boxB(0.4, 3.4, 0), boxC(0.5, 0.6, 3.6);
static const int restraintGroup = 1, restraintMask = 1 << restraintGroup;
static const char* lambdaName = "lambda";

struct TestSystem {
    std::vector<Vec3> positions;
    std::vector<Vec3> xref;
    std::vector<double> k;
    int n;
};

static TestSystem makeTestSystem(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_real_distribution<double> refDist(-0.8, 0.8);
    std::uniform_real_distribution<double> kDist(100.0, 2000.0);
    TestSystem ts;
    ts.n = n;
    for (int i = 0; i < n; ++i) {
        Vec3 p = boxA * unit(gen) + boxB * unit(gen) + boxC * unit(gen);
        ts.positions.push_back(p);
        ts.xref.push_back(p + Vec3(refDist(gen), refDist(gen), refDist(gen)));
        ts.k.push_back(unit(gen) < 0.6 ? kDist(gen) : 0.0);
    }
    return ts;
}

// 体系: 弱静电 nonbonded(group 0, PBC 时带 cutoff 以触发 reorder) + 约束力(group 1)。
static void addCommon(System& sys, const TestSystem& ts, bool periodic) {
    for (int i = 0; i < ts.n; ++i)
        sys.addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < ts.n; ++i)
        nb->addParticle(0.1 * ((i % 2) ? 1 : -1), 0.1, 0.0);
    nb->setNonbondedMethod(periodic ? NonbondedForce::CutoffPeriodic : NonbondedForce::NoCutoff);
    nb->setCutoffDistance(1.0);
    sys.addForce(nb);
    if (periodic)
        sys.setDefaultPeriodicBoxVectors(boxA, boxB, boxC);
}

static CustomExternalForce* makeCEF(const TestSystem& ts, bool periodic, double lambda) {
    CustomExternalForce* cef = periodic
        ? new CustomExternalForce("lambda*0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
        : new CustomExternalForce("lambda*0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addGlobalParameter(lambdaName, lambda);
    cef->addPerParticleParameter("k");
    cef->addPerParticleParameter("x0");
    cef->addPerParticleParameter("y0");
    cef->addPerParticleParameter("z0");
    for (int i = 0; i < ts.n; ++i)
        cef->addParticle(i, {ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    cef->setForceGroup(restraintGroup);
    return cef;
}

// bindLambda = false: 不绑定全局槽(槽取默认值 1)。
static MOLINKForce* makeMF(const TestSystem& ts, bool periodic, const std::string& variant, bool bindLambda, double lambda) {
    MOLINKForce* f = new MOLINKForce("kokkos.restraint");
    f->setVariant(variant);
    if (bindLambda)
        f->addGlobalParameter(lambdaName, lambda);
    for (int i = 0; i < ts.n; ++i)
        f->addParticle({ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    f->setUsesPeriodicBoundaryConditions(periodic);
    f->setForceGroup(restraintGroup);
    return f;
}

static std::vector<Vec3> makeVelocities(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> g(0.0, 0.5);
    std::vector<Vec3> vel(n);
    for (Vec3& v : vel)
        v = Vec3(g(gen), g(gen), g(gen));
    return vel;
}

struct Errors {
    double e, f;
};

static Errors errorsVs(const State& ref, const State& s) {
    return {std::fabs(ref.getPotentialEnergy() - s.getPotentialEnergy()), maxAbsDiff(ref.getForces(), s.getForces())};
}

static void judge(const std::string& label, const Errors& mol, const Errors& nat, double eBound, double fBound) {
    double eTol = std::max(2.0 * nat.e, eBound);
    double fTol = std::max(2.0 * nat.f, fBound);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s energy |dE| molink=%.3e native=%.3e tol=%.3e", label.c_str(), mol.e, nat.e, eTol);
    check(mol.e <= eTol, buf);
    std::snprintf(buf, sizeof(buf), "%s forces max|dF| molink=%.3e native=%.3e tol=%.3e", label.c_str(), mol.f, nat.f, fTol);
    check(mol.f <= fTol, buf);
}

static const std::map<std::string, std::string> mixedDeterministic = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};

static void runApi(Platform& cuda) {
    std::printf("[A slots and binding]\n");
    std::vector<MOLINKGlobalSlot> slots = MOLINKForce::getBackendGlobalSlots("kokkos.restraint");
    check(slots.size() == 1 && slots[0].name == "scale" && slots[0].defaultValue == 1.0,
          "kokkos.restraint declares one slot 'scale' with default 1");
    check(MOLINKForce::getBackendGlobalSlots("abi.tool_s").empty(), "abi.tool_s declares no slot");
    MOLINKForce f("kokkos.restraint");
    check(f.addGlobalParameter(lambdaName, 0.7) == 0 && f.getNumGlobalParameters() == 1 &&
          f.getGlobalParameterName(0) == lambdaName && f.getGlobalParameterDefaultValue(0) == 0.7,
          "addGlobalParameter binds slot 0");
    bool threw = false;
    try {
        f.addGlobalParameter("other", 1.0);
    }
    catch (const OpenMMException&) {
        threw = true;
    }
    check(threw, "binding beyond the backend's slots rejected");
    threw = false;
    try {
        MOLINKForce t("abi.tool_s");
        t.addGlobalParameter(lambdaName, 1.0);
    }
    catch (const OpenMMException&) {
        threw = true;
    }
    check(threw, "binding on a backend without slots rejected");

    TestSystem ts = makeTestSystem(50, 31);
    System sys;
    addCommon(sys, ts, false);
    sys.addForce(makeMF(ts, false, "", true, 0.7));
    VerletIntegrator integ(0.001);
    Context ctx(sys, integ, cuda, {{"Precision", "mixed"}});
    check(ctx.getParameter(lambdaName) == 0.7, "Context::getParameter returns the bound default");
}

static void runMode(Platform& cuda, const std::string& variant, const std::string& precision, bool periodic) {
    std::printf("[B %s, %s, %s]\n", variant.empty() ? "default variant" : variant.c_str(), precision.c_str(),
                periodic ? "triclinic PBC + cutoff" : "vacuum");
    TestSystem ts = makeTestSystem(300, periodic ? 11 : 12);
    std::map<std::string, std::string> props = {{"Precision", precision}};
    System refSys, natSys, molSys;
    addCommon(refSys, ts, periodic);
    addCommon(natSys, ts, periodic);
    addCommon(molSys, ts, periodic);
    refSys.addForce(makeCEF(ts, periodic, 0.7));
    natSys.addForce(makeCEF(ts, periodic, 0.7));
    molSys.addForce(makeMF(ts, periodic, variant, true, 0.7));
    VerletIntegrator iRef(0.001), iNat(0.001), iMol(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, cuda, props);
    Context molCtx(molSys, iMol, cuda, props);
    refCtx.setPositions(ts.positions);
    natCtx.setPositions(ts.positions);
    molCtx.setPositions(ts.positions);

    const double uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53);
    const double uPos = std::ldexp(1.0, precision == "double" ? -53 : -24);
    const double kMax = 2000.0;
    double coordMax = 0.0;
    for (const std::vector<Vec3>* list : {&ts.positions, &ts.xref})
        for (const Vec3& v : *list)
            for (int d = 0; d < 3; ++d)
                coordMax = std::max(coordMax, std::fabs(v[d]));

    auto compareAll = [&](const std::string& tag, double lambda) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, restraintMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, restraintMask);
        State sMol = molCtx.getState(State::Energy | State::Forces, false, restraintMask);
        double eBound = (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = lambda * kMax * uPos * 2.0 * coordMax + std::ldexp(1.0, -31);
        judge(tag, errorsVs(sRef, sMol), errorsVs(sRef, sNat), eBound, fBound);
    };

    compareAll("lambda=0.7 (default)", 0.7);
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setParameter(lambdaName, 2.5);
    compareAll("after setParameter lambda=2.5", 2.5);
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setParameter(lambdaName, 0.0);
    State s0 = molCtx.getState(State::Energy | State::Forces, false, restraintMask);
    check(s0.getPotentialEnergy() == 0.0 && maxAbs(s0.getForces()) == 0.0, "lambda=0: energy and forces exactly 0");
}

static void runUnbound(Platform& cuda, const std::string& variant) {
    std::printf("[C %s, unbound slot == bound with lambda=1, mixed, DeterministicForces]\n",
                variant.empty() ? "default variant" : variant.c_str());
    TestSystem ts = makeTestSystem(300, 41);
    std::vector<Vec3> vel = makeVelocities(ts.n, 42);
    std::vector<Vec3> fFinal[2], pFinal[2];
    double eFirst[2];
    for (int bound = 0; bound < 2; ++bound) {
        System sys;
        addCommon(sys, ts, true);
        sys.addForce(makeMF(ts, true, variant, bound == 1, 1.0));
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, cuda, mixedDeterministic);
        ctx.setPositions(ts.positions);
        ctx.setVelocities(vel);
        State s = ctx.getState(State::Energy | State::Forces, false, restraintMask);
        fFinal[bound] = s.getForces();
        eFirst[bound] = s.getPotentialEnergy();
        integ.step(100);
        pFinal[bound] = ctx.getState(State::Positions).getPositions();
    }
    double dF = maxAbsDiff(fFinal[0], fFinal[1]);
    check(dF == 0.0, "restraint forces bitwise identical (max|dF| " + std::to_string(dF) + ")");
    double dE = std::fabs(eFirst[0] - eFirst[1]);
    double eTol = (ts.n + 1) * std::ldexp(1.0, -53) * std::fabs(eFirst[0]);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "restraint energy |dE|=%.3e tol=%.3e ((N+1) u E, energy accumulated in double)", dE, eTol);
    check(dE <= eTol, buf);
    double dX = maxAbsDiff(pFinal[0], pFinal[1]);
    check(dX == 0.0, "100-step trajectory bitwise identical (max|dx| " + std::to_string(dX) + ")");
}

static void runTiming(Platform& cuda, const std::string& variant) {
    std::printf("[D %s, setParameter takes effect at the next force evaluation, mixed, DeterministicForces]\n",
                variant.empty() ? "default variant" : variant.c_str());
    TestSystem ts = makeTestSystem(300, 51);
    std::vector<Vec3> vel = makeVelocities(ts.n, 52);
    // changeAfter: 改参数前走的步数; 共 10 步。
    auto run = [&](bool molink, Platform& platform, const std::map<std::string, std::string>& props, int changeAfter) {
        System sys;
        addCommon(sys, ts, false);
        sys.addForce(molink ? (Force*) makeMF(ts, false, variant, true, 1.0) : (Force*) makeCEF(ts, false, 1.0));
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, platform, props);
        ctx.setPositions(ts.positions);
        ctx.setVelocities(vel);
        integ.step(changeAfter);
        ctx.setParameter(lambdaName, 3.0);
        integ.step(10 - changeAfter);
        return ctx.getState(State::Positions).getPositions();
    };
    std::map<std::string, std::string> none;
    Platform& ref = Platform::getPlatformByName("Reference");
    std::vector<Vec3> pRef = run(false, ref, none, 5);
    std::vector<Vec3> pNat = run(false, cuda, mixedDeterministic, 5);
    std::vector<Vec3> pMol = run(true, cuda, mixedDeterministic, 5);
    std::vector<Vec3> pLag = run(true, cuda, mixedDeterministic, 6);
    double dMol = maxAbsDiff(pRef, pMol), dNat = maxAbsDiff(pRef, pNat), dLag = maxAbsDiff(pRef, pLag);
    double tol = std::max(2.0 * dNat, 1e-3 * dLag);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "control (change one step late) deviates: max|dx| %.3e nm = %.0f x tol", dLag, dLag / tol);
    check(dLag >= 10.0 * tol, buf);
    std::snprintf(buf, sizeof(buf), "10 steps, lambda 1->3 after step 5, positions vs Reference: molink=%.3e native=%.3e tol=%.3e nm",
                  dMol, dNat, tol);
    check(dMol <= tol, buf);
}

static void runCheckpoint(Platform& cuda, const std::string& variant) {
    std::printf("[E %s, checkpoint keeps the parameter value, mixed, DeterministicForces]\n",
                variant.empty() ? "default variant" : variant.c_str());
    TestSystem ts = makeTestSystem(300, 61);
    System sys;
    addCommon(sys, ts, true);
    sys.addForce(makeMF(ts, true, variant, true, 1.0));
    VerletIntegrator integ(0.001);
    Context ctx(sys, integ, cuda, mixedDeterministic);
    ctx.setPositions(ts.positions);
    ctx.setParameter(lambdaName, 2.0);
    std::vector<Vec3> fSaved = ctx.getState(State::Forces, false, restraintMask).getForces();
    std::stringstream checkpoint;
    ctx.createCheckpoint(checkpoint);
    ctx.setParameter(lambdaName, 0.3);
    std::vector<Vec3> fChanged = ctx.getState(State::Forces, false, restraintMask).getForces();
    check(maxAbsDiff(fSaved, fChanged) > 0.0, "control: forces change with lambda 2.0 -> 0.3");
    checkpoint.seekg(0);
    ctx.loadCheckpoint(checkpoint);
    check(ctx.getParameter(lambdaName) == 2.0, "after loadCheckpoint lambda == 2.0");
    double dF = maxAbsDiff(fSaved, ctx.getState(State::Forces, false, restraintMask).getForces());
    check(dF == 0.0, "after loadCheckpoint forces bitwise identical to those at createCheckpoint (max|dF| " + std::to_string(dF) + ")");
}

int main(int argc, char** argv) {
    try {
        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        // 本项目插件目录放最后: 其 registerKernelFactories 需要 CUDA 平台已注册。
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        bool loaded = false;
        for (const auto& dir : dirs)
            for (const std::string& lib : Platform::loadPluginsFromDirectory(dir))
                loaded = loaded || lib.find("OpenMMMOLINKCuda") != std::string::npos;
        check(loaded, "libOpenMMMOLINKCuda.so loaded via plugin protocol");
        Platform& cuda = Platform::getPlatformByName("CUDA");

        runApi(cuda);
        for (const std::string variant : {"", "kokkos"}) {
            for (const char* precision : {"single", "mixed", "double"})
                for (bool periodic : {false, true})
                    runMode(cuda, variant, precision, periodic);
            runUnbound(cuda, variant);
            runTiming(cuda, variant);
            runCheckpoint(cuda, variant);
        }
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_molink_globals_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
