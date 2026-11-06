// 通用 C ABI 装载器 MOLINKForce("abi.module") 的验收(docs/ABI_MODULE_LOADER_DESIGN.md §4 步 3)。
// 被测模块: sdk/examples/abi_probe(用到标准缓冲区表的全部六项: positions / forces / energy / particle_params /
// globals / box)。物理: U = s * sum_i 0.5 k_i |D_i|^2, 周期体系用 box 做最小镜像; s 是全局参数 "s"。
//
//   Reference + CustomExternalForce "s*0.5*k*periodicdistance(...)^2"   —— 双精度真值
//   CUDA      + 同一 CEF                                                 —— 原生 CUDA 对照
//   CUDA      + MOLINKForce("abi.module")                                —— 被测
//
// 判据: 误差 <= max(2 × 原生误差, 舍入上界), 上界按模块的 float 坐标 / 力推(同 test_tool_s_cuda.cpp):
//   力:   每分量 F = -s k (x_f - x0), |x_f - x| <= u|x| <= uL; 结果舍入到 float(u|F|); 定点截断 2^-31:
//         s·k_max·u·L + u·max|F_ref| + 2^-31。最小镜像在 double 里算, 不加误差。
//   能量: 一阶 |dE| <= Σ_c |F_c|·u·|x_c| <= u·L·Σ|F_ref,c|; 加 energyBuffer 累加舍入 (N+1)·u_E·E。
//   u = 2^-24(模块的 float), u_E 随精度(single 2^-24, 其余 2^-53)。L = 坐标与参考位置的最大绝对值。
// 检查点: s 默认值、setParameter 后、updateParametersInContext 后(每粒子参数重新上传)、500 步后(周期体系里
// 途中会 reorder, 模块拿未折回坐标 + box)。另测: create JSON 里参数名不符时建 Context 报错; 接口误用报错。
//
// 表(§2.9, runTables): abi_probe 带一维表 w 与每粒子参数 g, U = s·Σ 0.5 k_i w[g_i] |D_i|^2。对照用 CustomCVForce
// (路径 B 现在就是这么用表的): 按 g 分组, 每组一个 CEF 作 CV E_g, 表达式 s*(w(0)*E0 + w(1)*E1 + w(2)*E2),
// w 为 Discrete1DFunction; 改表 = setFunctionParameters + CustomCVForce::updateParametersInContext。判据同上,
// k_max 换成 k_max·w_max。另: 动力学中途改表, 判据仿 test_molink_globals_cuda 的 [D](对照 = 晚一步改)。
//
// CPU / Reference 平台(runHostPlatform, §2.10 宿主中转实现): 同一模块在这两个平台上对照 Reference CEF / 同平台 CEF,
// 判据同上(u_E = 2^-53, 宿主平台算 double)。
// 能量最小化的 CPU 兜底(runMinimize): OpenMM 8.5 的 CommonMinimizeKernel 在 GPU 能量溢出 float 时另建 CPU Context。
// 用一个常数能量 1e39 的 CustomExternalForce 触发它(GPU 上 float 溢出, CPU 上按 double 有限、力为 0): abi.module 须能
// minimize; 对照: 不带 MOLINKForce 时 OpenMM 自己的兜底能 minimize; abi.tool_s(没有 CPU 实现)在同一输入上须报
// "no CPU implementation"(证明确实另建了 CPU Context); 没有 trigger 时 abi.tool_s 能 minimize(证明不溢出就不兜底)。
//
// 运行(GPU 节点): MOLINK_ABI_PROBE_LIB=<libmolink_abi_probe_cuda.so> ./test_abi_module_cuda

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/LocalEnergyMinimizer.h"
#include "openmm/NonbondedForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/CustomCVForce.h"
#include "openmm/TabulatedFunction.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;
static std::string probeLib, toolSLib;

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

static double sumAbs(const std::vector<Vec3>& a) {
    double s = 0;
    for (const Vec3& v : a)
        s += std::fabs(v[0]) + std::fabs(v[1]) + std::fabs(v[2]);
    return s;
}

static const Vec3 boxA(3.2, 0, 0), boxB(0.4, 3.4, 0), boxC(0.5, 0.6, 3.6);
static const int group = 1, groupMask = 1 << group;

struct TestSystem {
    std::vector<Vec3> positions, xref;
    std::vector<double> k;
    int n;
};

static TestSystem makeTestSystem(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0), refDist(-0.8, 0.8), kDist(100.0, 2000.0);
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

static CustomExternalForce* makeCEF(const TestSystem& ts, bool periodic, double s) {
    CustomExternalForce* cef = new CustomExternalForce(periodic ? "s*0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2"
                                                                : "s*0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addGlobalParameter("s", s);
    for (const char* p : {"k", "x0", "y0", "z0"})
        cef->addPerParticleParameter(p);
    for (int i = 0; i < ts.n; ++i)
        cef->addParticle(i, {ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    cef->setForceGroup(group);
    return cef;
}

static MOLINKForce* makeProbe(const TestSystem& ts, double s, const std::vector<std::string>& params = {"k", "x0", "y0", "z0"}) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(probeLib);
    f->setModuleConfig("{\"note\": \"abi_probe ignores config\"}");
    for (const std::string& p : params)
        f->addPerParticleParameter(p);
    f->addGlobalParameter("s", s);
    for (int i = 0; i < ts.n; ++i)
        f->addParticle({ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    f->setForceGroup(group);
    return f;
}

struct Errors {
    double e, f;
};

static Errors errorsVs(const State& ref, const State& s) {
    return {std::fabs(ref.getPotentialEnergy() - s.getPotentialEnergy()), maxAbsDiff(ref.getForces(), s.getForces())};
}

static void judge(const std::string& label, const Errors& got, const Errors& nat, double eBound, double fBound) {
    double eTol = std::max(2.0 * nat.e, eBound), fTol = std::max(2.0 * nat.f, fBound);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s energy |dE| module=%.3e native=%.3e tol=%.3e", label.c_str(), got.e, nat.e, eTol);
    check(got.e <= eTol, buf);
    std::snprintf(buf, sizeof(buf), "%s forces max|dF| module=%.3e native=%.3e tol=%.3e", label.c_str(), got.f, nat.f, fTol);
    check(got.f <= fTol, buf);
}

static void runMode(Platform& cuda, const std::string& precision, bool periodic) {
    std::printf("[%s, %s]\n", precision.c_str(), periodic ? "triclinic PBC + cutoff" : "vacuum");
    TestSystem ts = makeTestSystem(300, periodic ? 11 : 12);
    std::map<std::string, std::string> props = {{"Precision", precision}};
    System refSys, natSys, molSys;
    addCommon(refSys, ts, periodic);
    addCommon(natSys, ts, periodic);
    addCommon(molSys, ts, periodic);
    CustomExternalForce* refCef = makeCEF(ts, periodic, 0.7);
    CustomExternalForce* natCef = makeCEF(ts, periodic, 0.7);
    MOLINKForce* probe = makeProbe(ts, 0.7);
    refSys.addForce(refCef);
    natSys.addForce(natCef);
    molSys.addForce(probe);
    VerletIntegrator iRef(0.001), iNat(0.001), iMol(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, cuda, props);
    Context molCtx(molSys, iMol, cuda, props);
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setPositions(ts.positions);

    const double u = std::ldexp(1.0, -24), uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53), kMax = 2000.0;
    double coordMax = 0.0;
    auto updateCoordMax = [&](const std::vector<Vec3>& pos) {
        for (const std::vector<Vec3>* list : {&pos, (const std::vector<Vec3>*) &ts.xref})
            for (const Vec3& v : *list)
                for (int d = 0; d < 3; ++d)
                    coordMax = std::max(coordMax, std::fabs(v[d]) + 0.1);  // +0.1: 参数更新给参考位置加的平移上界
    };
    updateCoordMax(ts.positions);
    double s = 0.7;
    auto compareAll = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sMol = molCtx.getState(State::Energy | State::Forces, false, groupMask);
        double eBound = u * coordMax * sumAbs(sRef.getForces()) + (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = s * kMax * u * coordMax + u * maxAbs(sRef.getForces()) + std::ldexp(1.0, -31);
        judge(tag, errorsVs(sRef, sMol), errorsVs(sRef, sNat), eBound, fBound);
    };

    compareAll("s=0.7 (default)");
    s = 2.5;
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setParameter("s", s);
    compareAll("after setParameter s=2.5");
    for (int i = 0; i < 30; ++i) {
        Vec3 r = ts.xref[i] + Vec3(0.1, -0.05, 0.07);
        double k = 500.0 + 10.0 * i;
        refCef->setParticleParameters(i, i, {k, r[0], r[1], r[2]});
        natCef->setParticleParameters(i, i, {k, r[0], r[1], r[2]});
        probe->setParticleParameters(i, {k, r[0], r[1], r[2]});
    }
    refCef->updateParametersInContext(refCtx);
    natCef->updateParametersInContext(natCtx);
    probe->updateParametersInContext(molCtx);
    compareAll("after updateParametersInContext");
    molCtx.setVelocitiesToTemperature(300.0, 5);
    iMol.step(500);
    std::vector<Vec3> pos = molCtx.getState(State::Positions).getPositions();
    refCtx.setPositions(pos);
    natCtx.setPositions(pos);
    updateCoordMax(pos);
    compareAll("after 500 steps");
}

// ---- 表(§2.9) ----
static const int numGroups = 3;
static const std::vector<double> w0 = {0.5, 1.0, 2.0}, w1 = {1.5, 0.25, 3.0};

static CustomCVForce* makeTableRef(const TestSystem& ts, bool periodic, double s) {
    CustomCVForce* cv = new CustomCVForce("s*(w(0)*E0 + w(1)*E1 + w(2)*E2)");
    cv->addGlobalParameter("s", s);
    for (int g = 0; g < numGroups; ++g) {
        CustomExternalForce* e = new CustomExternalForce(periodic ? "0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2"
                                                                  : "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
        for (const char* p : {"k", "x0", "y0", "z0"})
            e->addPerParticleParameter(p);
        for (int i = g; i < ts.n; i += numGroups)
            e->addParticle(i, {ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
        cv->addCollectiveVariable("E" + std::to_string(g), e);
    }
    cv->addTabulatedFunction("w", new Discrete1DFunction(w0));
    cv->setForceGroup(group);
    return cv;
}

static MOLINKForce* makeTableProbe(const TestSystem& ts, double s) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(probeLib);
    for (const char* p : {"k", "x0", "y0", "z0", "g"})
        f->addPerParticleParameter(p);
    f->addGlobalParameter("s", s);
    f->setTableValues(f->addTable("w", {numGroups}), w0);
    for (int i = 0; i < ts.n; ++i)
        f->addParticle({ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2], (double) (i % numGroups)});
    f->setForceGroup(group);
    return f;
}

static void setRefTable(CustomCVForce& cv, Context& ctx, const std::vector<double>& w) {
    dynamic_cast<Discrete1DFunction&>(cv.getTabulatedFunction(0)).setFunctionParameters(w);
    cv.updateParametersInContext(ctx);
}

static void runTables(Platform& cuda, const std::string& precision, bool periodic) {
    std::printf("[table, %s, %s]\n", precision.c_str(), periodic ? "triclinic PBC + cutoff" : "vacuum");
    TestSystem ts = makeTestSystem(300, periodic ? 13 : 14);
    std::map<std::string, std::string> props = {{"Precision", precision}};
    System refSys, natSys, molSys;
    addCommon(refSys, ts, periodic);
    addCommon(natSys, ts, periodic);
    addCommon(molSys, ts, periodic);
    CustomCVForce* refCv = makeTableRef(ts, periodic, 0.7);
    CustomCVForce* natCv = makeTableRef(ts, periodic, 0.7);
    MOLINKForce* probe = makeTableProbe(ts, 0.7);
    refSys.addForce(refCv);
    natSys.addForce(natCv);
    molSys.addForce(probe);
    VerletIntegrator iRef(0.001), iNat(0.001), iMol(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, cuda, props);
    Context molCtx(molSys, iMol, cuda, props);
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setPositions(ts.positions);
    const double u = std::ldexp(1.0, -24), uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53);
    const double kMax = 2000.0 * 3.0, s = 0.7;  // k 上界 × 两张表里 w 的最大值
    double coordMax = 0.0;
    auto updateCoordMax = [&](const std::vector<Vec3>& pos) {
        for (const std::vector<Vec3>* list : {&pos, (const std::vector<Vec3>*) &ts.xref})
            for (const Vec3& v : *list)
                for (int d = 0; d < 3; ++d)
                    coordMax = std::max(coordMax, std::fabs(v[d]));
    };
    updateCoordMax(ts.positions);
    auto compareAll = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sMol = molCtx.getState(State::Energy | State::Forces, false, groupMask);
        double eBound = u * coordMax * sumAbs(sRef.getForces()) + (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = s * kMax * u * coordMax + u * maxAbs(sRef.getForces()) + std::ldexp(1.0, -31);
        judge(tag, errorsVs(sRef, sMol), errorsVs(sRef, sNat), eBound, fBound);
    };
    compareAll("table w0");
    setRefTable(*refCv, refCtx, w1);
    setRefTable(*natCv, natCtx, w1);
    probe->setTableValues(0, w1);
    probe->updateParametersInContext(molCtx);
    compareAll("after table update to w1");
    molCtx.setVelocitiesToTemperature(300.0, 5);
    iMol.step(500);
    std::vector<Vec3> pos = molCtx.getState(State::Positions).getPositions();
    refCtx.setPositions(pos);
    natCtx.setPositions(pos);
    updateCoordMax(pos);
    compareAll("after 500 steps");
}

static void runTableTiming(Platform& cuda) {
    std::printf("[table update mid-run, mixed, DeterministicForces, Verlet 1 fs, 10 steps, w0 -> w1 after step 5]\n");
    TestSystem ts = makeTestSystem(300, 15);
    std::vector<Vec3> vel(ts.n);
    std::mt19937 gen(16);
    std::normal_distribution<double> gauss(0.0, 0.5);
    for (Vec3& v : vel)
        v = Vec3(gauss(gen), gauss(gen), gauss(gen));
    const std::map<std::string, std::string> det = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};
    auto run = [&](bool molink, Platform& platform, const std::map<std::string, std::string>& props, int changeAfter) {
        System sys;
        addCommon(sys, ts, false);
        CustomCVForce* cv = nullptr;
        MOLINKForce* mf = nullptr;
        if (molink)
            sys.addForce(mf = makeTableProbe(ts, 1.0));
        else
            sys.addForce(cv = makeTableRef(ts, false, 1.0));
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, platform, props);
        ctx.setPositions(ts.positions);
        ctx.setVelocities(vel);
        integ.step(changeAfter);
        if (molink) {
            mf->setTableValues(0, w1);
            mf->updateParametersInContext(ctx);
        }
        else
            setRefTable(*cv, ctx, w1);
        integ.step(10 - changeAfter);
        return ctx.getState(State::Positions).getPositions();
    };
    std::map<std::string, std::string> none;
    std::vector<Vec3> pRef = run(false, Platform::getPlatformByName("Reference"), none, 5);
    std::vector<Vec3> pNat = run(false, cuda, det, 5), pMol = run(true, cuda, det, 5), pLag = run(true, cuda, det, 6);
    double dMol = maxAbsDiff(pRef, pMol), dNat = maxAbsDiff(pRef, pNat), dLag = maxAbsDiff(pRef, pLag);
    double tol = std::max(2.0 * dNat, 1e-3 * dLag);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "control (table changed one step late) deviates: max|dx| %.3e nm = %.0f x tol", dLag, dLag / tol);
    check(dLag >= 10.0 * tol, buf);
    std::snprintf(buf, sizeof(buf), "positions vs Reference: module=%.3e native=%.3e tol=%.3e nm", dMol, dNat, tol);
    check(dMol <= tol, buf);
}

// ---- CPU / Reference 平台(§2.10) ----
static void runHostPlatform(const std::string& platformName, bool periodic) {
    std::printf("[host staging on %s, %s]\n", platformName.c_str(), periodic ? "triclinic PBC + cutoff" : "vacuum");
    TestSystem ts = makeTestSystem(300, periodic ? 17 : 18);
    Platform& host = Platform::getPlatformByName(platformName);
    System refSys, natSys, molSys;
    addCommon(refSys, ts, periodic);
    addCommon(natSys, ts, periodic);
    addCommon(molSys, ts, periodic);
    CustomExternalForce* refCef = makeCEF(ts, periodic, 0.7);
    CustomExternalForce* natCef = makeCEF(ts, periodic, 0.7);
    MOLINKForce* probe = makeProbe(ts, 0.7);
    refSys.addForce(refCef);
    natSys.addForce(natCef);
    molSys.addForce(probe);
    VerletIntegrator iRef(0.001), iNat(0.001), iMol(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, host);
    Context molCtx(molSys, iMol, host);
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setPositions(ts.positions);
    const double u = std::ldexp(1.0, -24), uEnergy = std::ldexp(1.0, -53), kMax = 2000.0;
    double coordMax = 0.0, s = 0.7;
    for (const std::vector<Vec3>* list : {&ts.positions, &ts.xref})
        for (const Vec3& v : *list)
            for (int d = 0; d < 3; ++d)
                coordMax = std::max(coordMax, std::fabs(v[d]) + 0.1);
    auto compareAll = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, groupMask);
        State sMol = molCtx.getState(State::Energy | State::Forces, false, groupMask);
        double eBound = u * coordMax * sumAbs(sRef.getForces()) + (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = s * kMax * u * coordMax + u * maxAbs(sRef.getForces()) + std::ldexp(1.0, -31);
        judge(tag, errorsVs(sRef, sMol), errorsVs(sRef, sNat), eBound, fBound);
    };
    compareAll("s=0.7 (default)");
    s = 2.5;
    for (Context* c : {&refCtx, &natCtx, &molCtx})
        c->setParameter("s", s);
    compareAll("after setParameter s=2.5");
    for (int i = 0; i < 30; ++i) {
        Vec3 r = ts.xref[i] + Vec3(0.1, -0.05, 0.07);
        double k = 500.0 + 10.0 * i;
        refCef->setParticleParameters(i, i, {k, r[0], r[1], r[2]});
        natCef->setParticleParameters(i, i, {k, r[0], r[1], r[2]});
        probe->setParticleParameters(i, {k, r[0], r[1], r[2]});
    }
    refCef->updateParametersInContext(refCtx);
    natCef->updateParametersInContext(natCtx);
    probe->updateParametersInContext(molCtx);
    compareAll("after updateParametersInContext");
}

// ---- 能量最小化的 CPU 兜底(§2.10) ----
// 50 个 LJ 粒子(真空, group 0)。trigger: 能量为全局参数 big = 1e39 的 CustomExternalForce(group 2, 力为 0)。GPU mixed 精度下
// 它按 float 算成 inf, CommonMinimizeKernel 于是改用 CPU Context(evaluateCpu); CPU 平台对 CustomExternalForce 用
// Reference 实现(double), 1e39 有限, 所以兜底能算下去。(2026-11-04 先用两粒子重叠作 trigger: CPU 平台的 nonbonded
// 也按 float 算, 力 ~2.5e46 同样溢出, OpenMM 自己报 "infinite or NaN", 测不到本实现, 故改。)
// 能量只看 group 0(LJ)与 group 1(被测 Force)。
// 判据: trigger 打开时 L-BFGS 看到的能量里有 1e39 常数, double 的相对精度约 1e-16, 1e23 以下的变化都看不见, 所以能量
// 不会下降(2026-11-04 实测: 不带 MOLINKForce 的对照同样 1.0156e6 -> 1.0156e6、不报错)。因此对 trigger 的情形只要求
// 不报错、且结果与不带 MOLINKForce 的对照相同; "能量下降"只对没有 trigger 的对照要求。
static const int minimizeMask = (1 << 0) | (1 << 1);

static System* minimizeSystem(bool trigger, std::vector<Vec3>& positions) {
    std::mt19937 gen(91);
    std::uniform_real_distribution<double> unit(0.0, 1.5);
    System* sys = new System();
    NonbondedForce* nb = new NonbondedForce();
    positions.clear();
    for (int i = 0; i < 50; ++i) {
        sys->addParticle(12.0);
        nb->addParticle(0.0, 0.3, 1.0);
        positions.push_back(Vec3(unit(gen), unit(gen), unit(gen)));
    }
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys->addForce(nb);
    if (trigger) {
        // 常数放进全局参数: 直接写 "1e39" 会被 CUDA 编进 kernel 成 float 字面量, 编译报 "floating constant is out of range"。
        CustomExternalForce* t = new CustomExternalForce("big");
        t->addGlobalParameter("big", 1e39);
        t->addParticle(0, {});
        t->setForceGroup(2);
        sys->addForce(t);
    }
    return sys;
}

static std::string tryMinimize(Platform& cuda, Force* extra, bool trigger, double& eBefore, double& eAfter) {
    std::vector<Vec3> pos;
    std::unique_ptr<System> sys(minimizeSystem(trigger, pos));
    if (extra != nullptr) {
        extra->setForceGroup(1);
        sys->addForce(extra);
    }
    VerletIntegrator integ(0.001);
    Context ctx(*sys, integ, cuda, {{"Precision", "mixed"}});
    ctx.setPositions(pos);
    eBefore = ctx.getState(State::Energy, false, minimizeMask).getPotentialEnergy();
    try {
        LocalEnergyMinimizer::minimize(ctx, 10.0, 200);
    }
    catch (const OpenMMException& e) {
        return e.what();
    }
    eAfter = ctx.getState(State::Energy, false, minimizeMask).getPotentialEnergy();
    return "";
}

static void runMinimize(Platform& cuda) {
    std::printf("[minimize, CUDA mixed: CPU fallback when the GPU energy overflows]\n");
    std::vector<Vec3> pos;
    std::unique_ptr<System> unused(minimizeSystem(false, pos));
    TestSystem ts;
    ts.n = 50;
    ts.positions = pos;
    for (int i = 0; i < ts.n; ++i) {
        ts.xref.push_back(pos[i] + Vec3(0.05, 0, 0));
        ts.k.push_back(500.0);
    }
    auto toolS = [&]() {
        MOLINKForce* f = new MOLINKForce("abi.tool_s");
        f->setModuleLibrary(toolSLib);
        for (int i = 0; i < ts.n; ++i)
            f->addParticle({ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
        return f;
    };
    auto report = [&](const std::string& what, const std::string& msg, double e0, double e1) {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s: E(groups 0,1) %.4e -> %.4e", what.c_str(), e0, e1);
        check(msg.empty() && std::isfinite(e1) && e1 < e0, buf + (msg.empty() ? std::string() : " (" + msg + ")"));
    };
    double e0 = 0, e1 = 0, c0 = 0, c1 = 0;
    std::string control = tryMinimize(cuda, nullptr, true, c0, c1);
    std::printf("  [INFO] control: no MOLINKForce, trigger on: %s E(groups 0,1) %.4e -> %.4e\n",
                control.empty() ? "minimize returned," : ("threw (" + control + "),").c_str(), c0, c1);
    std::string msg;
    msg = tryMinimize(cuda, toolS(), true, e0, e1);
    check(msg.find("has no CPU implementation") != std::string::npos,
          "control: abi.tool_s (no CPU implementation) with trigger fails, so the minimizer built a CPU Context (" + msg + ")");
    msg = tryMinimize(cuda, toolS(), false, e0, e1);
    report("control: abi.tool_s without trigger minimizes (no CPU fallback)", msg, e0, e1);
    msg = tryMinimize(cuda, makeProbe(ts, 1.0), true, e0, e1);
    {
        char buf[320];
        std::snprintf(buf, sizeof(buf), "abi.module with trigger: minimize goes through the CPU fallback without error, "
                      "behaving like the control without MOLINKForce: E(groups 0,1) %.4e -> %.4e (control %.4e -> %.4e)", e0, e1, c0, c1);
        // 被测这一组里多了模块自己的能量(约 31 kJ/mol), 所以不比数值, 只比行为: 都不报错, 能量动没动与对照一致。
        check(msg.empty() && control.empty() && ((e1 == e0) == (c1 == c0)),
              buf + (msg.empty() ? std::string() : " (" + msg + ")"));
    }
    MOLINKForce* restraint = new MOLINKForce("kokkos.restraint");
    for (int i = 0; i < ts.n; ++i)
        restraint->addParticle({ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    msg = tryMinimize(cuda, restraint, true, e0, e1);
    std::printf("  [INFO] kokkos.restraint with trigger: %s\n", msg.empty() ? "minimized" : msg.c_str());
}

static void expectThrow(const std::string& what, const std::string& needle, const std::function<void()>& fn) {
    std::string msg;
    try {
        fn();
    }
    catch (const OpenMMException& e) {
        msg = e.what();
    }
    check(!msg.empty() && msg.find(needle) != std::string::npos, what + " (" + msg + ")");
}

static void runErrors(Platform& cuda) {
    std::printf("[errors]\n");
    TestSystem ts = makeTestSystem(20, 31);
    // 报错里要带模块经可选符号 molink_module_create_error() 给出的原因(docs/ABI_MODULE_LOADER_DESIGN.md §2.5)。
    expectThrow("module rejects per-particle names that do not match (create JSON reaches the module, reason reported)",
                "molink_module_create failed for " + probeLib + ": per_particle must be [k, x0, y0, z0]", [&] {
                    System sys;
                    addCommon(sys, ts, false);
                    sys.addForce(makeProbe(ts, 1.0, {"k", "x", "y", "z"}));
                    VerletIntegrator integ(0.001);
                    Context ctx(sys, integ, cuda);
                });
    expectThrow("addPerParticleParameter after addParticle rejected", "before addParticle", [&] {
        MOLINKForce f("abi.module");
        f.addPerParticleParameter("k");
        f.addParticle({1.0});
        f.addPerParticleParameter("x0");
    });
    expectThrow("addPerParticleParameter on a backend with fixed parameters rejected", "only for 'abi.module'", [&] {
        MOLINKForce f("kokkos.restraint");
        f.addPerParticleParameter("k");
    });
    expectThrow("addTable on a backend other than abi.module rejected", "only for 'abi.module'", [&] {
        MOLINKForce f("kokkos.restraint");
        f.addTable("w", {3});
    });
    expectThrow("setTableValues with the wrong length rejected", "expects 3 values, got 2", [&] {
        MOLINKForce f("abi.module");
        f.setTableValues(f.addTable("w", {3}), {1.0, 2.0});
    });
    expectThrow("table added after the Context was created rejected at updateParametersInContext", "added or reshaped", [&] {
        System sys;
        addCommon(sys, ts, false);
        MOLINKForce* f = makeTableProbe(ts, 1.0);
        sys.addForce(f);
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, cuda);
        f->addTable("extra", {2});
        f->updateParametersInContext(ctx);
    });
    expectThrow("missing module library rejected", "setModuleLibrary", [&] {
        System sys;
        addCommon(sys, ts, false);
        MOLINKForce* f = new MOLINKForce("abi.module");
        sys.addForce(f);
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, cuda);
    });
}

int main() {
    const char* lib = std::getenv("MOLINK_ABI_PROBE_LIB");
    if (lib == nullptr) {
        std::printf("set MOLINK_ABI_PROBE_LIB\n");
        return 2;
    }
    probeLib = lib;
    if (const char* t = std::getenv("MOLINK_TOOL_S_CUDA_LIB"))
        toolSLib = t;
    try {
        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        bool loaded = false;
        for (const auto& dir : dirs)
            for (const std::string& l : Platform::loadPluginsFromDirectory(dir))
                loaded = loaded || l.find("OpenMMMOLINKCuda") != std::string::npos;
        check(loaded, "libOpenMMMOLINKCuda.so loaded via plugin protocol");
        Platform& cuda = Platform::getPlatformByName("CUDA");
        for (const char* precision : {"single", "mixed", "double"})
            for (bool periodic : {false, true})
                runMode(cuda, precision, periodic);
        runErrors(cuda);
        for (const char* precision : {"single", "mixed", "double"})
            for (bool periodic : {false, true})
                runTables(cuda, precision, periodic);
        runTableTiming(cuda);
        for (const char* platformName : {"CPU", "Reference"})
            for (bool periodic : {false, true})
                runHostPlatform(platformName, periodic);
        runMinimize(cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_abi_module_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
