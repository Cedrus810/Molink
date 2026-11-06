// P1-4 GPU 对拍: KokkosForce 在 CUDA 平台上的三方对照(设计文档 §4-P1)。
//
//   Reference + CustomExternalForce   —— 双精度真值
//   CUDA      + CustomExternalForce   —— 原生 CUDA 对照(给出同精度下的"正常差异")
//   CUDA      + KokkosForce           —— 被测
//
// 判据: 被测相对真值的误差 <= max(2 × 同精度原生 CUDA 误差, 该精度下的舍入上界):
//   能量: (N+1)·u_E·E   —— 约束能各项非负, N 项求和(加每项转换一次)的最坏舍入;
//         u_E = 2^-24(single 的 energyBuffer 为 float), 2^-53(mixed/double)。
//   力:   k_max·u_pos·2L + 2^-31 —— 坐标舍入 u_pos·|x| 与最小镜像平移舍入(合计 <= u_pos·2L,
//         L = 坐标/参考位置最大绝对值), 加 2^-32 定点截断(×2 余量);
//         u_pos = 2^-24(single; mixed 也取此值: 实测 mixed+PBC 下 OpenMM 存储包装坐标为 float 级),
//         2^-53(double)。
// 只用"2×原生误差"不够: 原生误差在单精度能量上是 float 累加的随机舍入, 且原生 CEF 在 double 下
// 力误差仍 ~3e-4(2026-10-28 kasuga01 实测), 不是精度模式的噪声基准。
// 约束力放在 force group 1, 比较只取 group 1, 不让 nonbonded 的单精度噪声混进来。
//
// 覆盖: single/mixed/double × 真空/三斜 PBC(带 cutoff, 触发 atom reorder);
//       forces-only / energy-only / both; updateParametersInContext; 500 步动力学后对拍;
//       force group 混组; 多时间步(r-RESPA)积分; checkpoint 回滚与装入新 Context。
//
// 运行(GPU 节点): source env.sh && ./build-k01/cuda-plugin/test_kokkos_force_cuda [native_cuda|kokkos]

#include "KokkosForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/CustomIntegrator.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/NonbondedForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMM;

static std::string restraintVariant;  // 见 main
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

static CustomExternalForce* makeCEF(const TestSystem& ts, bool periodic) {
    CustomExternalForce* cef = periodic
        ? new CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
        : new CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addPerParticleParameter("k");
    cef->addPerParticleParameter("x0");
    cef->addPerParticleParameter("y0");
    cef->addPerParticleParameter("z0");
    for (int i = 0; i < ts.n; ++i)
        cef->addParticle(i, {ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    cef->setForceGroup(restraintGroup);
    return cef;
}

static KokkosForce* makeKF(const TestSystem& ts, bool periodic) {
    KokkosForce* kf = new KokkosForce();
    kf->setVariant(restraintVariant);
    for (int i = 0; i < ts.n; ++i)
        kf->addParticle(ts.xref[i], ts.k[i]);
    kf->setUsesPeriodicBoundaryConditions(periodic);
    kf->setForceGroup(restraintGroup);
    return kf;
}

struct Errors {
    double e, f;
};

static Errors errorsVs(const State& ref, const State& s) {
    return {std::fabs(ref.getPotentialEnergy() - s.getPotentialEnergy()),
            maxAbsDiff(ref.getForces(), s.getForces())};
}

// 被测误差 <= max(2 × 原生误差, 舍入上界)。
static void judge(const std::string& label, const Errors& kok, const Errors& nat, double eBound, double fBound) {
    double eTol = std::max(2.0 * nat.e, eBound);
    double fTol = std::max(2.0 * nat.f, fBound);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s energy |dE| kokkos=%.3e native=%.3e tol=%.3e", label.c_str(), kok.e, nat.e, eTol);
    check(kok.e <= eTol, buf);
    std::snprintf(buf, sizeof(buf), "%s forces max|dF| kokkos=%.3e native=%.3e tol=%.3e", label.c_str(), kok.f, nat.f, fTol);
    check(kok.f <= fTol, buf);
}

static void runMode(Platform& cuda, const std::string& precision, bool periodic) {
    std::printf("[%s, %s]\n", precision.c_str(), periodic ? "triclinic PBC + cutoff" : "vacuum");
    TestSystem ts = makeTestSystem(300, periodic ? 11 : 12);
    std::map<std::string, std::string> props = {{"Precision", precision}};

    System refSys, natSys, kokSys;
    addCommon(refSys, ts, periodic);
    addCommon(natSys, ts, periodic);
    addCommon(kokSys, ts, periodic);
    CustomExternalForce* refCef = makeCEF(ts, periodic);
    CustomExternalForce* natCef = makeCEF(ts, periodic);
    KokkosForce* kf = makeKF(ts, periodic);
    refSys.addForce(refCef);
    natSys.addForce(natCef);
    kokSys.addForce(kf);

    VerletIntegrator iRef(0.001), iNat(0.001), iKok(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, cuda, props);
    Context kokCtx(kokSys, iKok, cuda, props);
    refCtx.setPositions(ts.positions);
    natCtx.setPositions(ts.positions);
    kokCtx.setPositions(ts.positions);

    const double uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53);
    const double uPos = std::ldexp(1.0, precision == "double" ? -53 : -24);
    const double kMax = 2000.0;  // makeTestSystem 的 k 上界; 参数更新后的 k 更小
    double coordMax = 0.0;       // 坐标与参考位置的最大绝对值(动力学后随坐标更新)
    auto updateCoordMax = [&](const std::vector<Vec3>& pos) {
        for (const std::vector<Vec3>* list : {&pos, (const std::vector<Vec3>*) &ts.xref})
            for (const Vec3& v : *list)
                for (int d = 0; d < 3; ++d)
                    coordMax = std::max(coordMax, std::fabs(v[d]) + 0.1);  // +0.1: 参数更新给参考位置加的平移上界
    };
    updateCoordMax(ts.positions);

    auto compareAll = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces, false, restraintMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, restraintMask);
        State sKok = kokCtx.getState(State::Energy | State::Forces, false, restraintMask);
        double eScale = std::max(1.0, std::fabs(sRef.getPotentialEnergy()));
        double fScale = std::max(1.0, maxAbs(sRef.getForces()));
        double eBound = (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = kMax * uPos * 2.0 * coordMax + std::ldexp(1.0, -31);
        judge(tag + " both", errorsVs(sRef, sKok), errorsVs(sRef, sNat), eBound, fBound);

        // forces-only / energy-only 走各自的路径, 结果须与 both 路径的同量一致。
        State fOnly = kokCtx.getState(State::Forces, false, restraintMask);
        State eOnly = kokCtx.getState(State::Energy, false, restraintMask);
        double dF = maxAbsDiff(sKok.getForces(), fOnly.getForces());
        double dE = std::fabs(sKok.getPotentialEnergy() - eOnly.getPotentialEnergy());
        check(dF <= 1e-9 * fScale, tag + " forces-only == both (max|dF| " + std::to_string(dF) + ")");
        check(dE <= 1e-9 * eScale, tag + " energy-only == both (|dE| " + std::to_string(dE) + ")");
    };

    compareAll("initial");

    // 参数更新: 改前 30 个粒子的 k 与参考位置, 走 updateParametersInContext(不 reinitialize)。
    for (int i = 0; i < 30; ++i) {
        Vec3 ref = ts.xref[i] + Vec3(0.1, -0.05, 0.07);
        double k = 500.0 + 10.0 * i;
        refCef->setParticleParameters(i, i, {k, ref[0], ref[1], ref[2]});
        natCef->setParticleParameters(i, i, {k, ref[0], ref[1], ref[2]});
        kf->setParticleParameters(i, ref, k);
    }
    refCef->updateParametersInContext(refCtx);
    natCef->updateParametersInContext(natCtx);
    kf->updateParametersInContext(kokCtx);
    compareAll("after updateParametersInContext");

    // 动力学: 500 步后取被测 Context 的坐标, 三方在同一坐标上重比(PBC+cutoff 下途中会 reorder)。
    kokCtx.setVelocitiesToTemperature(300.0, 5);
    iKok.step(500);
    std::vector<Vec3> pos = kokCtx.getState(State::Positions).getPositions();
    refCtx.setPositions(pos);
    natCtx.setPositions(pos);
    updateCoordMax(pos);
    compareAll("after 500 steps");
}

static const std::map<std::string, std::string> mixedDeterministic = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};

// force group 混组: KokkosForce 与 nonbonded 同组 vs 分两组。
// 力在 CUDA 平台是 2^32 定点整数累加(满足交换律, 无舍入), 混组的总力必须与分组后两组同时求值的总力逐位相等。
// 能量: 组处理出错时差值量级为整个约束能 |E_R|; 双精度累加噪声相对 ~1e-12; 阈值取 1e-6·|E_R|, 落在两者之间。
static void runMixedGroups(Platform& cuda) {
    std::printf("[force group mixing, mixed precision]\n");
    TestSystem ts = makeTestSystem(300, 21);
    System mixSys, sepSys;
    addCommon(mixSys, ts, true);
    addCommon(sepSys, ts, true);
    KokkosForce* kMix = makeKF(ts, true);
    kMix->setForceGroup(0);  // 与 nonbonded 同组
    mixSys.addForce(kMix);
    sepSys.addForce(makeKF(ts, true));  // group 1
    VerletIntegrator i1(0.001), i2(0.001);
    Context mix(mixSys, i1, cuda, mixedDeterministic);
    Context sep(sepSys, i2, cuda, mixedDeterministic);
    mix.setPositions(ts.positions);
    sep.setPositions(ts.positions);

    State sMixAll = mix.getState(State::Energy | State::Forces);
    State sSepAll = sep.getState(State::Energy | State::Forces);
    double dF = maxAbsDiff(sMixAll.getForces(), sSepAll.getForces());
    check(dF <= std::ldexp(1.0, -31), "mixed-group total forces == separated groups total (max|dF| " + std::to_string(dF) + ")");
    double eR = sep.getState(State::Energy, false, restraintMask).getPotentialEnergy();
    double dE = std::fabs(sMixAll.getPotentialEnergy() - sSepAll.getPotentialEnergy());
    check(dE <= 1e-6 * std::fabs(eR), "mixed-group total energy == separated (|dE| " + std::to_string(dE) + ", |E_R| " + std::to_string(eR) + ")");
    // 只求 group 0 时, 混组体系包含约束, 分组体系不包含: 差值应为约束能。
    double e0Mix = mix.getState(State::Energy, false, 1).getPotentialEnergy();
    double e0Sep = sep.getState(State::Energy, false, 1).getPotentialEnergy();
    double dR = std::fabs((e0Mix - e0Sep) - eR);
    check(dR <= 1e-6 * std::fabs(eR), "group-0-only: mixed minus separated == restraint energy (|diff| " + std::to_string(dR) + ")");
}

// r-RESPA 多时间步积分器, 与 openmm/mtsintegrator.py 的 MTSIntegrator 同一算法(两层: 慢组 1 次/步, 快组 nFast 次/步)。
static CustomIntegrator* makeMTS(double dt, int slowGroup, int fastGroup, int nFast) {
    CustomIntegrator* integ = new CustomIntegrator(dt);
    integ->addPerDofVariable("x1", 0);
    integ->addUpdateContextState();
    const std::string fs = "f" + std::to_string(slowGroup), ff = "f" + std::to_string(fastGroup);
    const std::string h = "(dt/" + std::to_string(nFast) + ")";
    integ->addComputePerDof("v", "v+0.5*dt*" + fs + "/m");
    for (int i = 0; i < nFast; ++i) {
        integ->addComputePerDof("v", "v+0.5*" + h + "*" + ff + "/m");
        integ->addComputePerDof("x", "x+" + h + "*v");
        integ->addComputePerDof("x1", "x");
        integ->addConstrainPositions();
        integ->addComputePerDof("v", "v+(x-x1)/" + h);
        integ->addConstrainVelocities();
        integ->addComputePerDof("v", "v+0.5*" + h + "*" + ff + "/m");
    }
    integ->addComputePerDof("v", "v+0.5*dt*" + fs + "/m");
    integ->addConstrainVelocities();
    return integ;
}

// MTS: 约束(慢, group 1, 每步 1 次) + 谐和键(快, group 0, 每步 4 次)。无 nonbonded, 体系为谐振子, 非混沌。
// 对照组: Reference 上把约束错放进快组(每子步都算)。判据: 被测与真值的位置差 <= max(2×原生差, 1e-3×对照差),
// 即落在"原生 CUDA 的正常差异"与"组调度出错的信号"之间; 同时要求对照差 >= 10 倍阈值(测试可判别)。
static void runMTS(Platform& cuda) {
    std::printf("[multiple time step (r-RESPA), mixed precision]\n");
    const int n = 200, steps = 200;
    TestSystem ts = makeTestSystem(n, 22);
    std::vector<Vec3> vel(n);
    std::mt19937 gen(23);
    std::normal_distribution<double> g(0.0, 0.5);
    for (Vec3& v : vel)
        v = Vec3(g(gen), g(gen), g(gen));
    auto build = [&](System& sys, bool kokkos, int restraintGroupHere) {
        for (int i = 0; i < n; ++i)
            sys.addParticle(12.0);
        HarmonicBondForce* bonds = new HarmonicBondForce();
        for (int i = 0; i + 1 < n; i += 2)
            bonds->addBond(i, i + 1, 0.15, 50000.0);
        bonds->setForceGroup(0);
        sys.addForce(bonds);
        Force* r = kokkos ? (Force*) makeKF(ts, false) : (Force*) makeCEF(ts, false);
        r->setForceGroup(restraintGroupHere);
        sys.addForce(r);
    };
    auto run = [&](System& sys, Platform& platform, const std::map<std::string, std::string>& props) {
        std::unique_ptr<CustomIntegrator> integ(makeMTS(0.004, 1, 0, 4));
        Context ctx(sys, *integ, platform, props);
        ctx.setPositions(ts.positions);
        ctx.setVelocities(vel);
        integ->step(steps);
        return ctx.getState(State::Positions).getPositions();
    };
    System refSys, natSys, kokSys, wrongSys;
    build(refSys, false, 1);
    build(natSys, false, 1);
    build(kokSys, true, 1);
    build(wrongSys, false, 0);
    std::map<std::string, std::string> none;
    std::vector<Vec3> pRef = run(refSys, Platform::getPlatformByName("Reference"), none);
    std::vector<Vec3> pNat = run(natSys, cuda, mixedDeterministic);
    std::vector<Vec3> pKok = run(kokSys, cuda, mixedDeterministic);
    std::vector<Vec3> pWrong = run(wrongSys, Platform::getPlatformByName("Reference"), none);
    double dKok = maxAbsDiff(pRef, pKok), dNat = maxAbsDiff(pRef, pNat), dWrong = maxAbsDiff(pRef, pWrong);
    char buf[256];
    double tol = std::max(2.0 * dNat, 1e-3 * dWrong);
    // 对照偏离须远大于通过阈值(>= 10 倍), 否则本测试分不出组调度错误。
    std::snprintf(buf, sizeof(buf), "control (restraint wrongly in fast group) deviates: max|dx| %.3e nm = %.0f x tol", dWrong, dWrong / tol);
    check(dWrong >= 10.0 * tol, buf);
    std::snprintf(buf, sizeof(buf), "MTS %d steps positions vs Reference: kokkos=%.3e native=%.3e tol=%.3e nm", steps, dKok, dNat, tol);
    check(dKok <= tol, buf);
}

// checkpoint: 同一 Context 回滚、以及装入全新 Context 后, 继续积分的轨迹必须逐位一致(DeterministicForces)。
static void runCheckpoint(Platform& cuda) {
    std::printf("[checkpoint, mixed precision, DeterministicForces]\n");
    TestSystem ts = makeTestSystem(300, 24);
    for (bool kokkos : {false, true}) {
        const char* who = kokkos ? "KokkosForce" : "native CEF (control)";
        System sys;
        addCommon(sys, ts, true);
        sys.addForce(kokkos ? (Force*) makeKF(ts, true) : (Force*) makeCEF(ts, true));
        VerletIntegrator integ(0.001);
        Context ctx(sys, integ, cuda, mixedDeterministic);
        ctx.setPositions(ts.positions);
        ctx.setVelocitiesToTemperature(300.0, 7);
        integ.step(100);
        std::stringstream checkpoint;
        ctx.createCheckpoint(checkpoint);
        integ.step(100);
        std::vector<Vec3> pA = ctx.getState(State::Positions).getPositions();

        checkpoint.seekg(0);
        ctx.loadCheckpoint(checkpoint);
        integ.step(100);
        std::vector<Vec3> pB = ctx.getState(State::Positions).getPositions();
        double dSame = maxAbsDiff(pA, pB);
        check(dSame == 0.0, std::string(who) + ": restore into same Context, 100 steps bitwise identical (max|dx| " + std::to_string(dSame) + ")");

        VerletIntegrator integ2(0.001);
        Context ctx2(sys, integ2, cuda, mixedDeterministic);
        checkpoint.seekg(0);
        ctx2.loadCheckpoint(checkpoint);
        integ2.step(100);
        std::vector<Vec3> pC = ctx2.getState(State::Positions).getPositions();
        double dNew = maxAbsDiff(pA, pC);
        check(dNew == 0.0, std::string(who) + ": restore into new Context, 100 steps bitwise identical (max|dx| " + std::to_string(dNew) + ")");
    }
}

int main(int argc, char** argv) {
    // 可选参数: 约束后端的变体(MOLINKForce::setVariant); 不给 = CUDA 平台默认(2026-11-02 起 native_cuda)。
    // 不打印, 以便不同变体的输出可以与旧日志全文对比。
    if (argc > 1)
        restraintVariant = argv[1];
    try {
        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        // 本项目插件目录放最后: 其 registerKernelFactories 需要 CUDA 平台已注册。
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        bool kokkosLoaded = false;
        for (const auto& dir : dirs)
            for (const std::string& lib : Platform::loadPluginsFromDirectory(dir))
                kokkosLoaded = kokkosLoaded || lib.find("OpenMMMOLINKCuda") != std::string::npos;
        check(kokkosLoaded, "libOpenMMMOLINKCuda.so loaded via plugin protocol");

        Platform& cuda = Platform::getPlatformByName("CUDA");
        check(cuda.supportsKernels({"CalcMOLINKForce"}), "CUDA platform has CalcMOLINKForce factory");
        for (const char* precision : {"single", "mixed", "double"})
            for (bool periodic : {false, true})
                runMode(cuda, precision, periodic);
        runMixedGroups(cuda);
        runMTS(cuda);
        runCheckpoint(cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_kokkos_force_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
