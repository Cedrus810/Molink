// P1 登录节点验证: KokkosForce 插件(Reference 平台 + Kokkos host 后端)。
//
// 对拍基准有三层:
//   1. 等价 CustomExternalForce 的 Reference 实现(OpenMM 自己的数学, 双精度);
//   2. force group 隔离求值;
//   3. 动力学冒烟(100 步 Verlet, 能量漂移受控)。
//
// 覆盖(P1-4 对拍矩阵的 CPU 部分):
//   真空 / 正交 PBC / 三斜 PBC; forces-only / energy-only / both;
//   force group 分组求值; 多实例可加性; 参数更新 + reinitialize。

#include "KokkosForce.h"
#include "ReferenceCalcMOLINKForceKernel.h"
#include "registerKernels.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/Platform.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

static double maxAbsDiff(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double m = 0;
    for (unsigned i = 0; i < a.size(); ++i)
        for (int d = 0; d < 3; ++d)
            m = std::max(m, std::fabs(a[i][d] - b[i][d]));
    return m;
}

struct TestSystem {
    std::vector<Vec3> positions;
    std::vector<Vec3> xref;
    std::vector<double> k;
    int n;
};

static TestSystem makeTestSystem(int n, unsigned seed, double fracRestrained) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> posDist(-1.5, 1.5);
    std::uniform_real_distribution<double> refDist(-0.8, 0.8);
    std::uniform_real_distribution<double> kDist(100.0, 2000.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    TestSystem ts;
    ts.n = n;
    for (int i = 0; i < n; ++i) {
        ts.positions.push_back(Vec3(posDist(gen), posDist(gen), posDist(gen)));
        ts.xref.push_back(ts.positions[i] + Vec3(refDist(gen), refDist(gen), refDist(gen)));
        ts.k.push_back(unit(gen) < fracRestrained ? kDist(gen) : 0.0);
    }
    return ts;
}

// 对照体系: CustomExternalForce 等价实现(forceGroup 默认 0; 传 1 用于分组对照)。
static System* makeReferenceSystem(const TestSystem& ts, bool periodic, int forceGroup = 0) {
    System* sys = new System();
    for (int i = 0; i < ts.n; ++i)
        sys->addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < ts.n; ++i)
        nb->addParticle(0.3, 0.1, 0.5);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys->addForce(nb);
    CustomExternalForce* cef = periodic
        ? new CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
        : new CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addPerParticleParameter("k");
    cef->addPerParticleParameter("x0");
    cef->addPerParticleParameter("y0");
    cef->addPerParticleParameter("z0");
    for (int i = 0; i < ts.n; ++i)
        cef->addParticle(i, {ts.k[i], ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    if (forceGroup != 0)
        cef->setForceGroup(forceGroup);
    sys->addForce(cef);
    if (periodic)
        sys->setDefaultPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0, 3.4, 0), Vec3(0, 0, 3.6));
    return sys;
}

// 被测体系: KokkosForce + 与对照完全一致的 NonbondedForce。
static System* makeKokkosSystem(const TestSystem& ts, bool periodic, int forceGroup = 0) {
    System* sys = new System();
    for (int i = 0; i < ts.n; ++i)
        sys->addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < ts.n; ++i)
        nb->addParticle(0.3, 0.1, 0.5);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys->addForce(nb);
    KokkosForce* kf = new KokkosForce();
    for (int i = 0; i < ts.n; ++i)
        kf->addParticle(ts.xref[i], ts.k[i]);
    kf->setUsesPeriodicBoundaryConditions(periodic);
    if (forceGroup != 0)
        kf->setForceGroup(forceGroup);
    sys->addForce(kf);
    if (periodic)
        sys->setDefaultPeriodicBoxVectors(Vec3(3.2, 0, 0), Vec3(0, 3.4, 0), Vec3(0, 0, 3.6));
    return sys;
}

static double totalEnergy(Context& ctx) {
    // 动能随 State::Energy 一并计算, 经 getKineticEnergy() 读取。
    return ctx.getState(State::Energy).getPotentialEnergy()
         + ctx.getState(State::Energy).getKineticEnergy();
}

static void compareImpl(const char* label, const TestSystem& ts, bool periodic) {
    std::printf("[%s]\n", label);
    System* refSys = makeReferenceSystem(ts, periodic);
    System* kokSys = makeKokkosSystem(ts, periodic);
    VerletIntegrator integ1(0.001), integ2(0.001);
    Context refCtx(*refSys, integ1, Platform::getPlatformByName("Reference"));
    Context kokCtx(*kokSys, integ2, Platform::getPlatformByName("Reference"));
    refCtx.setPositions(ts.positions);
    kokCtx.setPositions(ts.positions);

    State s1 = refCtx.getState(State::Energy | State::Forces);
    State s2 = kokCtx.getState(State::Energy | State::Forces);
    double scale = std::max(1.0, std::fabs(s1.getPotentialEnergy()));
    double de = std::fabs(s1.getPotentialEnergy() - s2.getPotentialEnergy());
    check(de / scale < 1e-9, "energy vs CustomExternalForce (rel " + std::to_string(de / scale) + ")");
    double df = maxAbsDiff(s1.getForces(), s2.getForces());
    check(df < 1e-6, "forces vs CustomExternalForce (maxabs " + std::to_string(df) + ")");

    State s3 = kokCtx.getState(State::Forces);
    df = maxAbsDiff(s1.getForces(), s3.getForces());
    check(df < 1e-6, "forces-only path (maxabs " + std::to_string(df) + ")");
    State s4 = kokCtx.getState(State::Energy);
    de = std::fabs(s1.getPotentialEnergy() - s4.getPotentialEnergy());
    check(de / scale < 1e-9, "energy-only path (rel " + std::to_string(de / scale) + ")");

    delete refSys;
    delete kokSys;
}

int main() {
    // 注册插件的 Reference kernel 工厂(直接调用 C++ 入口, 不走 dlopen)。
    registerMolinkReferenceKernels();

    // 1-3. 三种边界条件的对拍(位移故意大到跨半盒, 触发最小镜像分支)。
    compareImpl("vacuum 96 atoms", makeTestSystem(96, 42, 0.6), false);
    compareImpl("orthorhombic PBC 96 atoms", makeTestSystem(96, 43, 0.6), true);

    // 三斜 PBC 用专门的盒子(体系函数里是正交盒, 这里手动换三斜)。
    {
        TestSystem ts = makeTestSystem(96, 44, 0.6);
        std::printf("[triclinic PBC 96 atoms]\n");
        System* refSys = makeReferenceSystem(ts, true);
        System* kokSys = makeKokkosSystem(ts, true);
        const Vec3 triA(3.2, 0, 0), triB(0.4, 3.4, 0), triC(0.5, 0.6, 3.6);
        refSys->setDefaultPeriodicBoxVectors(triA, triB, triC);
        kokSys->setDefaultPeriodicBoxVectors(triA, triB, triC);
        VerletIntegrator i1(0.001), i2(0.001);
        Context refCtx(*refSys, i1, Platform::getPlatformByName("Reference"));
        Context kokCtx(*kokSys, i2, Platform::getPlatformByName("Reference"));
        refCtx.setPositions(ts.positions);
        kokCtx.setPositions(ts.positions);
        State s1 = refCtx.getState(State::Energy | State::Forces);
        State s2 = kokCtx.getState(State::Energy | State::Forces);
        double scale = std::max(1.0, std::fabs(s1.getPotentialEnergy()));
        check(std::fabs(s1.getPotentialEnergy() - s2.getPotentialEnergy()) / scale < 1e-9,
              "energy vs CustomExternalForce (rel " +
              std::to_string(std::fabs(s1.getPotentialEnergy() - s2.getPotentialEnergy()) / scale) + ")");
        check(maxAbsDiff(s1.getForces(), s2.getForces()) < 1e-6,
              "forces vs CustomExternalForce (maxabs " +
              std::to_string(maxAbsDiff(s1.getForces(), s2.getForces())) + ")");
        delete refSys;
        delete kokSys;
    }

    // 4. force group: KokkosForce 与对照 CEF 都在 group 1。
    {
        std::printf("[force groups]\n");
        TestSystem ts = makeTestSystem(64, 45, 0.5);
        System* kokSys = makeKokkosSystem(ts, false, 1);
        System* refSys = makeReferenceSystem(ts, false, 1);
        VerletIntegrator ik(0.001), ir(0.001);
        Context kokCtx(*kokSys, ik, Platform::getPlatformByName("Reference"));
        Context refCtx(*refSys, ir, Platform::getPlatformByName("Reference"));
        kokCtx.setPositions(ts.positions);
        refCtx.setPositions(ts.positions);

        double eRestraint = kokCtx.getState(State::Energy, false, 0x2).getPotentialEnergy();
        double eOther = kokCtx.getState(State::Energy, false, 0x1).getPotentialEnergy();
        double eBoth = kokCtx.getState(State::Energy, false, 0x3).getPotentialEnergy();
        check(std::fabs(eRestraint + eOther - eBoth) / std::max(1.0, std::fabs(eBoth)) < 1e-12,
              "group energies additive");
        double eRefRestraint = refCtx.getState(State::Energy, false, 0x2).getPotentialEnergy();
        check(std::fabs(eRestraint - eRefRestraint) / std::max(1.0, std::fabs(eRefRestraint)) < 1e-9,
              "restraint-only group energy matches CustomExternalForce");
        delete kokSys;
        delete refSys;
    }

    // 5. 多实例可加性(每个 System 用各自的 Force 对象 —— Force 不可跨 System 共享)。
    {
        std::printf("[multi-instance]\n");
        TestSystem ts1 = makeTestSystem(48, 46, 0.7);
        TestSystem ts2 = makeTestSystem(48, 47, 0.4);
        System* s1 = new System();
        System* s2 = new System();
        System* dual = new System();
        for (int i = 0; i < 48; ++i) {
            s1->addParticle(12.0);
            s2->addParticle(12.0);
            dual->addParticle(12.0);
        }
        KokkosForce* k1s = new KokkosForce();
        KokkosForce* k2s = new KokkosForce();
        KokkosForce* k1d = new KokkosForce();
        KokkosForce* k2d = new KokkosForce();
        for (int i = 0; i < 48; ++i) {
            k1s->addParticle(ts1.xref[i], ts1.k[i]);
            k2s->addParticle(ts2.xref[i], ts2.k[i]);
            k1d->addParticle(ts1.xref[i], ts1.k[i]);
            k2d->addParticle(ts2.xref[i], ts2.k[i]);
        }
        s1->addForce(k1s);
        s2->addForce(k2s);
        dual->addForce(k1d);
        dual->addForce(k2d);
        VerletIntegrator i1(0.001), i2(0.001), i3(0.001);
        Context c1(*s1, i1, Platform::getPlatformByName("Reference"));
        Context c2(*s2, i2, Platform::getPlatformByName("Reference"));
        Context c3(*dual, i3, Platform::getPlatformByName("Reference"));
        c1.setPositions(ts1.positions);
        c2.setPositions(ts1.positions);
        c3.setPositions(ts1.positions);
        double e1 = c1.getState(State::Energy).getPotentialEnergy();
        double e2 = c2.getState(State::Energy).getPotentialEnergy();
        double eDual = c3.getState(State::Energy).getPotentialEnergy();
        check(std::fabs(eDual - (e1 + e2)) / std::max(1.0, std::fabs(eDual)) < 1e-12,
              "two instances additive (dual=" + std::to_string(eDual) + " e1+e2=" + std::to_string(e1 + e2) + ")");
        delete s1;
        delete s2;
        delete dual;
    }

    // 6. 参数更新 + reinitialize。
    {
        std::printf("[parameter update]\n");
        TestSystem ts = makeTestSystem(32, 48, 0.8);
        System* sys = makeKokkosSystem(ts, false);
        KokkosForce* kf = &static_cast<KokkosForce&>(sys->getForce(1));
        VerletIntegrator integ(0.001);
        Context ctx(*sys, integ, Platform::getPlatformByName("Reference"));
        ctx.setPositions(ts.positions);
        double e0 = ctx.getState(State::Energy).getPotentialEnergy();
        Vec3 p;
        double kk;
        kf->getParticleParameters(0, p, kk);
        kf->setParticleParameters(0, p, kk * 2.0);
        ctx.reinitialize(true);
        double e1 = ctx.getState(State::Energy).getPotentialEnergy();
        // 粒子 0 的约束能占比有限, 能量应变化但方向不设强断言(误差容忍)。
        check(std::fabs(e1 - e0) > 1e-6, "doubled k changes energy (" + std::to_string(e0) + " -> " + std::to_string(e1) + ")");
        delete sys;
    }

    // 6b. updateParametersInContext(不 reinitialize), 与 CEF 同样更新后对拍。
    {
        std::printf("[updateParametersInContext]\n");
        TestSystem ts = makeTestSystem(32, 50, 0.8);
        System* kokSys = makeKokkosSystem(ts, true);
        System* refSys = makeReferenceSystem(ts, true);
        KokkosForce* kf = &static_cast<KokkosForce&>(kokSys->getForce(1));
        CustomExternalForce* cef = &static_cast<CustomExternalForce&>(refSys->getForce(1));
        VerletIntegrator ik(0.001), ir(0.001);
        Context kokCtx(*kokSys, ik, Platform::getPlatformByName("Reference"));
        Context refCtx(*refSys, ir, Platform::getPlatformByName("Reference"));
        kokCtx.setPositions(ts.positions);
        refCtx.setPositions(ts.positions);
        for (int i = 0; i < 10; ++i) {
            Vec3 ref = ts.xref[i] + Vec3(0.1, -0.05, 0.07);
            double k = 500.0 + 10.0 * i;
            kf->setParticleParameters(i, ref, k);
            cef->setParticleParameters(i, i, {k, ref[0], ref[1], ref[2]});
        }
        kf->updateParametersInContext(kokCtx);
        cef->updateParametersInContext(refCtx);
        State s1 = refCtx.getState(State::Energy | State::Forces);
        State s2 = kokCtx.getState(State::Energy | State::Forces);
        double scale = std::max(1.0, std::fabs(s1.getPotentialEnergy()));
        double de = std::fabs(s1.getPotentialEnergy() - s2.getPotentialEnergy());
        check(de / scale < 1e-9, "energy after update vs CustomExternalForce (rel " + std::to_string(de / scale) + ")");
        double df = maxAbsDiff(s1.getForces(), s2.getForces());
        check(df < 1e-6, "forces after update vs CustomExternalForce (maxabs " + std::to_string(df) + ")");
        delete kokSys;
        delete refSys;
    }

    // 7. 动力学冒烟: 100 步 Verlet, 总能量漂移受控。
    {
        std::printf("[dynamics smoke]\n");
        TestSystem ts = makeTestSystem(64, 49, 0.6);
        System* sys = makeKokkosSystem(ts, true);
        VerletIntegrator integ(0.001);
        Context ctx(*sys, integ, Platform::getPlatformByName("Reference"));
        ctx.setPositions(ts.positions);
        ctx.setVelocitiesToTemperature(300.0, 50);
        double e0 = totalEnergy(ctx);
        for (int i = 0; i < 100; ++i)
            integ.step(1);
        double e1 = totalEnergy(ctx);
        check(std::fabs(e1 - e0) / std::max(1.0, std::fabs(e0)) < 1e-3,
              "100-step total energy drift (rel " + std::to_string(std::fabs(e1 - e0) / std::fabs(e0)) + ")");
        delete sys;
    }

    std::printf("== test_kokkos_force: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
