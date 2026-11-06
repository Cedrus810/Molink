// M3 GPU 对拍: Tool S C ABI 模块经 MOLINKForce("abi.tool_s") 在 CUDA 平台上的三方对照
// (molink/docs/MERGE_KOKKOS_PLAN.md §3.2)。结构与判据沿用 test_kokkos_force_cuda.cpp。
//
//   Reference + CustomExternalForce          —— 双精度真值
//   CUDA      + CustomExternalForce          —— 原生 CUDA 对照(给出同精度下的"正常差异")
//   CUDA      + MOLINKForce("abi.tool_s")    —— 被测(gather -> 模块 enqueue -> scatter)
//
// 物理: Tool S 是全体粒子的谐和位置约束, k = 100 kJ/mol/nm^2 由模块固定(tool_s_cuda.cu / reference.py),
// 无周期最小镜像。CEF 用同一 k 与逐粒子参考位置。
//
// 判据: 被测相对真值的误差 <= max(2 × 同精度原生 CUDA 误差, 舍入上界)。舍入上界按模块的数据类型推:
//   模块的坐标与力是 float(abi 契约, 与 CPU 变体一致), 所以 u = 2^-24 与 OpenMM 精度模式无关。
//   力:   每分量 F = -k(x_f - x0), x_f 是 x 舍入到 float, |x_f - x| <= u|x|; 结果再舍入到 float(u|F|);
//         再加 2^-32 定点截断(×2 余量): k·u·(L + D) + 2^-31, L = 坐标最大绝对值, D = 位移最大绝对值。
//   能量: 一阶 |dE| <= k·Σ|d_c|·u·|x_c| <= k·u·L·Σ|d_c|(Σ 对全部分量); 加 energyBuffer 的累加舍入
//         (N+1)·u_E·E(u_E 随精度, 同 test_kokkos_force_cuda)。
// 约束力放在 force group 1, 比较只取 group 1。
//
// 另测: forces-only / energy-only 与 both 一致; updateParametersInContext; 500 步动力学后对拍;
//       force group 隔离; 周期体系(见 runPeriodic、runBarostat); 最小镜像开关被拒; 未指定模块库被拒。
//
// 运行(GPU 节点): MOLINK_TOOL_S_CUDA_LIB=<libmolink_tool_s_cuda.so> ./test_tool_s_cuda

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/MonteCarloBarostat.h"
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

static const double kToolS = 100.0;  // tool_s_cuda.cu HarmonicCuda::k
static const int restraintGroup = 1, restraintMask = 1 << restraintGroup;
static std::string moduleLibrary;

struct TestSystem {
    std::vector<Vec3> positions;
    std::vector<Vec3> xref;
    int n;
};

static TestSystem makeTestSystem(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> coord(0.0, 3.0);
    std::uniform_real_distribution<double> refDist(-0.8, 0.8);
    TestSystem ts;
    ts.n = n;
    for (int i = 0; i < n; ++i) {
        Vec3 p(coord(gen), coord(gen), coord(gen));
        ts.positions.push_back(p);
        ts.xref.push_back(p + Vec3(refDist(gen), refDist(gen), refDist(gen)));
    }
    return ts;
}

// 体系: 弱静电 nonbonded(group 0, 真空 NoCutoff) + 约束力(group 1)。
static void addCommon(System& sys, const TestSystem& ts) {
    for (int i = 0; i < ts.n; ++i)
        sys.addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < ts.n; ++i)
        nb->addParticle(0.1 * ((i % 2) ? 1 : -1), 0.1, 0.0);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys.addForce(nb);
}

static CustomExternalForce* makeCEF(const TestSystem& ts) {
    CustomExternalForce* cef = new CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)");
    cef->addGlobalParameter("k", kToolS);
    cef->addPerParticleParameter("x0");
    cef->addPerParticleParameter("y0");
    cef->addPerParticleParameter("z0");
    for (int i = 0; i < ts.n; ++i)
        cef->addParticle(i, {ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    cef->setForceGroup(restraintGroup);
    return cef;
}

static MOLINKForce* makeToolS(const TestSystem& ts) {
    MOLINKForce* f = new MOLINKForce("abi.tool_s");
    f->setModuleLibrary(moduleLibrary);
    for (int i = 0; i < ts.n; ++i)
        f->addParticle({ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    f->setForceGroup(restraintGroup);
    return f;
}

struct Errors {
    double e, f;
};

static Errors errorsVs(const State& ref, const State& s) {
    return {std::fabs(ref.getPotentialEnergy() - s.getPotentialEnergy()),
            maxAbsDiff(ref.getForces(), s.getForces())};
}

static void judge(const std::string& label, const Errors& got, const Errors& nat, double eBound, double fBound) {
    double eTol = std::max(2.0 * nat.e, eBound);
    double fTol = std::max(2.0 * nat.f, fBound);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s energy |dE| tool_s=%.3e native=%.3e tol=%.3e", label.c_str(), got.e, nat.e, eTol);
    check(got.e <= eTol, buf);
    std::snprintf(buf, sizeof(buf), "%s forces max|dF| tool_s=%.3e native=%.3e tol=%.3e", label.c_str(), got.f, nat.f, fTol);
    check(got.f <= fTol, buf);
}

static void runMode(Platform& cuda, const std::string& precision) {
    std::printf("[%s, vacuum]\n", precision.c_str());
    TestSystem ts = makeTestSystem(300, 31);
    std::map<std::string, std::string> props = {{"Precision", precision}};

    System refSys, natSys, tsSys;
    addCommon(refSys, ts);
    addCommon(natSys, ts);
    addCommon(tsSys, ts);
    CustomExternalForce* refCef = makeCEF(ts);
    CustomExternalForce* natCef = makeCEF(ts);
    MOLINKForce* tf = makeToolS(ts);
    refSys.addForce(refCef);
    natSys.addForce(natCef);
    tsSys.addForce(tf);

    VerletIntegrator iRef(0.001), iNat(0.001), iTs(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context natCtx(natSys, iNat, cuda, props);
    Context tsCtx(tsSys, iTs, cuda, props);
    refCtx.setPositions(ts.positions);
    natCtx.setPositions(ts.positions);
    tsCtx.setPositions(ts.positions);

    const double uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53);
    const double uMod = std::ldexp(1.0, -24);  // 模块坐标/力为 float

    auto compareAll = [&](const std::string& tag) {
        State sRef = refCtx.getState(State::Energy | State::Forces | State::Positions, false, restraintMask);
        State sNat = natCtx.getState(State::Energy | State::Forces, false, restraintMask);
        State sTs = tsCtx.getState(State::Energy | State::Forces, false, restraintMask);
        const std::vector<Vec3>& pos = sRef.getPositions();
        double coordMax = 0.0, dispMax = 0.0, sumAbsD = 0.0;
        for (int i = 0; i < ts.n; ++i) {
            std::vector<double> x0;
            tf->getParticleParameters(i, x0);
            for (int d = 0; d < 3; ++d) {
                const double disp = std::fabs(pos[i][d] - x0[d]);
                coordMax = std::max(coordMax, std::max(std::fabs(pos[i][d]), std::fabs(x0[d])));
                dispMax = std::max(dispMax, disp);
                sumAbsD += disp;
            }
        }
        double eScale = std::max(1.0, std::fabs(sRef.getPotentialEnergy()));
        double fScale = std::max(1.0, maxAbs(sRef.getForces()));
        double eBound = kToolS * uMod * coordMax * sumAbsD + (ts.n + 1) * uEnergy * std::fabs(sRef.getPotentialEnergy());
        double fBound = kToolS * uMod * (coordMax + dispMax) + std::ldexp(1.0, -31);
        judge(tag + " both", errorsVs(sRef, sTs), errorsVs(sRef, sNat), eBound, fBound);

        // forces-only / energy-only 走各自的 scatter 路径, 结果须与 both 路径的同量一致。
        State fOnly = tsCtx.getState(State::Forces, false, restraintMask);
        State eOnly = tsCtx.getState(State::Energy, false, restraintMask);
        double dF = maxAbsDiff(sTs.getForces(), fOnly.getForces());
        double dE = std::fabs(sTs.getPotentialEnergy() - eOnly.getPotentialEnergy());
        check(dF <= 1e-9 * fScale, tag + " forces-only == both (max|dF| " + std::to_string(dF) + ")");
        check(dE <= 1e-9 * eScale, tag + " energy-only == both (|dE| " + std::to_string(dE) + ")");
    };

    compareAll("initial");

    // 参数更新: 平移前 30 个粒子的参考位置, 走 updateParametersInContext(不 reinitialize)。
    for (int i = 0; i < 30; ++i) {
        Vec3 ref = ts.xref[i] + Vec3(0.1, -0.05, 0.07);
        refCef->setParticleParameters(i, i, {ref[0], ref[1], ref[2]});
        natCef->setParticleParameters(i, i, {ref[0], ref[1], ref[2]});
        tf->setParticleParameters(i, {ref[0], ref[1], ref[2]});
    }
    refCef->updateParametersInContext(refCtx);
    natCef->updateParametersInContext(natCtx);
    tf->updateParametersInContext(tsCtx);
    compareAll("after updateParametersInContext");

    // 动力学: 500 步后取被测 Context 的坐标, 三方在同一坐标上重比。
    tsCtx.setVelocitiesToTemperature(300.0, 5);
    iTs.step(500);
    std::vector<Vec3> pos = tsCtx.getState(State::Positions).getPositions();
    refCtx.setPositions(pos);
    natCtx.setPositions(pos);
    compareAll("after 500 steps");
}

// force group 隔离: 只求 group 0 时, 带 Tool S 的体系与不带它的体系能量一致(Tool S 在 group 1, 不应混入)。
// 出错时差值量级为整个 Tool S 能量 |E_S|; 阈值取 1e-6·|E_S|, 与 test_kokkos_force_cuda 的混组检查同一取法。
static void runGroupIsolation(Platform& cuda) {
    std::printf("[force group isolation, mixed precision]\n");
    TestSystem ts = makeTestSystem(300, 32);
    std::map<std::string, std::string> props = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};
    System withSys, withoutSys;
    addCommon(withSys, ts);
    addCommon(withoutSys, ts);
    withSys.addForce(makeToolS(ts));
    VerletIntegrator i1(0.001), i2(0.001);
    Context with(withSys, i1, cuda, props);
    Context without(withoutSys, i2, cuda, props);
    with.setPositions(ts.positions);
    without.setPositions(ts.positions);
    double eS = with.getState(State::Energy, false, restraintMask).getPotentialEnergy();
    double e0With = with.getState(State::Energy, false, 1).getPotentialEnergy();
    double e0Without = without.getState(State::Energy, false, 1).getPotentialEnergy();
    double d = std::fabs(e0With - e0Without);
    check(d <= 1e-6 * std::fabs(eS), "group-0-only energy unaffected by Tool S in group 1 (|diff| " + std::to_string(d) +
                                         ", |E_S| " + std::to_string(eS) + ")");
}

// 周期体系(2026-11-02): OpenMM reorder 时把粒子平移进盒子(posq 里是平移后的坐标, 平移量记在宿主侧
// posCellOffsets)。Tool S 用裸坐标, 后端在 gather 时还原平移, 模块拿到的坐标应等于 getState(Positions)。
//
// 对照: Reference + CEF(裸坐标)在 Tool S Context 报出的坐标上求值, 作为真值。原生 CUDA CEF 不能当
// "同精度正常差异": 它读的是平移后的 posq(OpenMM 文档 CustomExternalForce.h: 周期体系里坐标可能被
// 平移整盒长), 本身就和真值不同。所以判据只用舍入上界(推导同 runMode, 坐标取未折回值)。
// 同一 Context 里另挂一个 CUDA CEF(裸坐标, group 2): 它和真值差得远, 说明这一刻 posq 确实被平移过,
// 测试确实覆盖到还原路径(只在应当发生平移的检查点要求这一条)。
//
// 检查点: 初始(建 Context 后首次 setPositions 强制 reorder); 600 步后(期间约每 250 步 reorder);
// setPositions 之后(宿主 offsets 清零但不 reorder, 不触发 reorder listener); loadCheckpoint 之后
// (offsets 回到存档时的值)。barostat 还原 offsets 的路径见 runBarostat。
// 一次周期体系对照: Tool S(group 1) vs Reference CEF 在被测 Context 报出的坐标上; 另报同 Context 里读 posq 的
// CUDA CEF(group 2) 与真值之差(大于能量判据 = 此刻 posq 确实被平移过)。判据推导同 runMode, 坐标取未折回值。
static const int cefGroup = 2, cefMask = 1 << cefGroup;

struct PeriodicCheck {
    Errors got;
    double eTol, fTol, dProbe, eRef;
    bool ok() const {
        return got.e <= eTol && got.f <= fTol;
    }
    bool wrapped() const {
        return dProbe > eTol;
    }
};

static PeriodicCheck periodicCheck(Context& refCtx, Context& tsCtx, const MOLINKForce& tf, int n, const std::string& precision) {
    const double uEnergy = std::ldexp(1.0, precision == "single" ? -24 : -53);
    const double uMod = std::ldexp(1.0, -24);
    State sTs = tsCtx.getState(State::Energy | State::Forces | State::Positions, false, restraintMask);
    const std::vector<Vec3>& pos = sTs.getPositions();
    refCtx.setPositions(pos);
    State sRef = refCtx.getState(State::Energy | State::Forces, false, restraintMask);
    double coordMax = 0.0, dispMax = 0.0, sumAbsD = 0.0;
    for (int i = 0; i < n; ++i) {
        std::vector<double> x0;
        tf.getParticleParameters(i, x0);
        for (int d = 0; d < 3; ++d) {
            const double disp = std::fabs(pos[i][d] - x0[d]);
            coordMax = std::max(coordMax, std::max(std::fabs(pos[i][d]), std::fabs(x0[d])));
            dispMax = std::max(dispMax, disp);
            sumAbsD += disp;
        }
    }
    PeriodicCheck r;
    r.eRef = sRef.getPotentialEnergy();
    r.eTol = kToolS * uMod * coordMax * sumAbsD + (n + 1) * uEnergy * std::fabs(r.eRef);
    r.fTol = kToolS * uMod * (coordMax + dispMax) + std::ldexp(1.0, -31);
    r.got = errorsVs(sRef, sTs);
    r.dProbe = std::fabs(tsCtx.getState(State::Energy, false, cefMask).getPotentialEnergy() - r.eRef);
    return r;
}

static void reportPeriodic(const std::string& tag, const PeriodicCheck& r, bool expectWrapped) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s energy |dE| tool_s=%.3e tol=%.3e (E_ref=%.6f)", tag.c_str(), r.got.e, r.eTol, r.eRef);
    check(r.got.e <= r.eTol, buf);
    std::snprintf(buf, sizeof(buf), "%s forces max|dF| tool_s=%.3e tol=%.3e", tag.c_str(), r.got.f, r.fTol);
    check(r.got.f <= r.fTol, buf);
    std::snprintf(buf, sizeof(buf), "%s wrapping %s: CUDA CEF on posq |dE|=%.3e vs tol %.3e", tag.c_str(),
                  expectWrapped ? "exercised" : "(not required here)", r.dProbe, r.eTol);
    if (expectWrapped)
        check(r.wrapped(), buf);
    else
        std::printf("  [INFO] %s\n", buf);
}

static void runPeriodic(Platform& cuda, const std::string& precision, bool triclinic) {
    std::printf("[%s, periodic %s]\n", precision.c_str(), triclinic ? "triclinic" : "cubic");
    std::mt19937 gen(triclinic ? 52 : 51);
    std::uniform_real_distribution<double> coord(-2.0, 5.5);  // 盒长约 3: 大多数粒子在盒外, 首次 reorder 即被平移
    std::uniform_real_distribution<double> refDist(-0.8, 0.8);
    TestSystem ts;
    ts.n = 300;
    for (int i = 0; i < ts.n; ++i) {
        Vec3 p(coord(gen), coord(gen), coord(gen));
        ts.positions.push_back(p);
        ts.xref.push_back(p + Vec3(refDist(gen), refDist(gen), refDist(gen)));
    }
    Vec3 a(3.2, 0, 0), b(0, 3.2, 0), c(0, 0, 3.2);
    if (triclinic) {
        b = Vec3(1.0, 3.0, 0);
        c = Vec3(-0.8, 1.1, 3.0);
    }
    auto build = [&](System& sys) {
        addCommon(sys, ts);
        auto* nb = dynamic_cast<NonbondedForce*>(&sys.getForce(0));
        nb->setNonbondedMethod(NonbondedForce::CutoffPeriodic);
        nb->setCutoffDistance(1.0);
        sys.setDefaultPeriodicBoxVectors(a, b, c);
    };
    System refSys, tsSys;
    build(refSys);
    build(tsSys);
    CustomExternalForce* refCef = makeCEF(ts);
    refSys.addForce(refCef);
    MOLINKForce* tf = makeToolS(ts);
    tsSys.addForce(tf);
    CustomExternalForce* probe = makeCEF(ts);
    probe->setForceGroup(cefGroup);
    tsSys.addForce(probe);

    std::map<std::string, std::string> props = {{"Precision", precision}};
    VerletIntegrator iRef(0.001), iTs(0.001);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context tsCtx(tsSys, iTs, cuda, props);
    tsCtx.setPositions(ts.positions);

    auto compare = [&](const std::string& tag, bool expectWrapped) {
        reportPeriodic(tag, periodicCheck(refCtx, tsCtx, *tf, ts.n, precision), expectWrapped);
    };

    compare("initial", true);

    tsCtx.setVelocitiesToTemperature(300.0, 5);
    iTs.step(600);
    compare("after 600 steps", true);

    // setPositions: 宿主 offsets 清零, 距上次 reorder 不足 250 步不会 reorder, 设备副本若不跟着更新就会错。
    std::vector<Vec3> moved = tsCtx.getState(State::Positions).getPositions();
    for (int i = 0; i < ts.n; ++i)
        moved[i] += Vec3(0.3, -0.2, 0.1);
    tsCtx.setPositions(moved);
    compare("after setPositions", false);

    // checkpoint: 存档后跑过一次 reorder, 读档后 offsets 回到存档时的值。
    iTs.step(300);
    std::stringstream checkpoint;
    tsCtx.createCheckpoint(checkpoint);
    State before = tsCtx.getState(State::Energy | State::Forces, false, restraintMask);
    iTs.step(300);
    tsCtx.loadCheckpoint(checkpoint);
    State after = tsCtx.getState(State::Energy | State::Forces, false, restraintMask);
    check(before.getPotentialEnergy() == after.getPotentialEnergy() && maxAbsDiff(before.getForces(), after.getForces()) == 0.0,
          "after loadCheckpoint energy/forces identical to those at createCheckpoint");
    compare("after loadCheckpoint", true);
}

// barostat 还原 offsets 的路径(上游 36a30cb MonteCarloBarostatImpl::updateContextState):
//   saveCoordinates(存 offsets) -> setPeriodicBoxVectors(有非零 offsets 时先 getPositions 再 setPositions, offsets 清零)
//   -> scaleCoordinates -> 求能量 -> 拒绝时 setPeriodicBoxVectors(旧盒) + restoreCoordinates(offsets 恢复为非零,
//   不通知 reorder listener)。所以要验的是"拒绝 + 此刻 offsets 非零"之后的那次力评估。
// 这种事件只出现在每次 reorder 之后、第一次接受之前, 次数不可预先保证, 所以按步统计覆盖:
// 每步(频率 1, 每步都尝试)看盒体积是否变了(不变 = 拒绝), 每步都做一次 periodicCheck, 分三类汇总:
//   拒绝且 posq 被平移(目标路径) / 拒绝但未平移 / 接受。目标路径至少出现 1 次才算覆盖到。
// 体系另建(格点 + LJ 排斥, 物理上稳定): 7^3 格点取 300 个, 每个粒子再随机平移 {-1,0,1} 个盒矢量, 初始大多在盒外。
static void runBarostat(Platform& cuda, bool triclinic) {
    const std::string precision = "mixed";
    std::printf("[%s, periodic %s, MonteCarloBarostat]\n", precision.c_str(), triclinic ? "triclinic" : "cubic");
    Vec3 a(3.2, 0, 0), b(0, 3.2, 0), c(0, 0, 3.2);
    if (triclinic) {
        b = Vec3(1.0, 3.0, 0);
        c = Vec3(-0.8, 1.1, 3.0);
    }
    std::mt19937 gen(triclinic ? 62 : 61);
    std::uniform_int_distribution<int> cell(-1, 1);
    std::uniform_real_distribution<double> jitter(-0.02, 0.02);
    std::uniform_real_distribution<double> refDist(-0.3, 0.3);
    TestSystem ts;
    ts.n = 300;
    for (int i = 0; i < ts.n; ++i) {
        const int ix = i % 7, iy = (i / 7) % 7, iz = i / 49;
        Vec3 p = a * ((ix + 0.5) / 7) + b * ((iy + 0.5) / 7) + c * ((iz + 0.5) / 7);
        p += a * cell(gen) + b * cell(gen) + c * cell(gen) + Vec3(jitter(gen), jitter(gen), jitter(gen));
        ts.positions.push_back(p);
        ts.xref.push_back(p + Vec3(refDist(gen), refDist(gen), refDist(gen)));
    }
    auto build = [&](System& sys) {
        for (int i = 0; i < ts.n; ++i)
            sys.addParticle(12.0);
        NonbondedForce* nb = new NonbondedForce();
        for (int i = 0; i < ts.n; ++i)
            nb->addParticle(0.1 * ((i % 2) ? 1 : -1), 0.3, 0.5);
        nb->setNonbondedMethod(NonbondedForce::CutoffPeriodic);
        nb->setCutoffDistance(1.0);
        sys.addForce(nb);
        sys.setDefaultPeriodicBoxVectors(a, b, c);
    };
    System refSys, tsSys;
    build(refSys);
    build(tsSys);
    refSys.addForce(makeCEF(ts));
    MOLINKForce* tf = makeToolS(ts);
    tsSys.addForce(tf);
    CustomExternalForce* probe = makeCEF(ts);
    probe->setForceGroup(cefGroup);
    tsSys.addForce(probe);
    MonteCarloBarostat* barostat = new MonteCarloBarostat(1.0, 300.0, 1);
    barostat->setRandomNumberSeed(11);
    tsSys.addForce(barostat);

    std::map<std::string, std::string> props = {{"Precision", precision}};
    VerletIntegrator iRef(0.001);
    LangevinMiddleIntegrator iTs(300.0, 1.0, 0.001);
    iTs.setRandomNumberSeed(7);
    Context refCtx(refSys, iRef, Platform::getPlatformByName("Reference"));
    Context tsCtx(tsSys, iTs, cuda, props);
    tsCtx.setPositions(ts.positions);
    tsCtx.setVelocitiesToTemperature(300.0, 5);

    auto volume = [&]() {
        Vec3 x, y, z;
        tsCtx.getState(0).getPeriodicBoxVectors(x, y, z);
        return x[0] * y[1] * z[2];
    };
    struct Tally {
        int n = 0, bad = 0;
        double worst = 0.0;  // max(|dE|/eTol, |dF|/fTol)
    } target, rejectedPlain, accepted;
    double v = volume();
    const int steps = 1000;
    for (int s = 0; s < steps; ++s) {
        iTs.step(1);
        double vNew = volume();
        PeriodicCheck r = periodicCheck(refCtx, tsCtx, *tf, ts.n, precision);
        Tally& t = (vNew != v) ? accepted : (r.wrapped() ? target : rejectedPlain);
        t.n++;
        t.bad += r.ok() ? 0 : 1;
        t.worst = std::max(t.worst, std::max(r.got.e / r.eTol, r.got.f / r.fTol));
        v = vNew;
    }
    auto line = [](const char* what, const Tally& t) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s: %d step(s), %d outside tol, worst err/tol %.3f", what, t.n, t.bad, t.worst);
        check(t.bad == 0, buf);
    };
    line("after rejected move, posq wrapped (restored offsets)", target);
    line("after rejected move, posq not wrapped", rejectedPlain);
    line("after accepted move", accepted);
    check(target.n > 0, "restored-offsets path exercised (" + std::to_string(target.n) + " of " + std::to_string(steps) +
                            " steps)");
}

// 契约: 最小镜像开关与未指定模块库都必须在建 Context 时报错, 不能静默算。
static void runRejections(Platform& cuda) {
    std::printf("[rejections]\n");
    TestSystem ts = makeTestSystem(50, 33);
    {
        System sys;
        addCommon(sys, ts);
        MOLINKForce* f = makeToolS(ts);
        f->setUsesPeriodicBoundaryConditions(true);
        sys.addForce(f);
        VerletIntegrator integ(0.001);
        bool threw = false;
        std::string msg;
        try {
            Context ctx(sys, integ, cuda);
        }
        catch (const OpenMMException& e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("minimum-image") != std::string::npos, "minimum-image flag rejected (" + msg + ")");
    }
    {
        System sys;
        addCommon(sys, ts);
        MOLINKForce* f = makeToolS(ts);
        f->setModuleLibrary("");
        sys.addForce(f);
        VerletIntegrator integ(0.001);
        bool threw = false;
        std::string msg;
        try {
            Context ctx(sys, integ, cuda);
        }
        catch (const OpenMMException& e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("setModuleLibrary") != std::string::npos, "missing module library rejected (" + msg + ")");
    }
}

int main() {
    try {
        const char* lib = std::getenv("MOLINK_TOOL_S_CUDA_LIB");
        moduleLibrary = lib ? lib : MOLINK_TOOL_S_CUDA_LIB;
        std::printf("module library: %s\n", moduleLibrary.c_str());

        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        // 本项目插件目录放最后: 其 registerKernelFactories 需要 CUDA 平台已注册。
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        bool loaded = false;
        for (const auto& dir : dirs)
            for (const std::string& l : Platform::loadPluginsFromDirectory(dir))
                loaded = loaded || l.find("OpenMMMOLINKCuda") != std::string::npos;
        check(loaded, "libOpenMMMOLINKCuda.so loaded via plugin protocol");

        Platform& cuda = Platform::getPlatformByName("CUDA");
        check(cuda.supportsKernels({"CalcMOLINKForce"}), "CUDA platform has CalcMOLINKForce factory");
        for (const char* precision : {"single", "mixed", "double"})
            runMode(cuda, precision);
        runGroupIsolation(cuda);
        for (const char* precision : {"single", "mixed", "double"})
            for (bool triclinic : {false, true})
                runPeriodic(cuda, precision, triclinic);
        for (bool triclinic : {false, true})
            runBarostat(cuda, triclinic);
        runRejections(cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_tool_s_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
