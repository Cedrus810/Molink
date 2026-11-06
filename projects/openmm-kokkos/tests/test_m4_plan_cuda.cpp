// M4 GPU 对照: MOLINKForce 按 MOLINK 计划执行 vs 后端手写顺序(molink/docs/MERGE_KOKKOS_PLAN.md §3.3)。
//
// 计划由 MOLINK 调度器离线生成: molink_backend_tasks <backend> -> `molink plan plugin` -> order.txt
// (每行一个任务 id)。本测试读 MOLINK_M4_ORDER_DIR/<backend>.order.txt。
//
// 1. 数值: 两个相同体系(弱静电 nonbonded 在 group 0 + MOLINKForce 在 group 1), 一个用计划顺序, 一个不设
//    (手写顺序)。single / mixed / double × {初始, 500 步后}: group 1 的能量、力, 以及 500 步后的坐标逐位相同。
//    依据: 两条路径排队的是同一批 kernel、同一顺序; 力是 2^32 定点整数原子加(与加的先后无关);
//    restraint 的能量每行写自己的 energyBuffer 槽(行数 < 槽数), Tool S 只由第 0 行加一次; 开 DeterministicForces。
//    所以逐位相同是可推出的预期, 不是放宽出来的容差。
// 2. 非法顺序在建 Context 时被拒: 未知 id、缺任务、重复、颠倒 RAW(scatter 在 gather 前)。
// 3. 调度开销: mixed, 两条路径交替各跑 R 轮 × S 步, 报每步 wall time 的中位数与轮间极差。
//    只报数, 不设通过门槛(计划路径每步只多一个 int 向量的循环, 预期淹没在轮间噪声里)。
//
// 运行(GPU 节点): MOLINK_M4_ORDER_DIR=<dir> MOLINK_TOOL_S_CUDA_LIB=<.so> ./test_m4_plan_cuda

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

static const int forceGroup = 1, forceMask = 1 << forceGroup;
static std::string moduleLibrary;
static std::string orderDir;

static std::vector<std::string> readOrder(const std::string& backend) {
    std::string path = orderDir + "/" + backend + ".order.txt";
    std::ifstream in(path);
    if (!in)
        throw OpenMMException("cannot read plan order " + path);
    std::vector<std::string> ids;
    std::string line;
    while (std::getline(in, line))
        if (!line.empty())
            ids.push_back(line);
    return ids;
}

static std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i)
        s += (i ? " -> " : "") + v[i];
    return s;
}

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

// restraint 参数 (k, x0, y0, z0), k 取 100 与 Tool S 一致; Tool S 参数 (x0, y0, z0)。
static MOLINKForce* makeForce(const std::string& backend, const TestSystem& ts) {
    MOLINKForce* f = new MOLINKForce(backend);
    if (backend == "abi.tool_s")
        f->setModuleLibrary(moduleLibrary);
    for (int i = 0; i < ts.n; ++i) {
        if (backend == "abi.tool_s")
            f->addParticle({ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
        else
            f->addParticle({100.0, ts.xref[i][0], ts.xref[i][1], ts.xref[i][2]});
    }
    f->setForceGroup(forceGroup);
    return f;
}

static void buildSystem(System& sys, const TestSystem& ts, MOLINKForce* f) {
    for (int i = 0; i < ts.n; ++i)
        sys.addParticle(12.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < ts.n; ++i)
        nb->addParticle(0.1 * ((i % 2) ? 1 : -1), 0.1, 0.0);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys.addForce(nb);
    sys.addForce(f);
}

static bool sameBits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static int countBitDiffs(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        for (int d = 0; d < 3; ++d)
            n += sameBits(a[i][d], b[i][d]) ? 0 : 1;
    return n;
}

static void runNumerics(Platform& cuda, const std::string& backend, const std::string& precision) {
    std::printf("[%s, %s]\n", backend.c_str(), precision.c_str());
    TestSystem ts = makeTestSystem(300, 41);
    std::map<std::string, std::string> props = {{"Precision", precision}, {"DeterministicForces", "true"}};
    System handSys, planSys;
    buildSystem(handSys, ts, makeForce(backend, ts));
    MOLINKForce* planned = makeForce(backend, ts);
    planned->setExecutionOrder(readOrder(backend));
    buildSystem(planSys, ts, planned);
    VerletIntegrator iHand(0.001), iPlan(0.001);
    Context hand(handSys, iHand, cuda, props);
    Context plan(planSys, iPlan, cuda, props);
    hand.setPositions(ts.positions);
    plan.setPositions(ts.positions);

    auto compare = [&](const std::string& tag) {
        State sh = hand.getState(State::Energy | State::Forces, false, forceMask);
        State sp = plan.getState(State::Energy | State::Forces, false, forceMask);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s energy bitwise equal (hand %.17g, plan %.17g)", tag.c_str(),
                      sh.getPotentialEnergy(), sp.getPotentialEnergy());
        check(sameBits(sh.getPotentialEnergy(), sp.getPotentialEnergy()), buf);
        int nd = countBitDiffs(sh.getForces(), sp.getForces());
        check(nd == 0, tag + " forces bitwise equal (" + std::to_string(nd) + " differing components)");
    };
    compare("initial");

    hand.setVelocitiesToTemperature(300.0, 5);
    plan.setVelocitiesToTemperature(300.0, 5);
    iHand.step(500);
    iPlan.step(500);
    int nd = countBitDiffs(hand.getState(State::Positions).getPositions(), plan.getState(State::Positions).getPositions());
    check(nd == 0, "positions after 500 steps bitwise equal (" + std::to_string(nd) + " differing components)");
    compare("after 500 steps");
}

static void expectRejected(Platform& cuda, const std::string& backend, const std::vector<std::string>& order,
                           const std::string& expect, const std::string& label) {
    TestSystem ts = makeTestSystem(50, 43);
    System sys;
    MOLINKForce* f = makeForce(backend, ts);
    f->setExecutionOrder(order);
    buildSystem(sys, ts, f);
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
    check(threw && msg.find(expect) != std::string::npos, label + " rejected (" + msg + ")");
}

static void runRejections(Platform& cuda) {
    std::printf("[illegal orders]\n");
    const std::string g = "abi.tool_s/gather", m = "abi.tool_s/module", s = "abi.tool_s/scatter";
    expectRejected(cuda, "abi.tool_s", {g, m, "abi.tool_s/nope"}, "unknown task", "unknown task id");
    expectRejected(cuda, "abi.tool_s", {g, m}, "misses task", "missing task");
    expectRejected(cuda, "abi.tool_s", {g, m, m, s}, "twice", "duplicate task");
    expectRejected(cuda, "abi.tool_s", {s, g, m}, "before", "scatter before gather/module (RAW reversed)");
    expectRejected(cuda, "abi.tool_s", {m, g, s}, "before", "module before gather (RAW reversed)");
    expectRejected(cuda, "kokkos.restraint", {"kokkos.restraint/other"}, "unknown task", "restraint unknown task id");
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void runTiming(Platform& cuda, const std::string& backend) {
    const int rounds = 7, steps = 2000;
    std::printf("[timing %s, mixed, %d rounds x %d steps, alternating]\n", backend.c_str(), rounds, steps);
    TestSystem ts = makeTestSystem(300, 42);
    std::map<std::string, std::string> props = {{"Precision", "mixed"}};
    System handSys, planSys;
    buildSystem(handSys, ts, makeForce(backend, ts));
    MOLINKForce* planned = makeForce(backend, ts);
    planned->setExecutionOrder(readOrder(backend));
    buildSystem(planSys, ts, planned);
    VerletIntegrator iHand(0.001), iPlan(0.001);
    Context hand(handSys, iHand, cuda, props);
    Context plan(planSys, iPlan, cuda, props);
    hand.setPositions(ts.positions);
    plan.setPositions(ts.positions);
    hand.setVelocitiesToTemperature(300.0, 5);
    plan.setVelocitiesToTemperature(300.0, 5);

    auto timed = [&](Context& ctx, VerletIntegrator& integ) {
        auto t0 = std::chrono::steady_clock::now();
        integ.step(steps);
        ctx.getState(State::Energy, false, forceMask);  // 等 GPU 做完
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / steps;
    };
    timed(hand, iHand);  // 预热
    timed(plan, iPlan);
    std::vector<double> th, tp;
    for (int r = 0; r < rounds; ++r) {
        th.push_back(timed(hand, iHand));
        tp.push_back(timed(plan, iPlan));
    }
    auto range = [](const std::vector<double>& v) {
        return *std::max_element(v.begin(), v.end()) - *std::min_element(v.begin(), v.end());
    };
    std::printf("  [INFO] us/step hand median %.2f (range %.2f) | plan median %.2f (range %.2f) | plan - hand %+.2f\n",
                median(th), range(th), median(tp), range(tp), median(tp) - median(th));
}

int main() {
    try {
        const char* lib = std::getenv("MOLINK_TOOL_S_CUDA_LIB");
        moduleLibrary = lib ? lib : MOLINK_TOOL_S_CUDA_LIB;
        const char* dir = std::getenv("MOLINK_M4_ORDER_DIR");
        if (dir == nullptr)
            throw OpenMMException("set MOLINK_M4_ORDER_DIR to the directory holding <backend>.order.txt");
        orderDir = dir;
        std::printf("module library: %s\norder dir: %s\n", moduleLibrary.c_str(), orderDir.c_str());

        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        // 本项目插件目录放最后: 其 registerKernelFactories 需要 CUDA 平台已注册。
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        bool loaded = false;
        for (const auto& d : dirs)
            for (const std::string& l : Platform::loadPluginsFromDirectory(d))
                loaded = loaded || l.find("OpenMMMOLINKCuda") != std::string::npos;
        check(loaded, "libOpenMMMOLINKCuda.so loaded via plugin protocol");
        Platform& cuda = Platform::getPlatformByName("CUDA");

        for (const char* backend : {"abi.tool_s", "kokkos.restraint"}) {
            std::vector<std::string> order = readOrder(backend);
            std::vector<std::string> declared;
            for (const MOLINKTask& t : MOLINKForce::getBackendTasks(backend))
                declared.push_back(t.id);
            std::printf("[%s] plan order: %s | declared: %s\n", backend, join(order).c_str(), join(declared).c_str());
            for (const char* precision : {"single", "mixed", "double"})
                runNumerics(cuda, backend, precision);
        }
        runRejections(cuda);
        for (const char* backend : {"abi.tool_s", "kokkos.restraint"})
            runTiming(cuda, backend);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_m4_plan_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
