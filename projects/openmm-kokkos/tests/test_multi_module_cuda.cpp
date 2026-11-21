// 一个 MOLINKForce 挂多个 abi 模块的验收(docs/MULTI_MODULE_FORCE_DESIGN.md §4 A2–A6)。
// 被测: MOLINKForce("abi.module") + addModule。同一个 Context 里放两份同样的东西:
//   group 1  一个 Force, 4 个模块(模块 0 + addModule × 3)
//   group 2  4 个分开的 Force, 每个一个模块, 配置与 group 1 的对应模块相同
// 模块都是 sdk/examples/abi_probe(同一个 .so 装 8 次, 也覆盖"同库多实例", 设计稿 §6):
//   模块 0  约束项(k 随机), 全局参数 "s"
//   模块 1  对势 taper, 邻居表 "pair"(A×B, d = 0.6), 全局参数 "sB"
//   模块 2  对势 taper, 邻居表 "pair" 与模块 1 的组相同(去重成一张, 设计稿 §3.4)但 d = 0.5, 全局参数 "s"(与模块 0 同名 = 同一个
//           Context 参数)
//   模块 3  约束项 + 1 维表 "w"(第 5 个每粒子参数 g 选表项), 全局参数 "sD"
// 判据(设计稿 §3.3 第 4 条): 两组的力逐位相同(各模块的力各自截断成 2^32 定点后整数相加, 与分开 Force 的原子加相同);
// 能量差不超过 4 个末位(按能量缓冲的精度)。情形: 三精度 × 三斜盒; 初始; Langevin 300 步; setParameter(共享的 "s" 与 "sB");
// 改表 + updateParametersInContext; 读 checkpoint; 邻居表初始容量 16(溢出扩容, 合并的表取各声明的最大值)。
// 另: CPU 平台宿主中转同样对照; 报错; XML(多模块写版本 2, 存读再存逐字相同; 单模块仍写版本 1)。
//
// 运行(GPU 节点): MOLINK_ABI_PROBE_LIB=<libmolink_abi_probe_cuda.so> ./test_multi_module_cuda

#include "MOLINKForce.h"
#include "openmm/Context.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/State.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/serialization/XmlSerializer.h"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace OpenMM;

static int failures = 0;
static std::string probeLib;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

static const int kAtoms = 3000;
static const double kCutoff = 1.0;
static const int kTable = 5;

static std::string intList(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i)
        s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

static std::string pairConfig(const std::vector<int>& a, const std::vector<int>& b, double eps, double dmax) {
    std::ostringstream cfg;
    cfg << "{\"pair\": {\"mode\": \"taper\", \"eps\": " << eps << ", \"d_max\": " << dmax
        << ", \"brute\": false, \"a\": " << intList(a) << ", \"b\": " << intList(b) << "}}";
    return cfg.str();
}

struct Spec {
    std::vector<int> a, b;               // 邻居表的组
    std::vector<std::vector<double>> k;  // 模块 0 / 3 的每粒子参数
    std::vector<double> table;           // 模块 3 的表 w
    int capacity = 0;                    // 模块 1 的邻居表初始容量
};

// 往 Force f 的模块 m 里填第 which 个模块的声明(which = 0..3)。
static void fillModule(MOLINKForce& f, int m, int which, const Spec& sp) {
    if (which == 0 || which == 3) {
        for (const char* p : {"k", "x0", "y0", "z0"})
            f.addPerParticleParameter(p, m);
        if (which == 3)
            f.addPerParticleParameter("g", m);
        f.addGlobalParameter(which == 0 ? "s" : "sD", which == 0 ? 1.0 : 0.7, m);
        for (int i = 0; i < kAtoms; ++i) {
            std::vector<double> p = sp.k[i];
            if (which == 3)
                p.push_back((double) (i % kTable));
            else
                p[0] *= 0.5;
            f.addParticle(p, m);
        }
        if (which == 3)
            f.setTableValues(f.addTable("w", {kTable}, m), sp.table, m);
    }
    else {
        for (const char* p : {"k", "x0", "y0", "z0"})
            f.addPerParticleParameter(p, m);
        f.addGlobalParameter(which == 1 ? "sB" : "s", which == 1 ? 1.3 : 1.0, m);
        for (int i = 0; i < kAtoms; ++i)
            f.addParticle({0.0, 0.0, 0.0, 0.0}, m);  // k = 0: 只有对势项
        const int l = f.addNeighborList("pair", sp.a, sp.b, which == 1 ? 0.6 : 0.5, m);
        if (which == 1)
            f.setNeighborListInitialCapacity(l, sp.capacity, m);
    }
}

static std::string moduleConfig(int which, const Spec& sp) {
    if (which == 1)
        return pairConfig(sp.a, sp.b, 3.5, 0.6);
    if (which == 2)
        return pairConfig(sp.a, sp.b, 2.0, 0.5);
    return "";
}

static MOLINKForce* makeMulti(const Spec& sp, int group) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(probeLib);
    f->setModuleConfig(moduleConfig(0, sp));
    fillModule(*f, 0, 0, sp);
    for (int which = 1; which < 4; ++which) {
        const int m = f->addModule(probeLib, moduleConfig(which, sp));
        fillModule(*f, m, which, sp);
    }
    f->setForceGroup(group);
    return f;
}

static MOLINKForce* makeSingle(const Spec& sp, int which, int group) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(probeLib);
    f->setModuleConfig(moduleConfig(which, sp));
    fillModule(*f, 0, which, sp);
    f->setForceGroup(group);
    return f;
}

struct Setup {
    System system;
    std::vector<Vec3> positions;
    Vec3 a, b, c;
    Spec spec;
};

static void makeSetup(Setup& s, unsigned seed, int capacity) {
    s.a = Vec3(3.2, 0, 0);
    s.b = Vec3(0.4, 3.4, 0);
    s.c = Vec3(0.5, 0.6, 3.6);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < kAtoms; ++i) {
        s.system.addParticle(12.0);
        nb->addParticle(0.0, 0.1, 0.0);  // 零电荷零 LJ: 只为让 OpenMM 建邻居表
        s.positions.push_back(s.a * u(gen) + s.b * u(gen) + s.c * u(gen));
    }
    for (int i = 0; i + 1 < kAtoms; i += 3)
        nb->addException(i, i + 1, 0.0, 0.1, 0.0);
    nb->setNonbondedMethod(NonbondedForce::CutoffPeriodic);
    nb->setCutoffDistance(kCutoff);
    nb->setForceGroup(0);
    s.system.addForce(nb);
    s.system.setDefaultPeriodicBoxVectors(s.a, s.b, s.c);
    for (int i = 0; i < kAtoms; i += 7)
        s.spec.a.push_back(i);
    for (int i = 0; i < kAtoms; i += 3)
        s.spec.b.push_back(i);
    for (int i = 0; i < kAtoms; ++i) {
        const double k = (i % 4 == 0) ? 50.0 + 100.0 * u(gen) : 0.0;
        s.spec.k.push_back({k, s.positions[i][0] + 0.1 * u(gen), s.positions[i][1], s.positions[i][2] - 0.1 * u(gen)});
    }
    for (int t = 0; t < kTable; ++t)
        s.spec.table.push_back(0.5 + 0.3 * t);
    s.spec.capacity = capacity;
    s.system.addForce(makeMulti(s.spec, 1));
    for (int which = 0; which < 4; ++which)
        s.system.addForce(makeSingle(s.spec, which, 2));
}

static bool sameForces(const std::vector<Vec3>& x, const std::vector<Vec3>& y) {
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i][0] != y[i][0] || x[i][1] != y[i][1] || x[i][2] != y[i][2])
            return false;
    return true;
}

// group 1(一个 Force 4 个模块)与 group 2(4 个 Force)比较; 先算 group 1。
static void compare(Context& ctx, const std::string& label, double eps) {
    State s1 = ctx.getState(State::Energy | State::Forces, false, 1 << 1);
    State s2 = ctx.getState(State::Energy | State::Forces, false, 1 << 2);
    const double e1 = s1.getPotentialEnergy(), e2 = s2.getPotentialEnergy();
    const double tol = 4 * eps * std::fabs(e2);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: forces bitwise equal; energy multi %.12g vs separate %.12g (|d| %.3g <= %.3g)",
                  label.c_str(), e1, e2, std::fabs(e1 - e2), tol);
    check(sameForces(s1.getForces(), s2.getForces()) && std::fabs(e1 - e2) <= tol && e2 > 0, buf);
}

static void runCase(Platform& cuda, const char* precision, int capacity) {
    std::printf("[CUDA %s, triclinic box, 4 modules vs 4 Forces, capacity %s]\n", precision,
                capacity ? std::to_string(capacity).c_str() : "auto");
    const double eps = std::string(precision) == "single" ? FLT_EPSILON : DBL_EPSILON;
    Setup s;
    makeSetup(s, 7, capacity);
    LangevinMiddleIntegrator integ(300.0, 1.0, 0.002);
    integ.setRandomNumberSeed(11);
    Context ctx(s.system, integ, cuda, {{"Precision", precision}});
    ctx.setPositions(s.positions);
    ctx.setVelocitiesToTemperature(300.0, 3);
    compare(ctx, "initial", eps);
    integ.step(300);
    compare(ctx, "after 300 Langevin steps", eps);

    // 全局参数: "s" 由模块 0 与模块 2 共用(两组里都是), "sB" 只有模块 1。下一次力评估生效。
    const double e0 = ctx.getState(State::Energy, false, 1 << 1).getPotentialEnergy();
    ctx.setParameter("s", 2.5);
    ctx.setParameter("sB", 0.4);
    const double e1 = ctx.getState(State::Energy, false, 1 << 1).getPotentialEnergy();
    check(e1 != e0, "setParameter(s, sB) changes the multi-module energy");
    compare(ctx, "after setParameter(s = 2.5, sB = 0.4)", eps);

    // 表: 模块 3 的 w, 两组都改, updateParametersInContext 之后下一次力评估生效。
    std::vector<double> w2 = {1.5, 0.1, 2.0, 0.0, 0.9};
    MOLINKForce& multi = dynamic_cast<MOLINKForce&>(s.system.getForce(1));
    MOLINKForce& single3 = dynamic_cast<MOLINKForce&>(s.system.getForce(5));
    multi.setTableValues(0, w2, 3);
    single3.setTableValues(0, w2);
    // 每粒子参数: 模块 0 的第 8 个粒子(两组都改)。
    std::vector<double> p;
    multi.getParticleParameters(8, p, 0);
    p[0] = 333.0;
    multi.setParticleParameters(8, p, 0);
    dynamic_cast<MOLINKForce&>(s.system.getForce(2)).setParticleParameters(8, p);
    const double e2 = ctx.getState(State::Energy, false, 1 << 1).getPotentialEnergy();
    multi.updateParametersInContext(ctx);
    single3.updateParametersInContext(ctx);
    dynamic_cast<MOLINKForce&>(s.system.getForce(2)).updateParametersInContext(ctx);
    const double e3 = ctx.getState(State::Energy, false, 1 << 1).getPotentialEnergy();
    check(e3 != e2, "setTableValues / setParticleParameters + updateParametersInContext change the energy");
    compare(ctx, "after table and particle update", eps);

    std::stringstream ckpt;
    ctx.createCheckpoint(ckpt);
    integ.step(100);
    ctx.loadCheckpoint(ckpt);
    compare(ctx, "after loadCheckpoint", eps);
    integ.step(200);
    compare(ctx, "200 more steps", eps);
}

static void runHost(const char* platformName) {
    std::printf("[%s platform: host staging, 4 modules vs 4 Forces]\n", platformName);
    Setup s;
    makeSetup(s, 5, 0);
    VerletIntegrator integ(0.001);
    Context ctx(s.system, integ, Platform::getPlatformByName(platformName));
    ctx.setPositions(s.positions);
    compare(ctx, "host staging", DBL_EPSILON);
}

static void expectThrow(const std::string& what, const std::string& needle, const std::function<void()>& fn) {
    std::string msg;
    try {
        fn();
    }
    catch (const OpenMMException& e) {
        msg = e.what();
    }
    check(msg.find(needle) != std::string::npos, what + (msg.empty() ? " (no exception)" : ": " + msg));
}

static void runErrorsAndSerialization(Platform& cuda) {
    std::printf("[errors, serialization]\n");
    expectThrow("addModule on another backend rejected", "only for 'abi.module'", [&] {
        MOLINKForce f("kokkos.restraint");
        f.addModule(probeLib, "");
    });
    expectThrow("addModule without a library rejected", "needs the path", [&] {
        MOLINKForce f("abi.module");
        f.addModule("", "");
    });
    expectThrow("module index out of range rejected", "out of range", [&] {
        MOLINKForce f("abi.module");
        f.addGlobalParameter("x", 1.0, 1);
    });
    expectThrow("create failure names the module", "module 1", [&] {
        Setup s;
        makeSetup(s, 1, 0);
        MOLINKForce* f = new MOLINKForce("abi.module");
        f->setModuleLibrary(probeLib);
        for (const char* p : {"k", "x0", "y0", "z0"})
            f->addPerParticleParameter(p);
        f->addGlobalParameter("s", 1.0);
        const int m = f->addModule(probeLib, "");
        f->addGlobalParameter("bad1", 1.0, m);  // abi_probe 要求恰好一个全局参数: create 失败
        f->addGlobalParameter("bad2", 1.0, m);
        f->setForceGroup(3);
        s.system.addForce(f);
        VerletIntegrator integ(0.001);
        Context ctx(s.system, integ, cuda);
    });

    Setup s;
    makeSetup(s, 3, 64);
    const MOLINKForce& multi = dynamic_cast<const MOLINKForce&>(s.system.getForce(1));
    std::stringstream s1, s2;
    XmlSerializer::serialize<Force>(&multi, "Force", s1);
    const std::string x1 = s1.str();
    std::istringstream in(x1);
    Force* back = XmlSerializer::deserialize<Force>(in);
    XmlSerializer::serialize<Force>(back, "Force", s2);
    const std::string x2 = s2.str();
    const MOLINKForce* g = dynamic_cast<const MOLINKForce*>(back);
    std::vector<double> t;
    if (g != nullptr && g->getNumModules() == 4)
        g->getTableValues(0, t, 3);
    check(x1 == x2 && x1.find("version=\"2\"") != std::string::npos && g != nullptr && g->getNumModules() == 4 &&
              g->getModuleConfig(1) == multi.getModuleConfig(1) && g->getNumGlobalParameters(2) == 1 &&
              g->getGlobalParameterName(0, 2) == "s" && g->getNumPerParticleParameters(3) == 5 &&
              g->getNumParticles(3) == kAtoms && t == s.spec.table && g->getNeighborListInitialCapacity(0, 1) == 64 &&
              g->getNeighborListCutoff(0, 2) == 0.5,
          "XML (4 modules) save -> load -> save identical (" + std::to_string(x1.size()) + " bytes), version 2, modules round-trip");
    delete back;
    const MOLINKForce& single = dynamic_cast<const MOLINKForce&>(s.system.getForce(2));
    std::stringstream s3;
    XmlSerializer::serialize<Force>(&single, "Force", s3);
    check(s3.str().find("version=\"1\"") != std::string::npos && s3.str().find("<Modules") == std::string::npos,
          "XML (1 module) still version 1 without <Modules>");
}

int main() {
    const char* lib = std::getenv("MOLINK_ABI_PROBE_LIB");
    if (lib == nullptr) {
        std::printf("set MOLINK_ABI_PROBE_LIB\n");
        return 2;
    }
    probeLib = lib;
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
            runCase(cuda, precision, 0);
        runCase(cuda, "mixed", 16);
        runHost("CPU");
        runErrorsAndSerialization(cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_multi_module_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
