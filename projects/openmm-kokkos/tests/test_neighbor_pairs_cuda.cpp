// 邻居表的验收(docs/NEIGHBOR_LIST_DESIGN.md §3 步 1–3)。
// 被测: MOLINKForce("abi.module") + addNeighborList, runtime 从 OpenMM 的 nonbonded 邻居表转出 neighbor_pairs。
// 模块: sdk/examples/abi_probe 的对势项, 同一个 Context 里放两份:
//   group 1  list 模式: 对来自 runtime 的邻居表
//   group 2  brute 模式: 模块自己枚举全部对(不用邻居表), 作对照
// 两份都按 r < d_max 取对、64 位定点求和(与顺序无关), 所以看到的对集合相同时, 能量与力逐位相同。判据因此是"相等":
//   count 模式: 能量 = d_max 内的对数(整数), 查对集合有没有缺、有没有重复;
//   taper 模式: U = e·Σ(1 - r²/d²)², 查力与能量。
// 情形(三精度; 三斜与直角盒): 初始; Langevin 600 步后(途中 OpenMM 会重排原子); setPositions 大位移后只算 group 1(只有
// MOLINK 组时 OpenMM 也要准备邻居表, §2.4); 先只算 nonbonded 的 group 0 再算 group 1(OpenMM 的重建标志已被清掉, §1.2 末段);
// 改盒子; 读 checkpoint; 容量设成 16 触发溢出扩容(§2.5); A×B 与 A 组内部两种表; 组有交集。
// 另: CPU 平台的宿主中转(§2.7)同样对照; 报错(无 cutoff、d_max > cutoff); XML 存读再存逐字相同。
//
// 运行(GPU 节点): MOLINK_ABI_PROBE_LIB=<libmolink_abi_probe_cuda.so> ./test_neighbor_pairs_cuda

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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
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
static const double kDmax = 0.6, kCutoff = 1.0;

static std::string intList(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i)
        s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

static MOLINKForce* makeProbe(const std::vector<int>& a, const std::vector<int>& b, bool brute, const char* mode, int group,
                              int capacity) {
    MOLINKForce* f = new MOLINKForce("abi.module");
    f->setModuleLibrary(probeLib);
    for (const char* p : {"k", "x0", "y0", "z0"})
        f->addPerParticleParameter(p);
    f->addGlobalParameter(brute ? "s_brute" : "s_list", 1.0);
    for (int i = 0; i < kAtoms; ++i)
        f->addParticle({0.0, 0.0, 0.0, 0.0});  // k = 0: 只有对势项
    std::ostringstream cfg;
    cfg << "{\"pair\": {\"mode\": \"" << mode << "\", \"eps\": 3.5, \"d_max\": " << kDmax << ", \"brute\": "
        << (brute ? "true" : "false") << ", \"a\": " << intList(a) << ", \"b\": " << intList(b) << "}}";
    f->setModuleConfig(cfg.str());
    if (!brute) {
        const int l = f->addNeighborList("pair", a, b, kDmax);
        f->setNeighborListInitialCapacity(l, capacity);
    }
    f->setForceGroup(group);
    return f;
}

struct Setup {
    System system;
    std::vector<Vec3> positions;
    Vec3 a, b, c;
};

static void makeSetup(Setup& s, bool triclinic, unsigned seed, bool cutoff = true) {
    s.a = Vec3(3.2, 0, 0);
    s.b = triclinic ? Vec3(0.4, 3.4, 0) : Vec3(0, 3.4, 0);
    s.c = triclinic ? Vec3(0.5, 0.6, 3.6) : Vec3(0, 0, 3.6);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    NonbondedForce* nb = new NonbondedForce();
    for (int i = 0; i < kAtoms; ++i) {
        s.system.addParticle(12.0);
        nb->addParticle(0.0, 0.1, 0.0);  // 零电荷零 LJ: 只为让 OpenMM 建邻居表
        s.positions.push_back(s.a * u(gen) + s.b * u(gen) + s.c * u(gen));
    }
    for (int i = 0; i + 1 < kAtoms; i += 3)  // 一些排除对, 让 exclusionTiles 不只是对角块
        nb->addException(i, i + 1, 0.0, 0.1, 0.0);
    nb->setNonbondedMethod(cutoff ? NonbondedForce::CutoffPeriodic : NonbondedForce::NoCutoff);
    nb->setCutoffDistance(kCutoff);
    nb->setForceGroup(0);
    s.system.addForce(nb);
    s.system.setDefaultPeriodicBoxVectors(s.a, s.b, s.c);
}

static bool sameForces(const std::vector<Vec3>& x, const std::vector<Vec3>& y) {
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i][0] != y[i][0] || x[i][1] != y[i][1] || x[i][2] != y[i][2])
            return false;
    return true;
}

// group 1(list)与 group 2(brute)比较; 先算 group 1(单独算 MOLINK 组)。
static void compare(Context& ctx, const std::string& label, bool count) {
    State sl = ctx.getState(State::Energy | State::Forces, false, 1 << 1);
    State sb = ctx.getState(State::Energy | State::Forces, false, 1 << 2);
    const double el = sl.getPotentialEnergy(), eb = sb.getPotentialEnergy();
    char buf[256];
    if (count)
        std::snprintf(buf, sizeof(buf), "%s: pair count list %.0f == brute %.0f (> 0)", label.c_str(), el, eb);
    else
        std::snprintf(buf, sizeof(buf), "%s: taper energy list %.10g == brute %.10g, forces bitwise equal", label.c_str(), el, eb);
    check(el == eb && eb > 0 && (count || sameForces(sl.getForces(), sb.getForces())), buf);
}

static void runCase(Platform& cuda, const char* precision, bool triclinic, bool selfList, const char* mode, int capacity) {
    const bool count = std::string(mode) == "count";
    std::printf("[CUDA %s, %s box, %s list, %s, capacity %s]\n", precision, triclinic ? "triclinic" : "rectangular",
                selfList ? "A-A" : "A-B", mode, capacity ? std::to_string(capacity).c_str() : "auto");
    Setup s;
    makeSetup(s, triclinic, 7);
    std::vector<int> a, b;
    for (int i = 0; i < kAtoms; i += 7)
        a.push_back(i);
    if (!selfList)
        for (int i = 0; i < kAtoms; i += 3)
            b.push_back(i);  // 与 a 在 21 的倍数上有交集
    s.system.addForce(makeProbe(a, b, false, mode, 1, capacity));
    s.system.addForce(makeProbe(a, b, true, mode, 2, 0));
    LangevinMiddleIntegrator integ(300.0, 1.0, 0.002);
    integ.setRandomNumberSeed(11);
    Context ctx(s.system, integ, cuda, {{"Precision", precision}});
    ctx.setPositions(s.positions);
    ctx.setVelocitiesToTemperature(300.0, 3);
    compare(ctx, "initial", count);
    integ.step(600);
    compare(ctx, "after 600 Langevin steps", count);

    // 大位移后直接只算 MOLINK 的 group 1(OpenMM 必须为这一组准备邻居表)。
    std::mt19937 gen(99);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<Vec3> moved;
    for (int i = 0; i < kAtoms; ++i)
        moved.push_back(s.a * u(gen) + s.b * u(gen) + s.c * u(gen));
    ctx.setPositions(moved);
    compare(ctx, "setPositions, then group 1 alone", count);

    // 先只算 nonbonded 的 group 0(它会重建 OpenMM 的表并更新 oldPositions), 再算 group 1。
    for (Vec3& p : moved)
        p += Vec3(0.3 * u(gen) - 0.15, 0.3 * u(gen) - 0.15, 0.3 * u(gen) - 0.15);
    ctx.setPositions(moved);
    ctx.getState(State::Energy, false, 1 << 0);
    compare(ctx, "setPositions, group 0 alone first, then group 1", count);

    // 改盒子(放大 5%, 坐标按比例)。
    ctx.setPeriodicBoxVectors(s.a * 1.05, s.b * 1.05, s.c * 1.05);
    std::vector<Vec3> scaled;
    for (const Vec3& p : moved)
        scaled.push_back(p * 1.05);
    ctx.setPositions(scaled);
    compare(ctx, "box scaled by 1.05", count);

    // checkpoint: 存, 跑, 读回。
    std::stringstream ckpt;
    ctx.createCheckpoint(ckpt);
    integ.step(200);
    ctx.loadCheckpoint(ckpt);
    compare(ctx, "after loadCheckpoint", count);
    integ.step(300);
    compare(ctx, "300 more steps", count);
}

static void runHost(const char* platformName) {
    std::printf("[%s platform: host staging]\n", platformName);
    Setup s;
    makeSetup(s, true, 5);
    std::vector<int> a, b;
    for (int i = 0; i < kAtoms; i += 7)
        a.push_back(i);
    for (int i = 0; i < kAtoms; i += 3)
        b.push_back(i);
    s.system.addForce(makeProbe(a, b, false, "taper", 1, 0));
    s.system.addForce(makeProbe(a, b, true, "taper", 2, 0));
    VerletIntegrator integ(0.001);
    Context ctx(s.system, integ, Platform::getPlatformByName(platformName));
    ctx.setPositions(s.positions);
    compare(ctx, "taper", false);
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
    std::vector<int> a = {0, 7, 14}, b = {3, 6};
    expectThrow("no cutoff in the System rejected", "needs a NonbondedForce", [&] {
        Setup s;
        makeSetup(s, false, 1, false);
        s.system.addForce(makeProbe(a, b, false, "count", 1, 0));
        VerletIntegrator integ(0.001);
        Context ctx(s.system, integ, cuda);
    });
    expectThrow("d_max above the nonbonded cutoff rejected", "> the nonbonded cutoff", [&] {
        Setup s;
        makeSetup(s, false, 1);
        MOLINKForce* f = makeProbe(a, b, true, "count", 1, 0);  // brute 模式: 模块不要求表, 只测 runtime 的检查
        f->addNeighborList("too_far", a, b, 1.5);
        s.system.addForce(f);
        VerletIntegrator integ(0.001);
        Context ctx(s.system, integ, cuda);
    });
    expectThrow("addNeighborList on another backend rejected", "only for 'abi.module'", [&] {
        MOLINKForce f("kokkos.restraint");
        f.addNeighborList("x", a, b, 0.5);
    });
    expectThrow("repeated atom in a group rejected", "repeats an atom", [&] {
        MOLINKForce f("abi.module");
        f.addNeighborList("x", {1, 2, 1}, {}, 0.5);
    });
    MOLINKForce* f = makeProbe(a, b, false, "taper", 1, 64);
    f->addNeighborList("second", b, {}, 0.4);
    std::stringstream s1, s2;
    XmlSerializer::serialize<Force>(f, "Force", s1);
    const std::string x1 = s1.str();
    std::istringstream in(x1);
    Force* back = XmlSerializer::deserialize<Force>(in);
    XmlSerializer::serialize<Force>(back, "Force", s2);
    const std::string x2 = s2.str();
    const MOLINKForce* g = dynamic_cast<const MOLINKForce*>(back);
    check(x1 == x2 && g != nullptr && g->getNumNeighborLists() == 2 && g->getNeighborListGroupA(0) == a &&
              g->getNeighborListGroupB(0) == b && g->getNeighborListCutoff(1) == 0.4 && g->getNeighborListGroupB(1).empty() &&
              g->getNeighborListInitialCapacity(0) == 64,
          "XML save -> load -> save identical (" + std::to_string(x1.size()) + " bytes), neighbor lists round-trip");
    delete back;
    delete f;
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
            for (const char* mode : {"count", "taper"})
                runCase(cuda, precision, true, false, mode, 0);
        runCase(cuda, "mixed", false, false, "count", 0);
        runCase(cuda, "mixed", true, true, "count", 0);
        runCase(cuda, "mixed", true, true, "taper", 0);
        runCase(cuda, "mixed", true, false, "count", 16);
        runCase(cuda, "mixed", true, true, "taper", 16);
        runHost("CPU");
        runErrorsAndSerialization(cuda);
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_neighbor_pairs_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
