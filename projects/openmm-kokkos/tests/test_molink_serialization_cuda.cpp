// MOLINKForce 的 XML 序列化(src/MOLINKForceProxy.cpp; docs/ABI_MODULE_LOADER_DESIGN.md §2.6)。
//
// 同一个 System 里放三种 MOLINKForce, 各占一个 force group:
//   group 1  kokkos.restraint + 全局参数 "lam"(槽 scale)
//   group 2  abi.module(abi_probe): 每粒子参数 k, x0, y0, z0, g + 全局参数 s + 表 w + 实例配置 + 名字
//   group 3  abi.tool_s + M4 执行顺序
// 检查: (1) 存 -> 读 -> 再存, 两份 XML 逐字相同; (2) 读回来的每个字段与原来相同;
//       (3) 原 System 与读回的 System 各建一个 Context(CUDA mixed, DeterministicForces), 同坐标下每个 group 的力逐位相同,
//           能量差 <= (N+1)·2^-53·|E|(能量缓冲按原子加, 加的先后不定)。
//
// 运行(GPU 节点): MOLINK_ABI_PROBE_LIB=<…> MOLINK_TOOL_S_CUDA_LIB=<…> ./test_molink_serialization_cuda

#include "MOLINKForce.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/serialization/XmlSerializer.h"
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

static std::string toXml(const System& sys) {
    std::stringstream ss;
    XmlSerializer::serialize<System>(&sys, "System", ss);
    return ss.str();
}

static MOLINKForce& molinkForce(System& sys, int index) {
    return dynamic_cast<MOLINKForce&>(sys.getForce(index));
}

static bool sameFields(const MOLINKForce& a, const MOLINKForce& b) {
    if (a.getBackend() != b.getBackend() || a.getVariant() != b.getVariant() || a.getModuleLibrary() != b.getModuleLibrary() ||
        a.getModuleConfig() != b.getModuleConfig() || a.usesPeriodicBoundaryConditions() != b.usesPeriodicBoundaryConditions() ||
        a.getForceGroup() != b.getForceGroup() || a.getName() != b.getName() || a.getExecutionOrder() != b.getExecutionOrder() ||
        a.getNumPerParticleParameters() != b.getNumPerParticleParameters() || a.getNumParticles() != b.getNumParticles() ||
        a.getNumGlobalParameters() != b.getNumGlobalParameters() || a.getNumTables() != b.getNumTables())
        return false;
    for (int i = 0; i < a.getNumPerParticleParameters(); ++i)
        if (a.getPerParticleParameterName(i) != b.getPerParticleParameterName(i))
            return false;
    for (int i = 0; i < a.getNumGlobalParameters(); ++i)
        if (a.getGlobalParameterName(i) != b.getGlobalParameterName(i) ||
            a.getGlobalParameterDefaultValue(i) != b.getGlobalParameterDefaultValue(i))
            return false;
    std::vector<double> pa, pb;
    for (int i = 0; i < a.getNumParticles(); ++i) {
        a.getParticleParameters(i, pa);
        b.getParticleParameters(i, pb);
        if (pa != pb)
            return false;
    }
    for (int t = 0; t < a.getNumTables(); ++t) {
        a.getTableValues(t, pa);
        b.getTableValues(t, pb);
        if (a.getTableName(t) != b.getTableName(t) || a.getTableShape(t) != b.getTableShape(t) || pa != pb)
            return false;
    }
    return true;
}

int main() {
    const char* probe = std::getenv("MOLINK_ABI_PROBE_LIB");
    const char* toolS = std::getenv("MOLINK_TOOL_S_CUDA_LIB");
    if (probe == nullptr || toolS == nullptr) {
        std::printf("set MOLINK_ABI_PROBE_LIB and MOLINK_TOOL_S_CUDA_LIB\n");
        return 2;
    }
    try {
        std::vector<std::string> dirs;
        if (const char* odir = std::getenv("OPENMM_DIR"))
            dirs.push_back(std::string(odir) + "/lib/plugins");
        dirs.push_back(Platform::getDefaultPluginsDirectory());
        dirs.push_back(std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") ? std::getenv("OPENMM_KOKKOS_PLUGIN_DIR") : KOKKOS_PLUGIN_DIR);
        for (const auto& dir : dirs)
            Platform::loadPluginsFromDirectory(dir);
        Platform& cuda = Platform::getPlatformByName("CUDA");

        const int n = 200;
        std::mt19937 gen(71);
        std::uniform_real_distribution<double> unit(0.0, 3.0), shift(-0.5, 0.5), kDist(100.0, 2000.0);
        std::vector<Vec3> pos(n), ref(n);
        std::vector<double> k(n);
        for (int i = 0; i < n; ++i) {
            pos[i] = Vec3(unit(gen), unit(gen), unit(gen));
            ref[i] = pos[i] + Vec3(shift(gen), shift(gen), shift(gen));
            k[i] = kDist(gen);
        }
        System sys;
        for (int i = 0; i < n; ++i)
            sys.addParticle(12.0);

        MOLINKForce* restraint = new MOLINKForce("kokkos.restraint");
        restraint->addGlobalParameter("lam", 0.6);
        for (int i = 0; i < n; ++i)
            restraint->addParticle({k[i], ref[i][0], ref[i][1], ref[i][2]});
        restraint->setForceGroup(1);
        sys.addForce(restraint);

        MOLINKForce* module = new MOLINKForce("abi.module");
        module->setModuleLibrary(probe);
        module->setModuleConfig("{\"note\": \"abi_probe ignores config\", \"list\": [1, 2]}");
        module->setName("probe with table");
        for (const char* p : {"k", "x0", "y0", "z0", "g"})
            module->addPerParticleParameter(p);
        module->addGlobalParameter("s", 1.3);
        module->setTableValues(module->addTable("w", {3}), {0.5, 1.0, 2.0});
        for (int i = 0; i < n; ++i)
            module->addParticle({0.5 * k[i], ref[i][0] + 0.1, ref[i][1], ref[i][2], (double) (i % 3)});
        module->setForceGroup(2);
        sys.addForce(module);

        MOLINKForce* tool = new MOLINKForce("abi.tool_s");
        tool->setModuleLibrary(toolS);
        for (int i = 0; i < n; ++i)
            tool->addParticle({ref[i][0], ref[i][1], ref[i][2] - 0.1});
        std::vector<std::string> order;
        for (const MOLINKTask& t : MOLINKForce::getBackendTasks("abi.tool_s"))
            order.push_back(t.id);
        tool->setExecutionOrder(order);
        tool->setForceGroup(3);
        sys.addForce(tool);

        std::printf("[XML round trip]\n");
        const std::string xml1 = toXml(sys);
        std::stringstream in(xml1);
        std::unique_ptr<System> back(XmlSerializer::deserialize<System>(in));
        const std::string xml2 = toXml(*back);
        check(xml1 == xml2, "serialize -> deserialize -> serialize gives identical XML (" + std::to_string(xml1.size()) + " bytes)");
        check(xml1.find("type=\"MOLINKForce\"") != std::string::npos, "XML carries type=\"MOLINKForce\"");
        const char* labels[3] = {"kokkos.restraint + global", "abi.module + table + config + name", "abi.tool_s + execution order"};
        for (int f = 0; f < 3; ++f)
            check(sameFields(molinkForce(sys, f), molinkForce(*back, f)), std::string("all fields equal: ") + labels[f]);

        std::printf("[Context from the original vs the deserialized System, CUDA mixed, DeterministicForces]\n");
        const std::map<std::string, std::string> props = {{"Precision", "mixed"}, {"DeterministicForces", "true"}};
        VerletIntegrator i1(0.001), i2(0.001);
        Context c1(sys, i1, cuda, props), c2(*back, i2, cuda, props);
        c1.setPositions(pos);
        c2.setPositions(pos);
        for (int g = 1; g <= 3; ++g) {
            State s1 = c1.getState(State::Energy | State::Forces, false, 1 << g);
            State s2 = c2.getState(State::Energy | State::Forces, false, 1 << g);
            double dF = maxAbsDiff(s1.getForces(), s2.getForces());
            double dE = std::fabs(s1.getPotentialEnergy() - s2.getPotentialEnergy());
            double eTol = (n + 1) * std::ldexp(1.0, -53) * std::fabs(s1.getPotentialEnergy());
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: forces bitwise equal (max|dF| %.3e), |dE| %.3e <= %.3e (E %.6f)",
                          labels[g - 1], dF, dE, eTol, s1.getPotentialEnergy());
            check(dF == 0.0 && dE <= eTol, buf);
        }
        check(c2.getParameter("lam") == 0.6 && c2.getParameter("s") == 1.3, "global parameter defaults restored in the Context");
    }
    catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++failures;
    }
    std::printf("== test_molink_serialization_cuda: %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
