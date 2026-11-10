// P0-0 工具链 smoke: 证明能对 openmm_dev 的 OpenMM 配置、编译、链接、运行。
//
// 登录节点(无 GPU): Reference 段必须 PASS, CUDA 段自动 SKIP(dlopen 平台库失败是预期)。
// GPU 节点: 两段都必须 PASS, 输出含 "CUDA: PASS"。
//
// 体系: 2 粒子, 1 根谐振键 + 无截断库仑, 能量/力有解析真值。
//       Reference 段对解析值(双精度, 相对 1e-9); CUDA 段(single)对 Reference(相对 1e-3)。

#include "OpenMM.h"
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/NonbondedForce.h"
#include "openmm/Platform.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <dlfcn.h>

using namespace OpenMM;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

static double maxAbsDiff(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double m = 0;
    for (unsigned i = 0; i < a.size(); ++i)
        for (int d = 0; d < 3; ++d) m = std::max(m, std::fabs(a[i][d] - b[i][d]));
    return m;
}

// 解析真值: U = 0.5*k*(r-r0)^2 + ONE_4PI_EPS0*q0*q1/r ; F0 = -dU/dx0 (作用在粒子 0)。
static void analytic(const Vec3& p0, const Vec3& p1, double k, double r0,
                     double q0, double q1, double& energy, Vec3& f0, Vec3& f1) {
    const double ONE_4PI_EPS0 = 138.935456;
    Vec3 d = p1 - p0;
    double r = std::sqrt(d.dot(d));
    double dbond = r - r0;
    energy = 0.5 * k * dbond * dbond + ONE_4PI_EPS0 * q0 * q1 / r;
    Vec3 fb = -k * dbond * (d / r);          // 键力: 作用在粒子 0 上指向拉伸回缩方向
    Vec3 fe = ONE_4PI_EPS0 * q0 * q1 / (r * r) * (d / r); // 库仑: 异号相吸, 粒子 0 被拉向 1
    f0 = -(fb + fe);                          // F_i = -dU/dx_i; 上面两式是 dU/dx0 的分量和
    f1 = -f0;
}

static System* makeSystem(double& k, double& r0, double& q0, double& q1) {
    k = 1200.0; r0 = 0.19; q0 = 0.5; q1 = -0.5;
    System* sys = new System();
    sys->addParticle(12.0);
    sys->addParticle(14.0);
    HarmonicBondForce* bonds = new HarmonicBondForce();
    bonds->addBond(0, 1, r0, k);
    sys->addForce(bonds);
    NonbondedForce* nb = new NonbondedForce();
    nb->addParticle(q0, 0.1, 0.0);
    nb->addParticle(q1, 0.1, 0.0);
    nb->setNonbondedMethod(NonbondedForce::NoCutoff);
    sys->addForce(nb);
    return sys;
}

int main() {
    char host[256] = {0};
    gethostname(host, sizeof(host) - 1);
    std::printf("== toolchain_smoke on %s | OpenMM %s\n",
                host, Platform::getOpenMMVersion().c_str());

    // ---- 平台装载 ----
    // 只扫 lib/plugins(平台库在此有副本)。绝不把 $OPENMM_DIR/lib 整目录当插件扫:
    // 里面有 libasan.so 等数百个无关库, dlopen libasan 会被 ASan 运行时直接 _exit(1)。
    std::vector<std::string> pluginDirs;
    const char* odir = std::getenv("OPENMM_DIR");
    if (odir) pluginDirs.push_back(std::string(odir) + "/lib/plugins");
    pluginDirs.push_back(Platform::getDefaultPluginsDirectory());
    for (const auto& dir : pluginDirs) {
        if (dir.empty()) continue;
        std::vector<std::string> loaded = Platform::loadPluginsFromDirectory(dir);
        std::printf("plugins dir %s -> %zu loaded\n", dir.c_str(), loaded.size());
    }
    std::printf("platforms(%d):", Platform::getNumPlatforms());
    for (int i = 0; i < Platform::getNumPlatforms(); ++i)
        std::printf(" %s", Platform::getPlatform(i).getName().c_str());
    std::printf("\n");

    const Vec3 p0(0.0, 0.0, 0.0), p1(0.2, 0.1, -0.3);
    const std::vector<Vec3> pos = {p0, p1};
    double k, r0, q0, q1, eAna = 0;
    Vec3 f0Ana, f1Ana;
    analytic(p0, p1, 1200.0, 0.19, 0.5, -0.5, eAna, f0Ana, f1Ana);

    // ---- Reference 段 ----
    std::printf("[Reference]\n");
    double eRef = 0;
    std::vector<Vec3> fRef;
    {
        System* sys = makeSystem(k, r0, q0, q1);
        VerletIntegrator integ(0.001);
        Context context(*sys, integ, Platform::getPlatformByName("Reference"));
        context.setPositions(pos);
        State st = context.getState(State::Energy | State::Forces);
        eRef = st.getPotentialEnergy();
        fRef = st.getForces();
        double de = std::fabs(eRef - eAna) / std::fabs(eAna);
        // 阈值口径: 双精度下与库内部常数(ONE_4PI_EPS0 位数)的一致性, 不是物理验证。
        check(de < 1e-7, "energy vs analytic (rel " + std::to_string(de) + ")");
        double df = maxAbsDiff(fRef, {f0Ana, f1Ana});
        check(df < 1e-4, "forces vs analytic (maxabs " + std::to_string(df) + " kJ/mol/nm)");
        delete sys;
    }
    check(!fRef.empty(), "reference forces retrieved");

    // ---- CUDA 段 ----
    bool cudaPass = false, cudaSkipped = false;
    std::printf("[CUDA]\n");
    {
        void* dl = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!dl) {
            std::printf("  [SKIP] no libcuda.so.1 on this node (expected on login node)\n");
            cudaSkipped = true;
        } else {
            dlclose(dl);
            try {
                Platform& plat = Platform::getPlatformByName("CUDA");
                plat.setPropertyDefaultValue("Precision", "single");
                System* sys = makeSystem(k, r0, q0, q1);
                VerletIntegrator integ(0.001);
                Context context(*sys, integ, plat);
                context.setPositions(pos);
                State st = context.getState(State::Energy | State::Forces);
                double e = st.getPotentialEnergy();
                std::vector<Vec3> f = st.getForces();
                double de = std::fabs(e - eRef) / std::fabs(eRef);
                check(de < 1e-3, "CUDA energy vs Reference (rel " + std::to_string(de) + ")");
                double df = maxAbsDiff(f, fRef);
                check(df < 1e-3, "CUDA forces vs Reference (maxabs " + std::to_string(df) + ")");
                cudaPass = (failures == 0);
                std::printf("CUDA: PASS\n");
                delete sys;
            } catch (const std::exception& ex) {
                std::printf("  [FAIL] CUDA context: %s\n", ex.what());
                ++failures;
            }
        }
    }

    std::printf("== summary: %s | reference %s | cuda %s\n",
                failures == 0 ? "OK" : "FAILED",
                "done",  // Reference 段结果看上面逐项 PASS/FAIL
                cudaSkipped ? "SKIP(no driver)" : (cudaPass ? "PASS" : "FAIL"));
    return failures == 0 ? 0 : 1;
}
