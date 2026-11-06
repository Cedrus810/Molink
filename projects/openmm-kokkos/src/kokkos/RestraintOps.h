#ifndef OPENMM_KOKKOS_RESTRAINTOPS_H_
#define OPENMM_KOKKOS_RESTRAINTOPS_H_

/* Kokkos 算子核心: 每粒子谐和位置约束。
 * 同一份 functor 主体在三条后端路径上编译(设计文档 §3-P1-3):
 *   - Kokkos Serial / OpenMP (登录节点开发与验证)
 *   - Kokkos CUDA (CUDA 平台插件)
 *
 * 数学: U_i = 0.5 k_i |D_i|^2, F_i = -k_i D_i, D_i = x_i - xref_i。
 * 周期最小镜像采用分数坐标取整法(与 OpenMM Reference/CUDA 的 bonded 路径一致):
 *   f = recip * D;  f -= rint(f);  D' = f.x*a + f.y*b + f.z*c
 * 其中 a、b、c 为盒向量(行), recip 的行为对应倒易向量(a*, b*, c*)。
 */

#include <Kokkos_Core.hpp>

namespace OpenMMKokkos {

// 就近取整、半数到偶 —— 与 CUDA rint / C nearbyint 同语义的可移植实现。
KOKKOS_INLINE_FUNCTION
double kokkosRint(double x) {
    double f = Kokkos::floor(x);
    double d = x - f;  // [0, 1)
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1.0;
    long long fi = (long long) f;
    return (fi % 2 == 0) ? (double) fi : (double) (fi + 1);
}

struct BoxVectors {
    // 盒向量(行)与其倒易向量(行)。倒易向量 = 逆转置的行, 即 a* = (b x c)/V 等。
    double ax = 0, ay = 0, az = 0;
    double bx = 0, by = 0, bz = 0;
    double cx = 0, cy = 0, cz = 0;
    double iax = 0, iay = 0, iaz = 0;
    double ibx = 0, iby = 0, ibz = 0;
    double icx = 0, icy = 0, icz = 0;

    void computeReciprocal() {
        double bxcx = by * cz - bz * cy;
        double bxcy = bz * cx - bx * cz;
        double bxcz = bx * cy - by * cx;
        double vol = ax * bxcx + ay * bxcy + az * bxcz;  // a . (b x c)
        double inv = 1.0 / vol;
        iax = bxcx * inv;  iay = bxcy * inv;  iaz = bxcz * inv;                                   // a*
        ibx = (cy * az - cz * ay) * inv;  iby = (cz * ax - cx * az) * inv;  ibz = (cx * ay - cy * ax) * inv;  // b*
        icx = (ay * bz - az * by) * inv;  icy = (az * bx - ax * bz) * inv;  icz = (ax * by - ay * bx) * inv;  // c*
    }
};

KOKKOS_INLINE_FUNCTION
void minimumImage(double& dx, double& dy, double& dz, const BoxVectors& box) {
    // 倒易向量按行存放: f_j = sum_i D_i * (recip_j)_i, 分量展开。
    double fx = box.iax * dx + box.iay * dy + box.iaz * dz;
    double fy = box.ibx * dx + box.iby * dy + box.ibz * dz;
    double fz = box.icx * dx + box.icy * dy + box.icz * dz;
    fx -= kokkosRint(fx);
    fy -= kokkosRint(fy);
    fz -= kokkosRint(fz);
    dx = fx * box.ax + fy * box.bx + fz * box.cx;
    dy = fx * box.ay + fy * box.by + fz * box.cy;
    dz = fx * box.az + fy * box.bz + fz * box.cz;
}

/* 力与能量 functor: 覆盖全部 numAtoms 粒子, k[i] <= 0 时跳过(该粒子无约束)。
 * 模板参数:
 *   ExecSpace  - 执行空间(Serial/OpenMP/Cuda)
 *   PosView    - 位置 view (N,3), 值类型 float/double(host 路径为 double)
 *   ForceView  - 输出力 view (N,3), 累加语义(Kokkos::atomic_add)
 *   ParamView  - 参数 view (N,4): k, xrefx, xrefy, xrefz (double)
 */
template <class ExecSpace, class PosView, class ForceView, class ParamView>
struct RestraintForceFunctor {
    using size_type = typename PosView::size_type;
    PosView pos;
    ForceView force;
    ParamView params;
    BoxVectors box;
    bool periodic;
    bool includeForces;
    double scale = 1.0;  // 全局槽 "scale": U 与 F 整体乘 scale(k_i <= 0 的粒子仍跳过)

    KOKKOS_FUNCTION
    void operator()(const size_type i, double& energySum) const {
        double k = params(i, 0);
        if (k <= 0.0)
            return;
        k *= scale;  // scale == 1 时乘法精确, 结果与无此槽时逐位相同
        double dx = (double) pos(i, 0) - params(i, 1);
        double dy = (double) pos(i, 1) - params(i, 2);
        double dz = (double) pos(i, 2) - params(i, 3);
        if (periodic)
            minimumImage(dx, dy, dz, box);
        energySum += 0.5 * k * (dx * dx + dy * dy + dz * dz);
        if (includeForces) {
            Kokkos::atomic_add(&force(i, 0), -k * dx);
            Kokkos::atomic_add(&force(i, 1), -k * dy);
            Kokkos::atomic_add(&force(i, 2), -k * dz);
        }
    }
};

} // namespace OpenMMKokkos

#endif /*OPENMM_KOKKOS_RESTRAINTOPS_H_*/
