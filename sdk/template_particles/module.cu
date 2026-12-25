// @NAME@:模板力 U = s · Σᵢ kᵢ · V(|xᵢ − x0ᵢ|):每粒子参数 k, x0, y0, z0;V 是一张表(均匀三次 B 样条系数)。把物理换成自己的。
//   config        {"spacing": h (nm)}
//   globals       一个:s
//   per_particle  k, x0, y0, z0(nm);k = 0 的原子不参与
//   tables        一张一维表 c:V(r) = Σₘ cₘ B(r/h − m),r < (n − 3)·h;更远处 V 取末端的值、力为 0
#include "molink/module.hpp"

namespace {

// 表和参数的指针只在本次 enqueue 有效:每次从 Buffers 取,不要存下来
__device__ void spline(const double* c, int n, double h, double r, double& v, double& dv) {
    const double end = (double) (n - 3), u = r / h;
    const bool outside = u >= end;
    int i = outside ? n - 4 : (int) u;
    const double t = outside ? 1.0 : u - i, q = 1.0 - t;
    const double w[4] = {q * q * q / 6, (3 * t * t * t - 6 * t * t + 4) / 6, (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6, t * t * t / 6};
    const double d[4] = {-q * q / 2, (3 * t * t - 4 * t) / 2, (-3 * t * t + 2 * t + 1) / 2, t * t / 2};
    v = dv = 0.0;
    for (int m = 0; m < 4; ++m) { v += w[m] * c[i + m]; dv += d[m] * c[i + m]; }
    dv = outside ? 0.0 : dv / h;
}

__global__ void particle_kernel(const float* __restrict__ x, const double* __restrict__ params, const double* __restrict__ table, int n_table, double h,
                                int n, double scale, molink::Box box, unsigned long long* __restrict__ forces, int stride, double* __restrict__ energy,
                                double* __restrict__ atom_energies, double* __restrict__ derivatives) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* p = params + 4 * i;   // 每个原子一行,列的顺序就是 per_particle 的顺序;原子是 system 序
    if (p[0] == 0.0) return;
    double d[3], s[3], v, dv;
    for (int k = 0; k < 3; ++k) d[k] = (double) x[3 * i + k] - p[1 + k];
    box.image(d, s);
    const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    spline(table, n_table, h, r, v, dv);
    const double e = scale * p[0] * v, c = r > 0.0 ? scale * p[0] * dv / r : 0.0;
    for (int k = 0; k < 3; ++k) molink::add_fixed(forces, stride, i, k, -c * d[k]);   // F = −∂U/∂x
    atomicAdd(energy, e);
    if (atom_energies) atomicAdd(&atom_energies[i], e);
    if (derivatives) atomicAdd(&derivatives[0], p[0] * v);   // ∂U/∂s
}

struct @CLASS@ : molink::Module {
    static molink::Capabilities capabilities() {
        molink::Capabilities c;
        c.force_format = "int64_fixed_2p32";
        c.atom_energies = c.parameter_derivatives = c.triclinic = true;   // 参考点固定在空间里,没有定义维里
        return c;
    }

    explicit @CLASS@(const molink::Create& c) : n_atoms(c.n_atoms), stride(c.force_stride) {
        if (c.globals.size() != 1) throw std::runtime_error("needs one global parameter (the scale)");
        if (c.per_particle != std::vector<std::string>{"k", "x0", "y0", "z0"}) throw std::runtime_error("needs the per-particle parameters k, x0, y0, z0");
        const std::vector<molink::Json> tables = c.all.has("tables") ? c.all["tables"].list() : std::vector<molink::Json>();
        if (tables.size() != 1 || tables[0]["shape"].size() != 1) throw std::runtime_error("needs one one-dimensional table");
        n_table = tables[0]["shape"][0].integer();
        offset = tables[0]["offset"].integer();   // 本模块的几张表放在同一块缓冲里,这张从第 offset 个 double 开始
        h = c.config["spacing"].number();
        if (n_table < 4 || !(h > 0)) throw std::runtime_error("needs at least 4 coefficients and spacing > 0");
    }

    void enqueue(cudaStream_t s, const molink::Buffers& b) override {
        if (!b.particle_params || !b.tables) throw std::runtime_error("particle_params or tables is not bound");
        // energy / atom_energies / parameter_derivatives 每次都要写满;定点力由 runtime 清零
        cudaMemsetAsync(b.energy, 0, 8, s);
        if (b.atom_energies) cudaMemsetAsync(b.atom_energies, 0, 8 * (size_t) n_atoms, s);
        if (b.parameter_derivatives) cudaMemsetAsync(b.parameter_derivatives, 0, 8, s);
        particle_kernel<<<(n_atoms + 127) / 128, 128, 0, s>>>(b.positions, b.particle_params, b.tables + offset, n_table, h, n_atoms, b.globals[0], b.box,
                                                             b.forces_fixed64, stride, b.energy, b.atom_energies, b.parameter_derivatives);
    }

    int n_atoms, stride, n_table = 0, offset = 0;
    double h = 0;
};

}  // namespace

MOLINK_MODULE(@CLASS@)
