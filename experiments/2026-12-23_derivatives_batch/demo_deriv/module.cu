// demo_deriv:模板力 U = s · Σ k/2 (r − r0)²,键表写在 config 里,s 是全局参数。把物理换成自己的。
//   config   {"bonds": [[i, j, r0 (nm), k (kJ/mol/nm²)], …]}
//   globals  一个:s
#include "molink/module.hpp"

namespace {

struct Bond { int i, j; double r0, k; };

__global__ void bond_kernel(const float* __restrict__ x, const Bond* __restrict__ bonds, int n, double scale, molink::Box box,
                            unsigned long long* __restrict__ forces, int stride, double* __restrict__ energy,
                            double* __restrict__ virial, double* __restrict__ atom_energies, double* __restrict__ derivatives) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    const Bond q = bonds[b];
    double d[3], s[3];
    for (int k = 0; k < 3; ++k) d[k] = (double) x[3 * q.j + k] - (double) x[3 * q.i + k];
    box.image(d, s);
    const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double e = 0.5 * scale * q.k * (r - q.r0) * (r - q.r0), c = scale * q.k * (r - q.r0) / r;  // dU/dd = c d
    for (int k = 0; k < 3; ++k) {
        molink::add_fixed(forces, stride, q.i, k, c * d[k]);   // F = −∂U/∂x
        molink::add_fixed(forces, stride, q.j, k, -c * d[k]);
    }
    atomicAdd(energy, e);
    if (derivatives) atomicAdd(&derivatives[0], 0.5 * q.k * (r - q.r0) * (r - q.r0));  // ∂U/∂s
    if (atom_energies) {
        atomicAdd(&atom_energies[q.i], 0.5 * e);
        atomicAdd(&atom_energies[q.j], 0.5 * e);
    }
    if (virial)                                               // d = s h,分数坐标固定:∂E/∂h_ak = s_a ∂U/∂d_k
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 3; ++k) atomicAdd(&virial[3 * a + k], s[a] * c * d[k]);
}

struct DemoDeriv : molink::Module {
    static molink::Capabilities capabilities() {
        molink::Capabilities c;
        c.force_format = "int64_fixed_2p32";
        c.virial = c.atom_energies = c.parameter_derivatives = c.triclinic = true;
        return c;
    }

    explicit DemoDeriv(const molink::Create& c) : n_atoms(c.n_atoms), stride(c.force_stride) {
        if (c.globals.size() != 1) throw std::runtime_error("needs one global parameter (the scale)");
        std::vector<Bond> v;
        for (const molink::Json& b : c.config["bonds"].list()) v.push_back({c.atom(b[0]), c.atom(b[1]), b[2].number(), b[3].number()});
        bonds.upload(v);
    }

    void enqueue(cudaStream_t s, const molink::Buffers& b) override {
        // energy / virial / atom_energies / parameter_derivatives 每次都要写满;定点力由 runtime 清零
        cudaMemsetAsync(b.energy, 0, 8, s);
        if (b.virial) cudaMemsetAsync(b.virial, 0, 72, s);
        if (b.atom_energies) cudaMemsetAsync(b.atom_energies, 0, 8 * (size_t) n_atoms, s);
        if (b.parameter_derivatives) cudaMemsetAsync(b.parameter_derivatives, 0, 8, s);
        const int n = (int) bonds.size();
        if (n) bond_kernel<<<(n + 127) / 128, 128, 0, s>>>(b.positions, bonds.data(), n, b.globals[0], b.box, b.forces_fixed64, stride,
                                                           b.energy, b.virial, b.atom_energies, b.parameter_derivatives);
    }

    int n_atoms, stride;
    molink::DeviceArray<Bond> bonds;
};

}  // namespace

MOLINK_MODULE(DemoDeriv)
