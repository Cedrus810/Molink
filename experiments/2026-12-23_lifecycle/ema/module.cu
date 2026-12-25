// 有内部状态的示例模块:U = k/2 Σ_i |x_i − m_i|²,m 是历次求值坐标的平均(先用旧的 m 算力,再把这次的坐标算进去)。
//   config  {"k": kJ/mol/nm², "save_as": "ema/2"(缺省)| "ema/1", "refuse": true = 什么状态都不接受(验收用)}
//   状态    "ema/2":int64 次数 + float64 m[3N];旧格式 "ema/1" 只有 m[3N],按次数 1 接着算
#include "molink/module.hpp"

namespace {

__global__ void ema_kernel(const float* __restrict__ x, double* __restrict__ m, int n, long long count, double k, float* __restrict__ f,
                           double* __restrict__ energy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * n) return;
    const double d = count ? (double) x[i] - m[i] : 0.0;
    f[i] = (float) (-k * d);
    atomicAdd(energy, 0.5 * k * d * d);
    m[i] = count ? m[i] + d / (double) (count + 1) : (double) x[i];
}

struct Ema : molink::Module {
    static molink::Capabilities capabilities() {
        molink::Capabilities c;
        c.triclinic = true;
        return c;
    }
    explicit Ema(const molink::Create& c) : n(c.n_atoms), k(c.config["k"].number()) {
        if (c.config.has("save_as")) format = c.config["save_as"].str();
        if (c.config.has("refuse")) refuse = c.config["refuse"].boolean();
        mean.upload(std::vector<double>(3 * (size_t) n, 0.0));
    }
    void enqueue(cudaStream_t s, const molink::Buffers& b) override {
        cudaMemsetAsync(b.energy, 0, 8, s);
        ema_kernel<<<(3 * n + 127) / 128, 128, 0, s>>>(b.positions, mean.data(), n, count, k, b.forces, b.energy);
        ++count;
    }
    std::string state_format() const override { return format; }
    std::string save_state() override {
        const size_t head = format == "ema/2" ? 8 : 0;
        std::string out(head + 24 * (size_t) n, '\0');
        if (head) std::memcpy(&out[0], &count, 8);
        molink::cuda(cudaMemcpy(&out[head], mean.data(), 24 * (size_t) n, cudaMemcpyDeviceToHost), "download mean");
        return out;
    }
    void load_state(const std::string& f, const std::string& data) override {
        const size_t head = f == "ema/2" ? 8 : 0;
        if (refuse || (f != "ema/1" && f != "ema/2")) throw std::runtime_error("cannot read state format " + f);
        if (data.size() != head + 24 * (size_t) n) throw std::runtime_error("state is for another number of atoms");
        molink::cuda(cudaMemcpy(mean.data(), data.data() + head, 24 * (size_t) n, cudaMemcpyHostToDevice), "upload mean");
        if (head) std::memcpy(&count, data.data(), 8); else count = 1;
    }

    int n;
    double k;
    long long count = 0;
    std::string format = "ema/2";
    bool refuse = false;
    molink::DeviceArray<double> mean;
};

}  // namespace

MOLINK_MODULE(Ema)
