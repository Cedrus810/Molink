/*
 * buffer_stats — statistics of a shared buffer, accumulated on the GPU (2026-12-23; docs/DESIGN_2026-12-23_BUFFER_STATS.md).
 *
 * Reads one shared buffer of a module graph and keeps, per series, the count, sum, sum of squares, minimum and maximum and
 * optionally a histogram over all samples. Gives no forces and writes no buffer; use it as an observe-only module, so it runs in
 * MOLINKForce.observe() only. Nothing is copied to the host until the result is read, as the module state
 * (MOLINKForce.getModuleState; decoded by molink/forces/buffer_stats.py). The state also makes a restart go on accumulating.
 *
 * Config: {"name": label, "buffer": name, "dtype": "float32" | "float64" | "int32", "rows": n, "components": c (1),
 *          "norm": false, "histogram": {"min", "max", "bins"} (optional), "count_buffer": name (optional), "edge_set": name (optional)}
 *   The buffer holds rows x components values. norm = false: one series per component; true: one series, the length of each row.
 *   count_buffer: int32, entry 0 = the rows in use (edge_builder "count"); entry 1 > 0 = the producer dropped rows, an error.
 *   edge_set: required of both buffers' contracts (docs/MODULE_DATAFLOW_DESIGN.md §11), so rows and count belong together.
 *
 * A sample is one configuration: when the positions are bitwise those of the previous evaluation, the new values replace the
 * previous sample instead of adding one. OpenMM repeats an evaluation when it enlarges its neighbor list, and the first pass has
 * an incomplete list. Sums are reduced in a fixed order, so they do not depend on thread scheduling.
 */
#include "molink/module.hpp"

#include <cstdint>
#include <limits>

namespace {

constexpr int kBlock = 256;

struct Moments {
    double n, sum, sum2, lo, hi, bad;  // bad: values that are not finite (in none of the others)
};

__host__ __device__ inline Moments none() {
    return Moments{0.0, 0.0, 0.0, 1.7976931348623157e308, -1.7976931348623157e308, 0.0};
}

__host__ __device__ inline Moments add(const Moments& a, const Moments& b) {
    return Moments{a.n + b.n, a.sum + b.sum, a.sum2 + b.sum2, a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi, a.bad + b.bad};
}

enum { DIFFERS = 0, HAVE = 1, SAMPLES = 2, DROPPED = 3, N_COUNTERS = 4 };

__global__ void differ_kernel(const int* __restrict__ pos, const int* __restrict__ before, int n, long long* counters) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        if (pos[i] != before[i]) counters[DIFFERS] = 1;  // every writer stores the same value
}

// the previous sample is final once another configuration arrives
__global__ void commit_kernel(const long long* __restrict__ counters, const Moments* __restrict__ last, Moments* __restrict__ total, int series,
                              const unsigned long long* __restrict__ last_hist, unsigned long long* __restrict__ total_hist, int bins) {
    if (!counters[DIFFERS] || !counters[HAVE]) return;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < series) total[t] = add(total[t], last[t]);
    for (int k = t; k < bins; k += blockDim.x * gridDim.x) total_hist[k] += last_hist[k];
}

__global__ void count_kernel(long long* counters, const int* __restrict__ used, bool has_flag) {
    if (counters[DIFFERS] && counters[HAVE]) ++counters[SAMPLES];
    counters[HAVE] = 1;
    if (used != nullptr && has_flag && used[1] > 0) counters[DROPPED] = 1;
}

// one block = 256 rows; hist: per series [below, bins..., above]
template <class T>
__global__ void chunk_kernel(const T* __restrict__ x, const int* __restrict__ used, int rows, int c, bool norm, int series, double lo,
                             double width, int bins, Moments* __restrict__ part, unsigned long long* __restrict__ hist) {
    __shared__ Moments w[kBlock];
    const int limit = used == nullptr ? rows : min(max(used[0], 0), rows), t = threadIdx.x;
    const long long row = (long long) blockIdx.x * kBlock + t;
    for (int s = 0; s < series; ++s) {
        Moments m = none();
        if (row < limit) {
            double v = 0.0;
            if (norm) {
                for (int k = 0; k < c; ++k) {
                    const double e = (double) x[row * c + k];
                    v += e * e;
                }
                v = sqrt(v);
            } else {
                v = (double) x[row * c + s];
            }
            if (v - v == 0.0) {
                m = Moments{1.0, v, v * v, v, v, 0.0};
                if (bins > 0) {
                    const double q = (v - lo) / width;
                    const int b = q < 0.0 ? 0 : q >= (double) bins ? bins + 1 : (int) q + 1;
                    atomicAdd(&hist[(long long) s * (bins + 2) + b], 1ull);
                }
            } else {
                m.bad = 1.0;
            }
        }
        w[t] = m;
        __syncthreads();
        for (int d = kBlock / 2; d > 0; d /= 2) {
            if (t < d) w[t] = add(w[t], w[t + d]);
            __syncthreads();
        }
        if (t == 0) part[(long long) blockIdx.x * series + s] = w[0];
        __syncthreads();
    }
}

// one block, one thread per series: the chunks in order
__global__ void gather_kernel(const Moments* __restrict__ part, int chunks, int series, Moments* __restrict__ last) {
    const int s = threadIdx.x;
    if (s >= series) return;
    Moments m = none();
    for (int k = 0; k < chunks; ++k) m = add(m, part[(long long) k * series + s]);
    last[s] = m;
}

std::string text(double v) {
    char b[40];
    std::snprintf(b, sizeof(b), "%.17g", v);
    return b;
}

template <class T> void put(std::string& out, const T* v, size_t n) { out.append(reinterpret_cast<const char*>(v), n * sizeof(T)); }

template <class T> std::vector<T> host(const molink::DeviceArray<T>& a) {
    std::vector<T> v(a.size());
    if (!v.empty()) molink::cuda(cudaMemcpy(v.data(), a.data(), v.size() * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
    return v;
}

}  // namespace

struct BufferStats : molink::Module {
    static constexpr const char* kFormat = "molink.buffer_stats/1";

    std::string buffer, dtype, count_buffer, edge_set, key;
    int rows = 0, c = 1, series = 1, bins = 0, n3 = 0, chunks = 0;
    bool norm = false;
    double lo = 0.0, width = 1.0;
    molink::DeviceArray<Moments> part, last, total;
    molink::DeviceArray<unsigned long long> last_hist, total_hist;
    molink::DeviceArray<int> before;  // positions of the last sample, as bits
    molink::DeviceArray<long long> counters;
    cudaEvent_t done = nullptr;

    static molink::Capabilities capabilities() {
        molink::Capabilities cap;
        cap.triclinic = true;
        return cap;
    }

    explicit BufferStats(const molink::Create& in) {
        const molink::Json& g = in.config;
        buffer = g["buffer"].str();
        dtype = g["dtype"].str();
        rows = g["rows"].integer();
        if (g.has("components")) c = g["components"].integer();
        if (g.has("norm")) norm = g["norm"].boolean();
        if (g.has("count_buffer")) count_buffer = g["count_buffer"].str();
        if (g.has("edge_set")) edge_set = g["edge_set"].str();
        std::string name = g.has("name") ? g["name"].str() : buffer;
        if (dtype != "float32" && dtype != "float64" && dtype != "int32") throw std::runtime_error("config: dtype must be float32, float64 or int32");
        if (rows < 1 || c < 1) throw std::runtime_error("config: rows and components must be >= 1");
        series = norm ? 1 : c;
        if (series > kBlock) throw std::runtime_error("config: at most 256 components (or use norm)");
        double top = 0.0;
        if (g.has("histogram")) {
            const molink::Json& h = g["histogram"];
            lo = h["min"].number();
            top = h["max"].number();
            bins = h["bins"].integer();
            if (!(top > lo) || bins < 1) throw std::runtime_error("config: histogram needs max > min and bins >= 1");
            width = (top - lo) / bins;
        }
        for (std::string* s : {&name, &buffer})
            if (s->find_first_of("\"\\") != std::string::npos) throw std::runtime_error("config: names must not contain quotes or backslashes");
        // what a saved state must agree on; read by molink/forces/buffer_stats.py
        key = "{\"name\": \"" + name + "\", \"buffer\": \"" + buffer + "\", \"dtype\": \"" + dtype + "\", \"components\": " + std::to_string(c) +
              ", \"norm\": " + (norm ? "true" : "false") + ", \"series\": " + std::to_string(series) + ", \"bins\": " + std::to_string(bins) +
              ", \"min\": " + text(lo) + ", \"max\": " + text(top) + ", \"n_atoms\": " + std::to_string(in.n_atoms) + "}";
        n3 = 3 * in.n_atoms;
        chunks = (rows - 1) / kBlock + 1;
        part.allocate((size_t) chunks * series);
        last.upload(std::vector<Moments>(series, none()));
        total.upload(std::vector<Moments>(series, none()));
        last_hist.upload(std::vector<unsigned long long>(hist_size(), 0));
        total_hist.upload(std::vector<unsigned long long>(hist_size(), 0));
        before.upload(std::vector<int>(n3, 0));
        counters.upload(std::vector<long long>(N_COUNTERS, 0));
        molink::cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "cudaEventCreate");
    }

    ~BufferStats() override {
        if (done) cudaEventDestroy(done);
    }

    size_t hist_size() const { return bins ? (size_t) series * (bins + 2) : 0; }

    template <class T> void chunk(cudaStream_t s, const molink::Buffers& b, const int* used) {
        chunk_kernel<T><<<chunks, kBlock, 0, s>>>(b.shared<T>(buffer, (size_t) rows * c), used, rows, c, norm, series, lo, width, bins, part.data(),
                                                  last_hist.data());
    }

    void enqueue(cudaStream_t s, const molink::Buffers& b) override {
        const int* used = count_buffer.empty() ? nullptr : b.shared<int>(count_buffer, 1);
        const bool has_flag = used != nullptr && b.slots.at(count_buffer).nbytes >= 2 * sizeof(int);
        const int* pos = reinterpret_cast<const int*>(b.positions);
        const int nh = (int) hist_size(), wide = nh > series ? nh : series;
        molink::cuda(cudaMemsetAsync(counters.data() + DIFFERS, 0, sizeof(long long), s), "cudaMemset");
        differ_kernel<<<(n3 + kBlock - 1) / kBlock, kBlock, 0, s>>>(pos, before.data(), n3, counters.data());
        commit_kernel<<<(wide + kBlock - 1) / kBlock, kBlock, 0, s>>>(counters.data(), last.data(), total.data(), series, last_hist.data(),
                                                                       total_hist.data(), nh);
        count_kernel<<<1, 1, 0, s>>>(counters.data(), used, has_flag);
        molink::cuda(cudaMemcpyAsync(before.data(), pos, (size_t) n3 * sizeof(int), cudaMemcpyDeviceToDevice, s), "cudaMemcpy");
        if (nh) molink::cuda(cudaMemsetAsync(last_hist.data(), 0, (size_t) nh * sizeof(unsigned long long), s), "cudaMemset");
        if (dtype == "float32") chunk<float>(s, b, used);
        else if (dtype == "float64") chunk<double>(s, b, used);
        else chunk<int>(s, b, used);
        gather_kernel<<<1, kBlock, 0, s>>>(part.data(), chunks, series, last.data());
        molink::cuda(cudaEventRecord(done, s), "cudaEventRecord");
    }

    std::string check() override {
        molink::cuda(cudaEventSynchronize(done), "cudaEventSynchronize");
        return host(counters)[DROPPED] ? "the producer of \"" + buffer + "\" dropped rows (its capacity is too small); the statistics are incomplete" : "";
    }

    std::string buffer_contract(const std::string& name) override {
        return !edge_set.empty() && (name == buffer || name == count_buffer) ? "{\"edge_set\": \"" + edge_set + "\"}" : "";
    }

    std::string state_format() const override { return kFormat; }

    // int64 key length, key, int64[4] counters, Moments total[series], last[series], uint64 total_hist, last_hist, int32 before[3N]
    std::string save_state() override {
        molink::cuda(cudaEventSynchronize(done), "cudaEventSynchronize");
        std::string out;
        const int64_t n = (int64_t) key.size();
        put(out, &n, 1);
        out += key;
        const auto k = host(counters);
        put(out, k.data(), k.size());
        for (const auto* a : {&total, &last}) {
            const auto v = host(*a);
            put(out, v.data(), v.size());
        }
        for (const auto* a : {&total_hist, &last_hist}) {
            const auto v = host(*a);
            put(out, v.data(), v.size());
        }
        const auto p = host(before);
        put(out, p.data(), p.size());
        return out;
    }

    void load_state(const std::string& format, const std::string& data) override {
        if (format != kFormat) throw std::runtime_error("buffer_stats takes " + std::string(kFormat) + ", got " + format);
        const size_t body = N_COUNTERS * sizeof(long long) + 2 * series * sizeof(Moments) + 2 * hist_size() * sizeof(unsigned long long) +
                            (size_t) n3 * sizeof(int);
        if (data.size() != sizeof(int64_t) + key.size() + body || data.compare(sizeof(int64_t), key.size(), key) != 0)
            throw std::runtime_error("the saved statistics are of another buffer or have other settings; this module has " + key);
        const char* p = data.data() + sizeof(int64_t) + key.size();
        const auto take = [&](auto& a) {
            const size_t bytes = a.size() * sizeof(*a.data());
            if (bytes) molink::cuda(cudaMemcpy(a.data(), p, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
            p += bytes;
        };
        take(counters);
        take(total);
        take(last);
        take(total_hist);
        take(last_hist);
        take(before);
    }
};

MOLINK_MODULE(BufferStats)
