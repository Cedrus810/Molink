/*
 * edge_builder.cu — producer module: the edge list within a cutoff, shared by several ML modules of one
 * MOLINKForce("abi.module") (docs/MODULE_DATAFLOW_DESIGN.md §8, P4 "多个 ML 模型共享邻居表与几何特征"; 2026-12-16).
 *
 * Each force evaluation (on the runtime's stream, no host sync):
 *   candidates  the runtime's neighbor list (neighbor_pairs / neighbor_counts of the module's single list, docs/NEIGHBOR_LIST_DESIGN.md)
 *   select      pair p (in the candidate order) is an edge if r_ij < rcut, r_ij > 0 and i != j, with
 *               d = (float) x_j - (float) x_i  -> double, minimum image d -= round(d · inv(box)) · box (periodic)
 *               — the same test as molink.jaxmlp.export make_fn select(), so a shared_edges model sees the edges the
 *               compact edges form would have selected, in the same order.
 *   compact     stable stream compaction (cub::DeviceSelect::Flagged over the candidate indices, all blocks):
 *               edges[k] = (i, j) for the k-th edge, k < E; slots k >= number of edges are written as (0, 0).
 *               (The first version scanned the candidates in one block: 0.40 ms per evaluation for 46,665 candidates on a
 *               2080 Ti, slower than letting each model select; experiments/2026-12-16_shared_edges/RESULTS.md.)
 *   count       ecount = (min(edges, E), overflow); overflow = edges > E while the candidates fitted the bound list
 *               (when they did not, OpenMM re-runs the evaluation with a larger list; that evaluation is not counted).
 * Consumers (jax_mlp form "shared_edges") report overflow through their flag (error at the next evaluation).
 *
 * Create JSON: config {"rcut_nm": rc, "capacity": E, "edges": <buffer>, "count": <buffer>}; exactly one neighbor list
 * with d_max >= rc; "shared_buffers.outputs" = the two buffers (int32, count 2E and 2); "produces_forces": false.
 * Buffers: positions (read), neighbor_pairs / neighbor_counts (read), box (host, periodic), the two outputs (write).
 * Optional output "vectors" (config "vectors": <buffer>, float64[3E]; docs/MODULE_DATAFLOW_DESIGN.md §10): vec_k = x_j - x_i of
 * the k-th edge (same arithmetic as the selection: float32 difference -> double -> minimum image), 0 in empty slots.
 * Role "backward" (config {"role": "backward", "capacity": E, "edges", "count", "grads": [<buffer>, ...]}, gives forces):
 *   reads the edge list and the gradients dE/dvec (float64[3E] each, from the models); F_i += sum g, F_j -= sum g, summed
 *   in 2^32 fixed point (independent of the edge order); energy 0. No neighbor list.
 * Contract (molink_module_buffer_contract, docs/MODULE_DATAFLOW_DESIGN.md §9): what the outputs mean —
 *   edges: {"kind": "molink.edges/1", "rcut_nm", "periodic", "n_atoms", "atoms": "all" | "group", "direction": "unordered_ij",
 *           "order": "candidate", "capacity": E};   count: {"kind": "molink.edges.count/1", "capacity": E}.
 *   "superset_allowed": consumers that select their own edges (accepts_superset_rcut) may have a smaller cutoff (§12).
 *   "atoms" is "all" when the neighbor list is every atom with itself (group B empty); for a smaller group A with itself the atoms
 *   as ascending ranges, "0-21,50" (create JSON "a_atoms", §13; "group" when the plugin does not give it); else "group".
 *   Every contract also has "edge_set" = the name of the edge-list buffer whose rows the data is aligned with (§11, 2026-12-22):
 *   edges, count and vectors of one instance share it, so a consumer cannot mix the outputs of two edge builders. The backward
 *   role requires it of the edges, the count and every gradient; the gradient contract also has units, definition and
 *   "reduce": "once" (exactly one module may sum it into forces, checked by the MOLINKForce plugin).
 */

#include "molink/abi.h"

#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cuda_runtime.h>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kBlock = 1024;

struct Box {
    double b[9];    // rows a, b, c
    double inv[9];  // inv[k][l] = r_l[k] / det, r0 = b x c, r1 = c x a, r2 = a x b (as molink.jaxmlp.export inv3)
};

Box make_box(const double* v) {
    Box x;
    std::memcpy(x.b, v, sizeof(x.b));
    const double* a = v;
    const double* b = v + 3;
    const double* c = v + 6;
    const double r[3][3] = {{b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]},
                            {c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2], c[0] * a[1] - c[1] * a[0]},
                            {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
    const double det = a[0] * r[0][0] + a[1] * r[0][1] + a[2] * r[0][2];
    for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) x.inv[3 * k + l] = r[l][k] / det;
    return x;
}

// flags[q] = 1 if candidate q (< the candidates in the bound buffer) is an edge
__global__ void flag_kernel(const float* __restrict__ pos, const int* __restrict__ pairs, const int* __restrict__ counts,
                            long long bound_pairs, int n_atoms, double rc2, bool periodic, Box box,
                            unsigned char* __restrict__ flags) {
    const long long offset = counts[0], count = counts[1];
    const long long n = count < bound_pairs - offset ? count : bound_pairs - offset;
    for (long long q = blockIdx.x * (long long) blockDim.x + threadIdx.x; q < bound_pairs;
         q += (long long) blockDim.x * gridDim.x) {
        unsigned char m = 0;
        if (q < n) {
            const int i = min(max(pairs[2 * (offset + q)], 0), n_atoms - 1);
            const int j = min(max(pairs[2 * (offset + q) + 1], 0), n_atoms - 1);
            double d[3];
            for (int k = 0; k < 3; ++k) d[k] = (double) (pos[3 * j + k] - pos[3 * i + k]);
            if (periodic) {
                double f[3];
                for (int l = 0; l < 3; ++l) f[l] = d[0] * box.inv[l] + d[1] * box.inv[3 + l] + d[2] * box.inv[6 + l];
                for (int l = 0; l < 3; ++l) f[l] -= rint(f[l]);  // round half to even, as jnp.round
                for (int k = 0; k < 3; ++k) d[k] = f[0] * box.b[k] + f[1] * box.b[3 + k] + f[2] * box.b[6 + k];
            }
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            m = (r2 < rc2 && r2 > 0.0 && i != j) ? 1 : 0;
        }
        flags[q] = m;
    }
}

// edges from the selected candidate indices; zero tail; ecount = (edges kept, overflow)
__global__ void write_kernel(const int* __restrict__ pairs, const int* __restrict__ counts, long long bound_pairs,
                             int n_atoms, const int* __restrict__ sel, const int* __restrict__ nsel, int cap,
                             int* __restrict__ edges, int* __restrict__ ecount, const float* __restrict__ pos, bool periodic,
                             Box box, double* __restrict__ vec) {
    const long long offset = counts[0];
    const int total = *nsel, ne = total < cap ? total : cap;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < cap; s += blockDim.x * gridDim.x) {
        int i = 0, j = 0;
        if (s < ne) {
            const long long q = sel[s];
            i = min(max(pairs[2 * (offset + q)], 0), n_atoms - 1);
            j = min(max(pairs[2 * (offset + q) + 1], 0), n_atoms - 1);
        }
        edges[2 * s] = i;
        edges[2 * s + 1] = j;
        if (vec != nullptr) {  // x_j - x_i, same arithmetic as flag_kernel; 0 in empty slots
            double d[3] = {0.0, 0.0, 0.0};
            if (s < ne) {
                for (int k = 0; k < 3; ++k) d[k] = (double) (pos[3 * j + k] - pos[3 * i + k]);
                if (periodic) {
                    double f[3];
                    for (int l = 0; l < 3; ++l) f[l] = d[0] * box.inv[l] + d[1] * box.inv[3 + l] + d[2] * box.inv[6 + l];
                    for (int l = 0; l < 3; ++l) f[l] -= rint(f[l]);
                    for (int k = 0; k < 3; ++k) d[k] = f[0] * box.b[k] + f[1] * box.b[3 + k] + f[2] * box.b[6 + k];
                }
            }
            for (int k = 0; k < 3; ++k) vec[3 * s + k] = d[k];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ecount[0] = ne;
        ecount[1] = (total > cap && counts[1] <= bound_pairs - offset) ? 1 : 0;
    }
}

constexpr int kMaxGrads = 8;
struct Grads {
    const double* g[kMaxGrads];
    double w[kMaxGrads];  // module weights of the models (docs/DESIGN_2026-12-22_HAMILTONIAN_REDUCTION.md §4); 1 without them
    int n;
};

// backward: per edge, g = weighted sum of the models' dE/dvec (fixed order; a model of weight 0 is not read); F_i += g, F_j -= g in 2^32 fixed point
__global__ void backward_kernel(const int* __restrict__ edges, const int* __restrict__ ecount, int cap, Grads grads,
                                unsigned long long* __restrict__ acc) {
    const int ne = min(ecount[0], cap);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < ne; e += blockDim.x * gridDim.x) {
        const int i = edges[2 * e], j = edges[2 * e + 1];
        for (int k = 0; k < 3; ++k) {
            double g = 0.0;
            for (int q = 0; q < grads.n; ++q)
                if (grads.w[q] != 0.0) g += grads.w[q] * grads.g[q][3 * e + k];
            const unsigned long long v = (unsigned long long) (long long) (g * 4294967296.0);
            atomicAdd(&acc[3 * i + k], v);
            atomicAdd(&acc[3 * j + k], (unsigned long long) (-(long long) v));
        }
    }
}

__global__ void backward_finish(const unsigned long long* __restrict__ acc, float* __restrict__ forces,
                                double* __restrict__ energy, int n3) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n3) forces[t] = (float) ((double) (long long) acc[t] / 4294967296.0);
    if (t == 0) *energy = 0.0;
}

thread_local std::string create_error;

molink_status create_fail(molink_status status, const std::string& reason) {
    create_error = reason;
    return status;
}

struct Builder {
    int n_atoms = 0, cap = 0;
    bool periodic = false;
    double rcut = 0.0;
    std::string edges_name, count_name;
    std::string edges_contract, count_contract;  // molink_module_buffer_contract
    bool backward = false;                        // role "backward"
    std::string vec_name, vec_contract;           // forward: optional "vectors" output
    std::vector<std::string> grad_names;          // backward: the models' gradient buffers, in summation order
    std::vector<std::string> grad_contracts;
    std::vector<double> grad_weights;             // backward: constant factor of each gradient
    std::vector<int> grad_weight_globals;         // and the "globals" entry multiplied onto it (-1: none)
    int n_globals = 0;
    const double* globals = nullptr;              // host, valid during enqueue
    std::vector<const double*> grads;
    double* vec = nullptr;
    float* forces = nullptr;
    double* energy = nullptr;
    double* virial = nullptr;          // backward, when the Force asks for them: zeros (each model writes its own share)
    double* atom_energies = nullptr;
    unsigned long long* acc = nullptr;            // backward: 3N fixed-point accumulators
    const float* pos = nullptr;
    const int* pairs = nullptr;
    const int* counts = nullptr;
    long long bound_pairs = 0;
    const double* box = nullptr;
    int* edges = nullptr;
    int* ecount = nullptr;
    // module-owned scratch, (re)allocated when the bound candidate buffer grows; freed in destroy
    long long scratch_for = 0;
    unsigned char* flags = nullptr;
    int* sel = nullptr;
    int* nsel = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
    std::string last_error;
};

void free_scratch(Builder* s) {
    cudaFree(s->acc);
    s->acc = nullptr;
    cudaFree(s->flags);
    cudaFree(s->sel);
    cudaFree(s->nsel);
    cudaFree(s->temp);
    s->flags = nullptr;
    s->sel = s->nsel = nullptr;
    s->temp = nullptr;
    s->scratch_for = 0;
}

Builder* as_state(const molink_module* m) {
    return reinterpret_cast<Builder*>(const_cast<molink_module*>(m));
}

size_t find_key(const std::string& s, const char* key, size_t from = 0) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k, from);
    if (p == std::string::npos) return p;
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return p;
    ++p;
    while (p < s.size() && std::isspace((unsigned char) s[p])) ++p;
    return p;
}

std::string enclosed(const std::string& s, size_t p, char open, char close) {
    if (p == std::string::npos || p >= s.size() || s[p] != open) return "";
    int depth = 0;
    for (size_t q = p; q < s.size(); ++q) {
        if (s[q] == open) ++depth;
        if (s[q] == close && --depth == 0) return s.substr(p, q - p + 1);
    }
    return "";
}

// the numbers of a flat JSON array "[1, -2.5e3]"; empty for anything else
std::vector<double> numbers(const std::string& a) {
    std::vector<double> out;
    for (size_t p = 1; p + 1 < a.size();) {
        char* end = nullptr;
        const double v = std::strtod(a.c_str() + p, &end);
        if (end == a.c_str() + p) break;
        out.push_back(v);
        p = a.find(',', end - a.c_str());
        if (p == std::string::npos) break;
        ++p;
    }
    return out;
}

std::string quoted(const std::string& s, size_t p) {
    if (p == std::string::npos || p >= s.size() || s[p] != '"') return "";
    const size_t e = s.find('"', p + 1);
    return e == std::string::npos ? "" : s.substr(p + 1, e - p - 1);
}

// contract key: the edge-list buffer this data is aligned with, row by row (docs/MODULE_DATAFLOW_DESIGN.md §11)
std::string edge_set(const Builder& b) {
    return ", \"edge_set\": \"" + b.edges_name + "\"";
}

// "outputs" of shared_buffers is exactly {edges: int32 2E, count: int32 2}.
bool outputs_ok(const std::string& json, const Builder& b) {
    const std::string list = enclosed(enclosed(json, find_key(json, "shared_buffers"), '{', '}'),
                                      find_key(enclosed(json, find_key(json, "shared_buffers"), '{', '}'), "outputs"), '[', ']');
    int seen = 0;
    for (size_t q = list.find('{'); q != std::string::npos; q = list.find('{', q + 1)) {
        const std::string e = enclosed(list, q, '{', '}');
        const std::string name = quoted(e, find_key(e, "name"));
        const long long cnt = std::strtoll(e.c_str() + find_key(e, "count"), nullptr, 10);
        const std::string want = (!b.vec_name.empty() && name == b.vec_name) ? "float64" : "int32";
        if (quoted(e, find_key(e, "dtype")) != want) return false;
        if (name == b.edges_name && cnt == 2LL * b.cap) seen |= 1;
        else if (name == b.count_name && cnt == 2) seen |= 2;
        else if (!b.vec_name.empty() && name == b.vec_name && cnt == 3LL * b.cap) seen |= 4;
        else return false;
    }
    return seen == (b.vec_name.empty() ? 3 : 7);
}

} // namespace

extern "C" {

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    create_error.clear();
    if (!desc || !out) return create_fail(MOLINK_ERR_INVALID_ARG, "null descriptor or output pointer");
    if (desc->abi_version != MOLINK_ABI_VERSION) return create_fail(MOLINK_ERR_INVALID_ARG, "abi_version mismatch");
    *out = nullptr;
    const std::string json = desc->manifest_json ? std::string(desc->manifest_json, desc->manifest_len) : std::string();
    const std::string config = enclosed(json, find_key(json, "config"), '{', '}');
    const size_t pn = find_key(json, "n_atoms"), pp = find_key(json, "periodic");
    if (quoted(config, find_key(config, "role")) == "backward") {  // docs/MODULE_DATAFLOW_DESIGN.md §10
        Builder b;
        b.backward = true;
        b.n_atoms = pn == std::string::npos ? 0 : (int) std::strtol(json.c_str() + pn, nullptr, 10);
        const size_t pc = find_key(config, "capacity");
        b.cap = pc == std::string::npos ? 0 : (int) std::strtol(config.c_str() + pc, nullptr, 10);
        b.edges_name = quoted(config, find_key(config, "edges"));
        b.count_name = quoted(config, find_key(config, "count"));
        const std::string gl = enclosed(config, find_key(config, "grads"), '[', ']');
        for (size_t q = gl.find('"'); q != std::string::npos; q = gl.find('"', gl.find('"', q + 1) + 1))
            b.grad_names.push_back(quoted(gl, q));
        if (b.n_atoms <= 0 || b.cap < 1 || b.edges_name.empty() || b.count_name.empty() || b.grad_names.empty() ||
            (int) b.grad_names.size() > kMaxGrads)
            return create_fail(MOLINK_ERR_INVALID_ARG, "backward role needs capacity >= 1, edges, count and 1-" +
                                                       std::to_string(kMaxGrads) + " grads");
        std::vector<std::string> globals;
        const std::string gn = enclosed(json, find_key(json, "globals"), '[', ']');
        for (size_t q = gn.find('"'); q != std::string::npos; q = gn.find('"', gn.find('"', q + 1) + 1))
            globals.push_back(quoted(gn, q));
        b.n_globals = (int) globals.size();
        b.grad_weights = numbers(enclosed(config, find_key(config, "grad_weights"), '[', ']'));
        for (double v : numbers(enclosed(config, find_key(config, "grad_weight_globals"), '[', ']')))
            b.grad_weight_globals.push_back((int) v);
        if (b.grad_weights.empty()) b.grad_weights.assign(b.grad_names.size(), 1.0);
        if (b.grad_weight_globals.empty()) b.grad_weight_globals.assign(b.grad_names.size(), -1);
        bool weights_ok = b.grad_weights.size() == b.grad_names.size() && b.grad_weight_globals.size() == b.grad_names.size();
        for (int g : b.grad_weight_globals) weights_ok = weights_ok && g >= -1 && g < b.n_globals;
        if (!weights_ok)
            return create_fail(MOLINK_ERR_INVALID_ARG, "backward role: grad_weights / grad_weight_globals need one entry per grad "
                                                       "(grad_weight_globals: an index into the module's globals, or -1)");
        const size_t ppf = find_key(json, "produces_forces");
        if (ppf != std::string::npos && json.compare(ppf, 5, "false") == 0)
            return create_fail(MOLINK_ERR_INVALID_ARG, "the backward role gives the forces (produces_forces must be true)");
        const std::string ins = enclosed(enclosed(json, find_key(json, "shared_buffers"), '{', '}'),
                                         find_key(enclosed(json, find_key(json, "shared_buffers"), '{', '}'), "inputs"), '[', ']');
        int found = 0;
        for (size_t q = ins.find('{'); q != std::string::npos; q = ins.find('{', q + 1)) {
            const std::string e = enclosed(ins, q, '{', '}');
            const std::string name = quoted(e, find_key(e, "name")), dt = quoted(e, find_key(e, "dtype"));
            const long long cnt = std::strtoll(e.c_str() + find_key(e, "count"), nullptr, 10);
            bool ok = (name == b.edges_name && dt == "int32" && cnt == 2LL * b.cap) ||
                      (name == b.count_name && dt == "int32" && cnt == 2);
            for (const std::string& g : b.grad_names) ok = ok || (name == g && dt == "float64" && cnt == 3LL * b.cap);
            if (!ok) return create_fail(MOLINK_ERR_INVALID_ARG, "backward role: unexpected input " + name);
            ++found;
        }
        if (found != 2 + (int) b.grad_names.size())
            return create_fail(MOLINK_ERR_INVALID_ARG, "backward role: inputs must be exactly edges, count and the grads");
        if (cudaMalloc(&b.acc, 3 * (size_t) b.n_atoms * sizeof(unsigned long long)) != cudaSuccess)
            return create_fail(MOLINK_ERR_OOM, "cudaMalloc of the force accumulators failed");
        b.edges_contract = "{\"kind\": \"molink.edges/1\", \"n_atoms\": " + std::to_string(b.n_atoms) + ", \"capacity\": " +
                           std::to_string(b.cap) + edge_set(b) + "}";
        b.count_contract = "{\"kind\": \"molink.edges.count/1\", \"capacity\": " + std::to_string(b.cap) + edge_set(b) + "}";
        const std::string grad_contract = "{\"kind\": \"molink.edge_vectors.grad/1\", \"units\": \"kJ/mol/nm\", \"definition\": \"dE/d(x_j-x_i)\", "
                          "\"reduce\": \"once\", \"capacity\": " + std::to_string(b.cap) + edge_set(b);
        for (size_t q = 0; q < b.grad_names.size(); ++q) {  // the runtime compares these with the weight of the producing module
            char w[40];
            std::snprintf(w, sizeof(w), "%.17g", b.grad_weights[q]);
            const int g = b.grad_weight_globals[q];
            b.grad_contracts.push_back(grad_contract + (b.grad_weights[q] == 1.0 ? "" : std::string(", \"reduce_weight\": ") + w) +
                                       (g < 0 ? "" : ", \"reduce_weight_parameter\": \"" + globals[g] + "\"") + "}");
        }
        *out = reinterpret_cast<molink_module*>(new Builder(b));
        return MOLINK_OK;
    }
    const size_t prc = find_key(config, "rcut_nm"), pcap = find_key(config, "capacity");
    if (pn == std::string::npos || pp == std::string::npos || config.empty() || prc == std::string::npos ||
        pcap == std::string::npos)
        return create_fail(MOLINK_ERR_INVALID_ARG, "config needs rcut_nm, capacity, edges, count");
    Builder b;
    b.n_atoms = (int) std::strtol(json.c_str() + pn, nullptr, 10);
    b.periodic = json.compare(pp, 4, "true") == 0;
    b.rcut = std::strtod(config.c_str() + prc, nullptr);
    b.cap = (int) std::strtol(config.c_str() + pcap, nullptr, 10);
    b.edges_name = quoted(config, find_key(config, "edges"));
    b.count_name = quoted(config, find_key(config, "count"));
    b.vec_name = quoted(config, find_key(config, "vectors"));
    if (b.n_atoms <= 0 || !(b.rcut > 0.0) || b.cap < 1 || b.edges_name.empty() || b.count_name.empty())
        return create_fail(MOLINK_ERR_INVALID_ARG, "config needs rcut_nm > 0, capacity >= 1 and the buffer names edges, count");
    const std::string lists = enclosed(json, find_key(json, "neighbor_lists"), '[', ']');
    const size_t l0 = lists.find('{');
    if (l0 == std::string::npos || lists.find('{', l0 + 1) != std::string::npos)
        return create_fail(MOLINK_ERR_INVALID_ARG, "exactly one neighbor list is needed (addNeighborList, d_max >= rcut_nm)");
    const double dmax = std::strtod(lists.c_str() + find_key(lists, "d_max"), nullptr);
    if (dmax + 1e-12 < b.rcut)
        return create_fail(MOLINK_ERR_INVALID_ARG, "neighbor list d_max " + std::to_string(dmax) + " < rcut_nm " +
                                                   std::to_string(b.rcut));
    const size_t ppf = find_key(json, "produces_forces");
    if (ppf == std::string::npos || json.compare(ppf, 5, "false") != 0)
        return create_fail(MOLINK_ERR_INVALID_ARG, "edge_builder gives no forces: setModuleProducesForces(m, false)");
    if (!outputs_ok(json, b))
        return create_fail(MOLINK_ERR_INVALID_ARG, "shared_buffers.outputs must be exactly " + b.edges_name + " (int32, count " +
                                                   std::to_string(2LL * b.cap) + ") and " + b.count_name + " (int32, count 2)" +
                                                   (b.vec_name.empty() ? "" : " and " + b.vec_name + " (float64, count " +
                                                                                  std::to_string(3LL * b.cap) + ")"));
    const std::string list0 = enclosed(lists, l0, '{', '}');
    const long long na = std::strtoll(list0.c_str() + find_key(list0, "n_a"), nullptr, 10);
    const long long nb = std::strtoll(list0.c_str() + find_key(list0, "n_b"), nullptr, 10);
    const std::string listed = quoted(list0, find_key(list0, "a_atoms"));
    const std::string atoms = nb != 0 ? "group" : na == b.n_atoms ? "all" : listed.empty() ? "group" : listed;
    char rc[40];
    std::snprintf(rc, sizeof(rc), "%.17g", b.rcut);
    b.edges_contract = std::string("{\"kind\": \"molink.edges/1\", \"rcut_nm\": ") + rc + ", \"periodic\": " +
                       (b.periodic ? "true" : "false") + ", \"n_atoms\": " + std::to_string(b.n_atoms) + ", \"atoms\": \"" +
                       atoms + "\", \"direction\": \"unordered_ij\", " +
                       "\"order\": \"candidate\", \"superset_allowed\": true, \"capacity\": " + std::to_string(b.cap) + edge_set(b) + "}";
    b.count_contract = "{\"kind\": \"molink.edges.count/1\", \"capacity\": " + std::to_string(b.cap) + edge_set(b) + "}";
    b.vec_contract = std::string("{\"kind\": \"molink.edge_vectors/1\", \"units\": \"nm\", \"definition\": \"x_j-x_i\", ") +
                     "\"pbc\": \"minimum_image\", \"n_atoms\": " + std::to_string(b.n_atoms) + ", \"capacity\": " +
                     std::to_string(b.cap) + edge_set(b) + "}";
    *out = reinterpret_cast<molink_module*>(new Builder(b));
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    if (as_state(m)) free_scratch(as_state(m));
    delete as_state(m);
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
    return "{\"name\": \"edge_builder\"}";
}

const char* molink_module_buffer_contract(const molink_module* m, const char* buffer) {
    const Builder* s = as_state(m);
    if (!s || !buffer) return nullptr;
    if (s->edges_name == buffer) return s->edges_contract.c_str();
    if (s->count_name == buffer) return s->count_contract.c_str();
    if (!s->vec_name.empty() && s->vec_name == buffer) return s->vec_contract.c_str();
    for (size_t q = 0; q < s->grad_names.size(); ++q)
        if (s->grad_names[q] == buffer) return s->grad_contracts[q].c_str();
    return nullptr;
}

// ABI minor 1 (abi.h). The overflow of the edge list is reported by the consumers (their own check_status).
const char* molink_module_capabilities(const molink_module*) {
    return "{\"abi_minor\": 1, \"force_formats\": [\"float32\"], \"outputs\": [\"energy\", \"virial\", \"atom_energies\"], \"triclinic\": true, "
           "\"cuda_graph_safe\": false, \"multi_context_safe\": true}";
}

const char* molink_module_create_error(void) {
    return create_error.empty() ? nullptr : create_error.c_str();
}

molink_status molink_module_select_variant(molink_module* m, const char* v) {
    return (m && v && !std::strcmp(v, "native_cuda")) ? MOLINK_OK : MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    Builder* s = as_state(m);
    if (!s || !map) return MOLINK_ERR_INVALID_ARG;
    s->pos = nullptr;
    s->pairs = s->counts = nullptr;
    s->box = nullptr;
    s->edges = s->ecount = nullptr;
    s->vec = nullptr;
    s->forces = nullptr;
    s->energy = nullptr;
    s->virial = s->atom_energies = nullptr;
    if (s->backward) {  // edges / count / grads read, forces / energy written
        const int* ed = nullptr;
        const int* ec = nullptr;
        s->grads.assign(s->grad_names.size(), nullptr);
        s->globals = nullptr;
        for (size_t k = 0; k < map->n_slots; ++k) {
            const molink_buffer_slot& b = map->slots[k];
            if (!b.name || !b.ptr) continue;
            if (b.location != MOLINK_LOC_DEVICE) {
                if (!std::strcmp(b.name, "globals") && b.nbytes == (size_t) s->n_globals * 8) s->globals = (const double*) b.ptr;
                continue;
            }
            if (s->edges_name == b.name && b.nbytes == (size_t) s->cap * 8) ed = (const int*) b.ptr;
            else if (s->count_name == b.name && b.nbytes == 8) ec = (const int*) b.ptr;
            else if (!std::strcmp(b.name, "forces") && b.nbytes == 3 * (size_t) s->n_atoms * sizeof(float)) s->forces = (float*) b.ptr;
            else if (!std::strcmp(b.name, "energy") && b.nbytes == sizeof(double)) s->energy = (double*) b.ptr;
            else if (!std::strcmp(b.name, "virial") && b.nbytes == 72) s->virial = (double*) b.ptr;
            else if (!std::strcmp(b.name, "atom_energies") && b.nbytes == (size_t) s->n_atoms * 8) s->atom_energies = (double*) b.ptr;
            else
                for (size_t q = 0; q < s->grad_names.size(); ++q)
                    if (s->grad_names[q] == b.name && b.nbytes == (size_t) s->cap * 24) s->grads[q] = (const double*) b.ptr;
        }
        bool ok = ed && ec && s->forces && s->energy && (s->n_globals == 0 || s->globals);
        for (const double* g : s->grads) ok = ok && g;
        if (!ok) {
            s->last_error = "backward role needs " + s->edges_name + ", " + s->count_name + ", the grads, forces and energy";
            return MOLINK_ERR_INVALID_ARG;
        }
        s->pairs = ed;      // reused fields: the edge list and its count
        s->counts = ec;
        s->pos = (const float*) ed;  // non-null marks the binding as complete
        return MOLINK_OK;
    }
    for (size_t k = 0; k < map->n_slots; ++k) {
        const molink_buffer_slot& b = map->slots[k];
        if (!b.name || !b.ptr) continue;
        const bool dev = b.location == MOLINK_LOC_DEVICE;
        const bool w = b.access == MOLINK_ACCESS_WRITE || b.access == MOLINK_ACCESS_READWRITE;
        if (dev && !std::strcmp(b.name, "positions") && b.nbytes >= 3 * (size_t) s->n_atoms * sizeof(float))
            s->pos = (const float*) b.ptr;
        else if (dev && !std::strcmp(b.name, "neighbor_pairs")) {
            s->pairs = (const int*) b.ptr;
            s->bound_pairs = (long long) (b.nbytes / 8);
        } else if (dev && !std::strcmp(b.name, "neighbor_counts") && b.nbytes >= 8) s->counts = (const int*) b.ptr;
        else if (!dev && !std::strcmp(b.name, "box") && b.nbytes == 72) s->box = (const double*) b.ptr;
        else if (dev && w && s->edges_name == b.name && b.nbytes == (size_t) s->cap * 8) s->edges = (int*) b.ptr;
        else if (dev && w && s->count_name == b.name && b.nbytes == 8) s->ecount = (int*) b.ptr;
        else if (dev && w && !s->vec_name.empty() && s->vec_name == b.name && b.nbytes == (size_t) s->cap * 24)
            s->vec = (double*) b.ptr;
    }
    if (!s->pos || !s->pairs || !s->counts || (s->periodic && !s->box) || !s->edges || !s->ecount ||
        (!s->vec_name.empty() && !s->vec)) {
        s->last_error = "need positions, neighbor_pairs / neighbor_counts, box (periodic) and the outputs " + s->edges_name +
                        " / " + s->count_name + " (write)";
        return MOLINK_ERR_INVALID_ARG;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t, molink_event*) {
    Builder* s = as_state(m);
    if (!s || !s->pos) return MOLINK_ERR_INVALID_ARG;
    cudaStream_t st = (cudaStream_t) stream;
    if (s->backward) {
        Grads g{};
        g.n = (int) s->grads.size();
        for (int q = 0; q < g.n; ++q) {
            g.g[q] = s->grads[q];
            g.w[q] = s->grad_weights[q] * (s->grad_weight_globals[q] < 0 ? 1.0 : s->globals[s->grad_weight_globals[q]]);
        }
        cudaMemsetAsync(s->acc, 0, 3 * (size_t) s->n_atoms * sizeof(unsigned long long), st);
        if (s->virial) cudaMemsetAsync(s->virial, 0, 72, st);
        if (s->atom_energies) cudaMemsetAsync(s->atom_energies, 0, (size_t) s->n_atoms * 8, st);
        backward_kernel<<<(s->cap + kBlock - 1) / kBlock, kBlock, 0, st>>>(s->pairs, s->counts, s->cap, g, s->acc);
        backward_finish<<<(3 * s->n_atoms + kBlock - 1) / kBlock, kBlock, 0, st>>>(s->acc, s->forces, s->energy, 3 * s->n_atoms);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            s->last_error = std::string("backward: ") + cudaGetErrorString(e);
            return MOLINK_ERR_DEVICE;
        }
        return MOLINK_OK;
    }
    const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const Box box = make_box(s->periodic ? s->box : eye);
    const int num = (int) s->bound_pairs;
    if (s->scratch_for < s->bound_pairs) {  // first call, or the runtime grew the candidate buffer
        cudaStreamSynchronize(st);         // the old scratch may still be in use by the previous evaluation
        free_scratch(s);
        cub::CountingInputIterator<int> idx(0);
        cub::DeviceSelect::Flagged(nullptr, s->temp_bytes, idx, (const unsigned char*) nullptr, (int*) nullptr,
                                   (int*) nullptr, num, st);
        if (cudaMalloc(&s->flags, (size_t) num) != cudaSuccess || cudaMalloc(&s->sel, (size_t) num * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&s->nsel, sizeof(int)) != cudaSuccess || cudaMalloc(&s->temp, s->temp_bytes) != cudaSuccess) {
            free_scratch(s);
            s->last_error = "cudaMalloc of the selection scratch failed";
            return MOLINK_ERR_OOM;
        }
        s->scratch_for = s->bound_pairs;
    }
    const int blocks = (int) std::min<long long>((s->bound_pairs + kBlock - 1) / kBlock, 65535);
    flag_kernel<<<blocks, kBlock, 0, st>>>(s->pos, s->pairs, s->counts, s->bound_pairs, s->n_atoms, s->rcut * s->rcut,
                                           s->periodic, box, s->flags);
    cub::CountingInputIterator<int> idx(0);
    size_t tb = s->temp_bytes;
    cub::DeviceSelect::Flagged(s->temp, tb, idx, s->flags, s->sel, s->nsel, num, st);
    write_kernel<<<(s->cap + kBlock - 1) / kBlock, kBlock, 0, st>>>(s->pairs, s->counts, s->bound_pairs, s->n_atoms, s->sel,
                                                                    s->nsel, s->cap, s->edges, s->ecount, s->pos,
                                                                    s->periodic, box, s->vec);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        s->last_error = std::string("edge selection: ") + cudaGetErrorString(e);
        return MOLINK_ERR_DEVICE;
    }
    return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) {
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report*) {
    return MOLINK_OK;
}

const char* molink_module_last_error(const molink_module* m) {
    const Builder* s = as_state(m);
    return s ? s->last_error.c_str() : "null module";
}

} // extern "C"
