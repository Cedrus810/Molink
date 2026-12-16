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
 *   compact     stable prefix sum over the candidates (one block): edges[k] = (i, j) for the k-th edge, k < E;
 *               slots k >= number of edges are written as (0, 0).
 *   count       ecount = (min(edges, E), overflow); overflow = edges > E while the candidates fitted the bound list
 *               (when they did not, OpenMM re-runs the evaluation with a larger list; that evaluation is not counted).
 * Consumers (jax_mlp form "shared_edges") report overflow through their flag (error at the next evaluation).
 *
 * Create JSON: config {"rcut_nm": rc, "capacity": E, "edges": <buffer>, "count": <buffer>}; exactly one neighbor list
 * with d_max >= rc; "shared_buffers.outputs" = the two buffers (int32, count 2E and 2); "produces_forces": false.
 * Buffers: positions (read), neighbor_pairs / neighbor_counts (read), box (host, periodic), the two outputs (write).
 */

#include "molink/abi.h"

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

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

__global__ void select_kernel(const float* __restrict__ pos, const int* __restrict__ pairs, const int* __restrict__ counts,
                              long long bound_pairs, int n_atoms, double rc2, bool periodic, Box box, int cap,
                              int* __restrict__ edges, int* __restrict__ ecount) {
    typedef cub::BlockScan<int, kBlock> Scan;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int base;
    const long long offset = counts[0], count = counts[1];
    const long long n = count < bound_pairs - offset ? count : bound_pairs - offset;  // candidates in the bound buffer
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    for (long long start = 0; start < n; start += kBlock) {
        const long long p = start + threadIdx.x;
        int i = 0, j = 0, m = 0;
        if (p < n) {
            i = min(max(pairs[2 * (offset + p)], 0), n_atoms - 1);
            j = min(max(pairs[2 * (offset + p) + 1], 0), n_atoms - 1);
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
        int k, total;
        Scan(tmp).ExclusiveSum(m, k, total);
        if (m && base + k < cap) {
            edges[2 * (base + k)] = i;
            edges[2 * (base + k) + 1] = j;
        }
        __syncthreads();
        if (threadIdx.x == 0) base += total;
        __syncthreads();
    }
    const int ne = base < cap ? base : cap;
    for (int s = ne + threadIdx.x; s < cap; s += kBlock) edges[2 * s] = edges[2 * s + 1] = 0;
    if (threadIdx.x == 0) {
        ecount[0] = ne;
        ecount[1] = (base > cap && count <= bound_pairs - offset) ? 1 : 0;
    }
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
    const float* pos = nullptr;
    const int* pairs = nullptr;
    const int* counts = nullptr;
    long long bound_pairs = 0;
    const double* box = nullptr;
    int* edges = nullptr;
    int* ecount = nullptr;
    std::string last_error;
};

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

std::string quoted(const std::string& s, size_t p) {
    if (p == std::string::npos || p >= s.size() || s[p] != '"') return "";
    const size_t e = s.find('"', p + 1);
    return e == std::string::npos ? "" : s.substr(p + 1, e - p - 1);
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
        if (quoted(e, find_key(e, "dtype")) != "int32") return false;
        if (name == b.edges_name && cnt == 2LL * b.cap) seen |= 1;
        else if (name == b.count_name && cnt == 2) seen |= 2;
        else return false;
    }
    return seen == 3;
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
                                                   std::to_string(2LL * b.cap) + ") and " + b.count_name + " (int32, count 2)");
    *out = reinterpret_cast<molink_module*>(new Builder(b));
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    delete as_state(m);
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
    return "{\"name\": \"edge_builder\"}";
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
    }
    if (!s->pos || !s->pairs || !s->counts || (s->periodic && !s->box) || !s->edges || !s->ecount) {
        s->last_error = "need positions, neighbor_pairs / neighbor_counts, box (periodic) and the outputs " + s->edges_name +
                        " / " + s->count_name + " (write)";
        return MOLINK_ERR_INVALID_ARG;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t, molink_event*) {
    Builder* s = as_state(m);
    if (!s || !s->pos) return MOLINK_ERR_INVALID_ARG;
    const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const Box box = make_box(s->periodic ? s->box : eye);
    select_kernel<<<1, kBlock, 0, (cudaStream_t) stream>>>(s->pos, s->pairs, s->counts, s->bound_pairs, s->n_atoms,
                                                           s->rcut * s->rcut, s->periodic, box, s->cap, s->edges, s->ecount);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        s->last_error = std::string("select kernel: ") + cudaGetErrorString(e);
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
