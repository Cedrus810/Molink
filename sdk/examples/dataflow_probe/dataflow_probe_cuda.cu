/*
 * dataflow_probe_cuda.cu — acceptance module for shared buffers between the modules of one MOLINKForce("abi.module")
 * (docs/MODULE_DATAFLOW_DESIGN.md, P3.1 / P3.2; 2026-12-16).
 *
 * One library, three roles, chosen by "config": {"role": ..., "buffer": <shared buffer name>, "k": <kJ/mol/nm^2>}
 *   geom         producer, no forces (setModuleProducesForces(m, false)): writes the shared buffer float32[4N] with
 *                g_i = (r_i, ux_i, uy_i, uz_i), r_i = |x_i| (distance of atom i from the origin), u_i = x_i / r_i.
 *   harm         consumer: reads g from the shared buffer;  U = sum_i 0.5 k r_i^2,  F_i = -k r_i u_i.
 *   harm_direct  the same U without a shared buffer: g_i is computed inside the module by the same device function as
 *                geom (rounded to float32 the same way), so harm and harm_direct give bitwise identical forces and energy;
 *                that isolates the data path (allocation, binding, order, same-step visibility).
 * The reference is a CustomExternalForce "0.5*k*(x^2+y^2+z^2)" (same potential).
 *
 * Create JSON checked here (docs/ABI_MODULE_LOADER_DESIGN.md §2.4 + docs/MODULE_DATAFLOW_DESIGN.md §4):
 *   geom: "shared_buffers.outputs" names the buffer with dtype float32 and count 4 * n_atoms, "produces_forces": false;
 *   harm: "shared_buffers.inputs" names it the same way; harm_direct: no shared buffers. No globals, no per_particle.
 * Buffers: positions (read, device float[3N]); forces / energy (write, harm and harm_direct only); the shared buffer
 * (write for geom, read for harm). A required one missing or with the wrong access is MOLINK_ERR_INVALID_ARG.
 * Contract (molink_module_buffer_contract, docs/MODULE_DATAFLOW_DESIGN.md §9): geom gives, harm requires
 *   {"kind": "dataflow_probe.geometry/1", "layout": "r,ux,uy,uz", "origin": <config.origin, default "0,0,0">, "n_atoms": N}
 * (config.origin only labels the contract — the geometry is always about 0,0,0 — so a test can make the two sides disagree).
 */

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int kThreads = 256;
enum Role { GEOM, HARM, HARM_DIRECT };

__device__ __noinline__ float4 geometry(const float* __restrict__ pos, int i) {
    const double x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const double r = sqrt(x * x + y * y + z * z);
    const double inv = r > 0.0 ? 1.0 / r : 0.0;
    return make_float4((float) r, (float) (x * inv), (float) (y * inv), (float) (z * inv));
}

__device__ __noinline__ void harmonic(float4 g, double k, float* __restrict__ f, double* __restrict__ e) {
    const double r = g.x;
    f[0] = (float) (-k * r * (double) g.y);
    f[1] = (float) (-k * r * (double) g.z);
    f[2] = (float) (-k * r * (double) g.w);
    *e = 0.5 * k * r * r;
}

__global__ void geom_kernel(const float* __restrict__ pos, float4* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = geometry(pos, i);
}

__global__ void harm_kernel(const float* __restrict__ pos, const float4* __restrict__ g, double k, float* __restrict__ forces,
                            double* __restrict__ energy_atom, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 gi = g != nullptr ? g[i] : geometry(pos, i);
    harmonic(gi, k, forces + 3 * i, energy_atom + i);
}

// One block sums the per-atom energies in a fixed order (deterministic), as in abi_probe.
__global__ void reduce_energy_kernel(const double* __restrict__ energy_atom, int n, double* __restrict__ energy) {
    __shared__ double partial[kThreads];
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += energy_atom[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *energy = partial[0];
}

thread_local std::string create_error;

molink_status create_fail(molink_status status, const std::string& reason) {
    create_error = reason;
    return status;
}

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
    molink_access access = MOLINK_ACCESS_READ;
    bool seen = false;
};

struct Probe {
    Role role = GEOM;
    int n = 0;
    double k = 0.0;
    std::string buffer;
    std::string contract;
    double* energy_atom_d = nullptr;
    Slot pos, forces, energy, shared;
    std::string last_error;
};

Probe* as_state(const molink_module* m) {
    return reinterpret_cast<Probe*>(const_cast<molink_module*>(m));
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
    if (p >= s.size() || s[p] != open) return "";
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

// The list "inputs" / "outputs" of "shared_buffers" has exactly one entry: name `buffer`, dtype float32, count 4n.
bool one_buffer(const std::string& lists, const char* which, const std::string& buffer, int n, std::string& why) {
    const std::string list = enclosed(lists, find_key(lists, which), '[', ']');
    const size_t first = list.find('{');
    if (first == std::string::npos || list.find('{', first + 1) != std::string::npos) {
        why = std::string("shared_buffers.") + which + " must name exactly one buffer";
        return false;
    }
    const std::string e = enclosed(list, first, '{', '}');
    const size_t pc = find_key(e, "count");
    if (quoted(e, find_key(e, "name")) != buffer || quoted(e, find_key(e, "dtype")) != "float32" || pc == std::string::npos ||
        std::strtoll(e.c_str() + pc, nullptr, 10) != 4LL * n) {
        why = std::string("shared_buffers.") + which + " must be {\"name\": \"" + buffer + "\", \"dtype\": \"float32\", \"count\": " +
              std::to_string(4LL * n) + "}";
        return false;
    }
    return true;
}

} // namespace

extern "C" {

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    create_error.clear();
    if (!desc || !out) return create_fail(MOLINK_ERR_INVALID_ARG, "null descriptor or output pointer");
    if (desc->abi_version != MOLINK_ABI_VERSION) return create_fail(MOLINK_ERR_INVALID_ARG, "abi_version mismatch");
    *out = nullptr;
    const std::string json = desc->manifest_json ? std::string(desc->manifest_json, desc->manifest_len) : std::string();
    const size_t pn = find_key(json, "n_atoms");
    const std::string config = enclosed(json, find_key(json, "config"), '{', '}');
    if (pn == std::string::npos || config.empty()) return create_fail(MOLINK_ERR_INVALID_ARG, "not a MOLINK create JSON");
    auto* s = new Probe();
    s->n = (int) std::strtol(json.c_str() + pn, nullptr, 10);
    const std::string role = quoted(config, find_key(config, "role"));
    s->buffer = quoted(config, find_key(config, "buffer"));
    const size_t pk = find_key(config, "k");
    s->k = pk == std::string::npos ? 0.0 : std::strtod(config.c_str() + pk, nullptr);
    const std::string lists = enclosed(json, find_key(json, "shared_buffers"), '{', '}');
    const size_t ppf = find_key(json, "produces_forces");
    const bool no_forces = ppf != std::string::npos && json.compare(ppf, 5, "false") == 0;
    std::string why;
    if (role == "geom") {
        s->role = GEOM;
        if (s->buffer.empty() || !one_buffer(lists, "outputs", s->buffer, s->n, why) || !no_forces)
            why = why.empty() ? "geom needs config.buffer, that buffer as its only output, and produces_forces false" : why;
    }
    else if (role == "harm" || role == "harm_direct") {
        s->role = role == "harm" ? HARM : HARM_DIRECT;
        if (pk == std::string::npos || no_forces)
            why = role + " needs config.k and gives forces";
        else if (s->role == HARM && (s->buffer.empty() || !one_buffer(lists, "inputs", s->buffer, s->n, why)))
            why = why.empty() ? "harm needs config.buffer as its only input" : why;
        else if (s->role == HARM_DIRECT && !lists.empty())
            why = "harm_direct takes no shared buffers";
    }
    else
        why = "config.role must be geom, harm or harm_direct";
    if (s->n <= 0) why = "n_atoms must be positive";
    const std::string origin = quoted(config, find_key(config, "origin"));
    s->contract = "{\"kind\": \"dataflow_probe.geometry/1\", \"layout\": \"r,ux,uy,uz\", \"origin\": \"" +
                  (origin.empty() ? std::string("0,0,0") : origin) + "\", \"n_atoms\": " + std::to_string(s->n) + "}";
    if (!why.empty()) {
        delete s;
        return create_fail(MOLINK_ERR_INVALID_ARG, why);
    }
    if (s->role != GEOM && cudaMalloc(&s->energy_atom_d, (size_t) s->n * sizeof(double)) != cudaSuccess) {
        delete s;
        return create_fail(MOLINK_ERR_OOM, "cudaMalloc of the per-atom energy scratch failed");
    }
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    Probe* s = as_state(m);
    if (s == nullptr) return MOLINK_ERR_INVALID_ARG;
    cudaFree(s->energy_atom_d);
    delete s;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
    return "{\"name\": \"dataflow_probe\"}";
}

const char* molink_module_buffer_contract(const molink_module* m, const char* buffer) {
    const Probe* s = as_state(m);
    if (s == nullptr || buffer == nullptr || s->role == HARM_DIRECT || s->buffer != buffer) return nullptr;
    return s->contract.c_str();
}

const char* molink_module_create_error(void) {
    return create_error.empty() ? nullptr : create_error.c_str();
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    if (m == nullptr || variant_id == nullptr || std::strcmp(variant_id, "native_cuda") != 0) return MOLINK_ERR_UNSUPPORTED;
    return MOLINK_OK;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    Probe* s = as_state(m);
    if (s == nullptr || map == nullptr) return MOLINK_ERR_INVALID_ARG;
    s->pos = s->forces = s->energy = s->shared = Slot{};
    for (size_t i = 0; i < map->n_slots; ++i) {
        const molink_buffer_slot& b = map->slots[i];
        Slot* t = nullptr;
        if (std::strcmp(b.name, "positions") == 0) t = &s->pos;
        else if (std::strcmp(b.name, "forces") == 0) t = &s->forces;
        else if (std::strcmp(b.name, "energy") == 0) t = &s->energy;
        else if (!s->buffer.empty() && s->buffer == b.name) t = &s->shared;
        if (t == nullptr) continue;
        if (b.location != MOLINK_LOC_DEVICE || b.ptr == nullptr) {
            s->last_error = std::string("buffer ") + b.name + " must be non-null device memory";
            return MOLINK_ERR_INVALID_ARG;
        }
        *t = Slot{b.ptr, b.nbytes, b.access, true};
    }
    const size_t n3 = 3 * (size_t) s->n;
    if (!s->pos.seen || s->pos.nbytes < n3 * sizeof(float)) {
        s->last_error = "positions missing or too small";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (s->role != GEOM && (!s->forces.seen || !s->energy.seen || s->forces.nbytes < n3 * sizeof(float))) {
        s->last_error = "forces / energy missing";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (s->role != HARM_DIRECT) {
        const bool write = s->role == GEOM;
        const bool ok_access = write ? s->shared.access != MOLINK_ACCESS_READ : s->shared.access != MOLINK_ACCESS_WRITE;
        if (!s->shared.seen || s->shared.nbytes < 4 * (size_t) s->n * sizeof(float) || !ok_access) {
            s->last_error = "shared buffer " + s->buffer + " missing, too small or bound " + (write ? "read-only" : "write-only");
            return MOLINK_ERR_INVALID_ARG;
        }
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t, molink_event*) {
    Probe* s = as_state(m);
    if (s == nullptr) return MOLINK_ERR_INVALID_ARG;
    cudaStream_t st = (cudaStream_t) stream;
    const int blocks = (s->n + kThreads - 1) / kThreads;
    if (s->role == GEOM)
        geom_kernel<<<blocks, kThreads, 0, st>>>((const float*) s->pos.ptr, (float4*) s->shared.ptr, s->n);
    else {
        harm_kernel<<<blocks, kThreads, 0, st>>>((const float*) s->pos.ptr,
                                                 s->role == HARM ? (const float4*) s->shared.ptr : nullptr, s->k,
                                                 (float*) s->forces.ptr, s->energy_atom_d, s->n);
        reduce_energy_kernel<<<1, kThreads, 0, st>>>(s->energy_atom_d, s->n, (double*) s->energy.ptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        s->last_error = std::string("kernel launch: ") + cudaGetErrorString(e);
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
    const Probe* s = as_state(m);
    return s == nullptr ? "null module" : s->last_error.c_str();
}

} // extern "C"
