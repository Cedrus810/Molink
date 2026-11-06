/*
 * abi_probe_cuda.cu — MOLINK ABI 0.1 example module for the generic loader MOLINKForce("abi.module")
 * (docs/ABI_MODULE_LOADER_DESIGN.md). It exercises every buffer of the standard table (§2.3) so the loader can be
 * accepted without any other project's module:
 *
 *   U = s * sum_i 0.5 k_i w_i |D_i|^2 ,  D_i = x_i - (x0_i, y0_i, z0_i)  (minimum image with `box` in periodic systems)
 *   F_i = -s k_i w_i D_i ;  particles with k_i <= 0 are unrestrained (force 0)
 *   w_i = 1 without a table; with the optional 1-D table "w" (§2.9), w_i = w[rint(g_i)] (0 outside the table), g_i being a
 *   fifth per-particle parameter.
 *
 * Same physics as kokkos.restraint with its "scale" slot, so the test compares it with a CustomExternalForce
 * "s*0.5*k*periodicdistance(...)^2".
 *
 * Create JSON (§2.4) checked here: "per_particle" must be ["k", "x0", "y0", "z0"], or ["k", "x0", "y0", "z0", "g"] together
 * with exactly one 1-D table named "w" in "tables"; "globals" must name exactly one parameter (the scale s);
 * "n_atoms" and "periodic" are kept. "config" is not used.
 * Buffers (rule B1: bound before every enqueue, consumed by it):
 *   positions        read   device  float[3N]   nm, system order, unwrapped
 *   forces           write  device  float[3N]   kJ/mol/nm, all 3N written
 *   energy           write  device  double[1]   kJ/mol
 *   particle_params  read   device  double[PN]  (k, x0, y0, z0[, g]) per particle, P = 4 or 5
 *   tables           read   device  double[L]   the table "w" (only with a table)
 *   globals          read   host    double[1]   s, passed to the kernel by value
 *   box              read   host    double[9]   a, b, c rows (required when periodic), passed by value
 * Other standard names are ignored; a required one missing is MOLINK_ERR_INVALID_ARG.
 * create has no module handle when it fails, so the reason is kept per thread and read back through the optional
 * symbol molink_module_create_error() (docs/ABI_MODULE_LOADER_DESIGN.md §2.5).
 */

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;

struct Box {
    double a[3], b[3], c[3];     // rows
    double ia[3], ib[3], ic[3];  // reciprocal rows (a* = (b x c) / V, ...)
};

Box makeBox(const double* v) {
    Box x;
    for (int d = 0; d < 3; ++d) {
        x.a[d] = v[d];
        x.b[d] = v[3 + d];
        x.c[d] = v[6 + d];
    }
    const double bxc[3] = {x.b[1] * x.c[2] - x.b[2] * x.c[1], x.b[2] * x.c[0] - x.b[0] * x.c[2], x.b[0] * x.c[1] - x.b[1] * x.c[0]};
    const double cxa[3] = {x.c[1] * x.a[2] - x.c[2] * x.a[1], x.c[2] * x.a[0] - x.c[0] * x.a[2], x.c[0] * x.a[1] - x.c[1] * x.a[0]};
    const double axb[3] = {x.a[1] * x.b[2] - x.a[2] * x.b[1], x.a[2] * x.b[0] - x.a[0] * x.b[2], x.a[0] * x.b[1] - x.a[1] * x.b[0]};
    const double inv = 1.0 / (x.a[0] * bxc[0] + x.a[1] * bxc[1] + x.a[2] * bxc[2]);
    for (int d = 0; d < 3; ++d) {
        x.ia[d] = bxc[d] * inv;
        x.ib[d] = cxa[d] * inv;
        x.ic[d] = axb[d] * inv;
    }
    return x;
}

__global__ void probe_kernel(const float* __restrict__ pos, const double* __restrict__ params, int n_params,
                             const double* __restrict__ table, int table_len,
                             float* __restrict__ forces, double* __restrict__ energy_atom,
                             double s, bool periodic, Box box, int n_atoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
    const double* p = params + n_params * i;
    double k = p[0];
    if (table != nullptr && k > 0.0) {  // same rounding as OpenMM's Discrete1DFunction
        const int g = (int) rint(p[4]);
        k *= (g >= 0 && g < table_len) ? table[g] : 0.0;
    }
    if (k <= 0.0) {
        forces[3 * i] = forces[3 * i + 1] = forces[3 * i + 2] = 0.0f;
        energy_atom[i] = 0.0;
        return;
    }
    double dx = (double) pos[3 * i] - p[1];
    double dy = (double) pos[3 * i + 1] - p[2];
    double dz = (double) pos[3 * i + 2] - p[3];
    if (periodic) {  // fractional coordinates, round to nearest (same method as OpenMM's periodicdistance)
        double fx = box.ia[0] * dx + box.ia[1] * dy + box.ia[2] * dz;
        double fy = box.ib[0] * dx + box.ib[1] * dy + box.ib[2] * dz;
        double fz = box.ic[0] * dx + box.ic[1] * dy + box.ic[2] * dz;
        fx -= rint(fx);
        fy -= rint(fy);
        fz -= rint(fz);
        dx = fx * box.a[0] + fy * box.b[0] + fz * box.c[0];
        dy = fx * box.a[1] + fy * box.b[1] + fz * box.c[1];
        dz = fx * box.a[2] + fy * box.b[2] + fz * box.c[2];
    }
    const double ks = s * k;
    forces[3 * i] = (float) (-ks * dx);
    forces[3 * i + 1] = (float) (-ks * dy);
    forces[3 * i + 2] = (float) (-ks * dz);
    energy_atom[i] = 0.5 * ks * (dx * dx + dy * dy + dz * dz);
}

// One block sums the per-atom energies in a fixed order (deterministic), as in the Tool S example.
__global__ void reduce_energy_kernel(const double* __restrict__ energy_atom, int n_atoms, double* __restrict__ energy) {
    __shared__ double partial[kThreads];
    double sum = 0.0;
    for (int i = threadIdx.x; i < n_atoms; i += blockDim.x) sum += energy_atom[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *energy = partial[0];
}

thread_local std::string create_error;  // reason of this thread's last failed create

molink_status create_fail(molink_status status, const std::string& reason) {
    create_error = reason;
    return status;
}

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
    bool seen = false;
};

struct Probe {
    std::mutex mu;
    int n_atoms = 0;
    bool periodic = false;
    int n_params = 4;    // 5 with the table
    int table_len = 0;   // 0: no table
    double* energy_atom_d = nullptr;  // module-owned scratch, freed in destroy
    bool bound = false;
    Slot pos, forces, energy, params, globals, box, tables;
    std::string last_error;
};

Probe* as_state(const molink_module* m) {
    return reinterpret_cast<Probe*>(const_cast<molink_module*>(m));
}

// Value text right after "key": in a JSON text, or npos.
size_t find_key(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return p;
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return p;
    ++p;
    while (p < s.size() && std::isspace((unsigned char) s[p])) ++p;
    return p;
}

// Quoted strings of the list starting at p ('['); false if malformed.
bool string_list(const std::string& s, size_t p, std::vector<std::string>& out) {
    if (p >= s.size() || s[p] != '[') return false;
    const size_t end = s.find(']', p);
    if (end == std::string::npos) return false;
    for (size_t i = p + 1; i < end; ++i) {
        if (s[i] != '"') continue;
        const size_t e = s.find('"', i + 1);
        if (e == std::string::npos || e > end) return false;
        out.push_back(s.substr(i + 1, e - i - 1));
        i = e;
    }
    return true;
}

// The bracketed value starting at p, nested brackets allowed; "" if malformed.
std::string bracketed(const std::string& s, size_t p) {
    if (p >= s.size() || s[p] != '[') return "";
    int depth = 0;
    for (size_t q = p; q < s.size(); ++q) {
        if (s[q] == '[') ++depth;
        if (s[q] == ']' && --depth == 0) return s.substr(p, q - p + 1);
    }
    return "";
}

void clear_binding(Probe* s) {
    s->bound = false;
    s->pos = s->forces = s->energy = s->params = s->globals = s->box = s->tables = Slot{};
}

const char* slot_problem(const molink_buffer_slot& slot, molink_location loc, bool need_write) {
    if (slot.location != loc) return loc == MOLINK_LOC_HOST ? "must be host memory" : "must be device memory";
    if (slot.ptr == nullptr) return "has a null pointer";
    const bool ok = need_write ? (slot.access == MOLINK_ACCESS_WRITE || slot.access == MOLINK_ACCESS_READWRITE)
                               : (slot.access == MOLINK_ACCESS_READ || slot.access == MOLINK_ACCESS_READWRITE);
    return ok ? nullptr : "access mode does not match the module's use";
}

} // namespace

extern "C" {

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    create_error.clear();
    if (!desc || !out) return create_fail(MOLINK_ERR_INVALID_ARG, "null descriptor or output pointer");
    if (desc->abi_version != MOLINK_ABI_VERSION) return create_fail(MOLINK_ERR_INVALID_ARG, "abi_version mismatch");
    *out = nullptr;
    const std::string json = desc->manifest_json ? std::string(desc->manifest_json, desc->manifest_len) : std::string();
    std::vector<std::string> per_particle, globals;
    const size_t pp = find_key(json, "per_particle"), pg = find_key(json, "globals"), pn = find_key(json, "n_atoms"),
                 pperiodic = find_key(json, "periodic");
    if (pp == std::string::npos || pg == std::string::npos || pn == std::string::npos || pperiodic == std::string::npos ||
        !string_list(json, pp, per_particle) || !string_list(json, pg, globals))
        return create_fail(MOLINK_ERR_INVALID_ARG, "manifest_json is not a MOLINK create JSON (per_particle, globals,"
                                                   " n_atoms, periodic)");
    // "tables": [] or one 1-D table named "w" (then per_particle carries g).
    const size_t pt = find_key(json, "tables");
    const std::string tables = pt == std::string::npos ? std::string("[]") : bracketed(json, pt);
    int table_len = 0;
    if (tables.find('{') != std::string::npos) {
        std::vector<std::string> name;
        const size_t pname = find_key(tables, "name"), pshape = find_key(tables, "shape");
        if (tables.find('{', tables.find('{') + 1) != std::string::npos || pname == std::string::npos ||
            pshape == std::string::npos || tables.compare(pname, 3, "\"w\"") != 0)
            return create_fail(MOLINK_ERR_INVALID_ARG, "at most one table, named \"w\", is supported");
        const std::string shape = bracketed(tables, pshape);
        if (shape.empty() || shape.find(',') != std::string::npos)
            return create_fail(MOLINK_ERR_INVALID_ARG, "table \"w\" must be 1-D");
        table_len = (int) std::strtol(shape.c_str() + 1, nullptr, 10);
    }
    const std::vector<std::string> base = {"k", "x0", "y0", "z0"}, with_g = {"k", "x0", "y0", "z0", "g"};
    if (table_len == 0 && per_particle != base)
        return create_fail(MOLINK_ERR_INVALID_ARG, "per_particle must be [k, x0, y0, z0]");
    if (table_len > 0 && per_particle != with_g)
        return create_fail(MOLINK_ERR_INVALID_ARG, "with table \"w\", per_particle must be [k, x0, y0, z0, g]");
    if (globals.size() != 1)
        return create_fail(MOLINK_ERR_INVALID_ARG, "exactly one global parameter (the scale) is required, got " +
                                                   std::to_string(globals.size()));
    auto* s = new Probe();
    s->n_atoms = (int) std::strtol(json.c_str() + pn, nullptr, 10);
    s->periodic = json.compare(pperiodic, 4, "true") == 0;
    s->n_params = table_len > 0 ? 5 : 4;
    s->table_len = table_len;
    if (s->n_atoms <= 0) {
        delete s;
        return create_fail(MOLINK_ERR_INVALID_ARG, "n_atoms must be positive");
    }
    if (cudaMalloc(&s->energy_atom_d, (size_t) s->n_atoms * sizeof(double)) != cudaSuccess) {
        delete s;
        return create_fail(MOLINK_ERR_OOM, "cudaMalloc of the per-atom energy scratch failed");
    }
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    Probe* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    cudaFree(s->energy_atom_d);  // only module-owned memory
    delete s;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    (void) m;
    return "{\"name\":\"abi_probe\",\"variant\":\"native_cuda\",\"abi\":\"0.1\"}";
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    Probe* s = as_state(m);
    std::lock_guard<std::mutex> lk(s->mu);
    clear_binding(s);
    if (!map || (!map->slots && map->n_slots > 0)) {
        s->last_error = "buffer map is null";
        return MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < map->n_slots; ++i) {
        const molink_buffer_slot& slot = map->slots[i];
        if (!slot.name) {
            s->last_error = "buffer slot without a name";
            return MOLINK_ERR_INVALID_ARG;
        }
        const std::string name(slot.name);
        Slot* view = nullptr;
        molink_location loc = MOLINK_LOC_DEVICE;
        bool write = false;
        size_t want = 0;
        const size_t n = (size_t) s->n_atoms;
        if (name == "positions") { view = &s->pos; want = 3 * n * sizeof(float); }
        else if (name == "forces") { view = &s->forces; write = true; want = 3 * n * sizeof(float); }
        else if (name == "energy") { view = &s->energy; write = true; want = sizeof(double); }
        else if (name == "particle_params") { view = &s->params; want = (size_t) s->n_params * n * sizeof(double); }
        else if (name == "tables" && s->table_len > 0) { view = &s->tables; want = (size_t) s->table_len * sizeof(double); }
        else if (name == "globals") { view = &s->globals; loc = MOLINK_LOC_HOST; want = sizeof(double); }
        else if (name == "box") { view = &s->box; loc = MOLINK_LOC_HOST; want = 9 * sizeof(double); }
        else continue;  // §2.3: standard names this module does not use are ignored
        const char* problem = view->seen ? "bound more than once" : slot_problem(slot, loc, write);
        if (!problem && slot.nbytes != want) problem = "has the wrong size";
        if (problem) {
            s->last_error = "buffer slot '" + name + "' " + problem;
            clear_binding(s);
            return MOLINK_ERR_INVALID_ARG;
        }
        view->ptr = slot.ptr;
        view->nbytes = slot.nbytes;
        view->seen = true;
    }
    if (!s->pos.seen || !s->forces.seen || !s->energy.seen || !s->params.seen || !s->globals.seen ||
        (s->periodic && !s->box.seen) || (s->table_len > 0 && !s->tables.seen)) {
        s->last_error = "required buffer missing: positions, forces, energy, particle_params, globals"
                        " (and box for periodic systems, tables with the table)";
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    Probe* s = as_state(m);
    if (!variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        s->last_error = "only variant 'native_cuda' is built";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    Probe* s = as_state(m);
    (void) signal;  // abi.h: recorded by the runtime
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue (rule B1)";
        return MOLINK_ERR_CONTRACT;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    molink_status status = MOLINK_OK;
    if (n_wait > 0 && !wait) {
        s->last_error = "wait list is null";
        status = MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; status == MOLINK_OK && i < n_wait; ++i)
        if (cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait[i]), 0) != cudaSuccess) {
            s->last_error = "cudaStreamWaitEvent failed";
            status = MOLINK_ERR_DEVICE;
        }
    if (status == MOLINK_OK) {
        // Host values are read now and passed by value: no copy from host memory, no host synchronization.
        const double scale = *static_cast<const double*>(s->globals.ptr);
        Box box{};
        if (s->periodic)
            box = makeBox(static_cast<const double*>(s->box.ptr));
        const int n = s->n_atoms, blocks = (n + kThreads - 1) / kThreads;
        probe_kernel<<<blocks, kThreads, 0, cs>>>(static_cast<const float*>(s->pos.ptr),
                                                  static_cast<const double*>(s->params.ptr), s->n_params,
                                                  static_cast<const double*>(s->tables.ptr), s->table_len,
                                                  static_cast<float*>(s->forces.ptr), s->energy_atom_d, scale,
                                                  s->periodic, box, n);
        reduce_energy_kernel<<<1, kThreads, 0, cs>>>(s->energy_atom_d, n, static_cast<double*>(s->energy.ptr));
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            s->last_error = cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    clear_binding(s);  // rule B1: consumed whether or not the call succeeded
    return status;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void) m; (void) ref; (void) out;
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report* r) { (void) r; return MOLINK_OK; }

const char* molink_module_last_error(const molink_module* m) {
    return as_state(m)->last_error.c_str();
}

// Optional symbol (not in abi.h): reason of this thread's last failed molink_module_create, NULL if none.
const char* molink_module_create_error(void) {
    return create_error.empty() ? nullptr : create_error.c_str();
}

} // extern "C"
