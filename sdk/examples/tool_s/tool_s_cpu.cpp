/*
 * tool_s_cpu.cpp — Tool S (harmonic) CPU variant, MOLINK ABI 0.1.
 *
 * E(r) = 0.5 k sum |r - r0|^2 ;  F = -k (r - r0)
 * STATUS: skeleton — compiles standalone (see CMakeLists); the buffer-map
 * wiring is exercised via the ctypes tests and the Phase 1 harness.
 * TODO(runtime): validation oracle hooks (tool_s/reference.py) not yet wired.
 */

#include "molink/abi.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct HarmonicState {
    double k = 100.0;                 // kJ/mol/nm^2 (matches manifest physics)
    std::vector<double> ref;          // owned copy of ref_positions, nm, 3N
    size_t n_atoms = 0;

    // bound buffers (rule B1: bind grants them, the next enqueue consumes
    // them; never cached across enqueues)
    const float* positions = nullptr; // 3N, nm
    float*       forces = nullptr;    // 3N, kJ/mol/nm
    double*      energy = nullptr;    // 1,  kJ/mol
    bool         bound = false;
    std::string  last_error;

    std::mutex mu;
};

HarmonicState* as_state(molink_module* m) { return reinterpret_cast<HarmonicState*>(m); }
const HarmonicState* as_state(const molink_module* m) {
    return reinterpret_cast<const HarmonicState*>(m);
}

void clear_binding(HarmonicState* s) {
    s->positions = s->forces = nullptr;
    s->energy = nullptr;
    s->bound = false;
}

double energy_forces_cpu(const double* pos, const double* ref, size_t n, double k, double* forces) {
    double e = 0.0;
    for (size_t i = 0; i < 3 * n; ++i) {
        const double d = pos[i] - ref[i];
        e += d * d;
        forces[i] = static_cast<float>(-k * d);
    }
    return 0.5 * k * e;
}

// One observed slot, remembered until the whole map has been validated.
struct SlotView {
    void* ptr = nullptr;
    size_t nbytes = 0;
    molink_access access = MOLINK_ACCESS_READ;
    bool seen = false;
};

// nullptr on success, else the reason this slot cannot be honoured.
const char* slot_problem(const molink_buffer_slot& slot, bool need_read, bool need_write) {
    if (slot.location != MOLINK_LOC_HOST) return "must be host memory";
    if (slot.ptr == nullptr) return "has a null pointer";
    const bool can_read = slot.access == MOLINK_ACCESS_READ ||
                          slot.access == MOLINK_ACCESS_READWRITE;
    const bool can_write = slot.access == MOLINK_ACCESS_WRITE ||
                           slot.access == MOLINK_ACCESS_READWRITE;
    if ((need_read && !can_read) || (need_write && !can_write))
        return "access mode does not match the module's declared use";
    return nullptr;
}

} // namespace

extern "C" {

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    if (!desc || !out || desc->abi_version != MOLINK_ABI_VERSION) return MOLINK_ERR_INVALID_ARG;
    auto* s = new HarmonicState();
    // TODO(ABI): parse desc->manifest_json for k, ref_positions source, units.
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    delete as_state(m);
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    (void)m;
    return "{\"name\":\"tool_s\",\"variant\":\"cpu_vectorized\",\"abi\":\"0.1\"}";
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    auto* s = as_state(m);
    std::lock_guard<std::mutex> lk(s->mu);
    // Validate the entire map before retaining anything: on any failure the
    // module keeps no usable binding, so a later enqueue cannot run against a
    // half-bound state.
    clear_binding(s);
    s->n_atoms = 0;
    s->ref.clear();
    if (!map || (!map->slots && map->n_slots > 0)) {
        s->last_error = "buffer map is null";
        return MOLINK_ERR_INVALID_ARG;
    }

    SlotView v_pos, v_ref, v_forces, v_energy;
    for (size_t i = 0; i < map->n_slots; ++i) {
        const auto& slot = map->slots[i];
        if (!slot.name) {
            s->last_error = "buffer slot without a name";
            return MOLINK_ERR_INVALID_ARG;
        }
        const std::string name(slot.name);
        SlotView* view = nullptr;
        bool need_read = false, need_write = false;
        const char* problem = nullptr;
        if (name == "positions") {
            view = &v_pos; need_read = true;
        } else if (name == "ref_positions") {
            view = &v_ref; need_read = true;
        } else if (name == "forces_s") {
            view = &v_forces; need_write = true;
        } else if (name == "energy_s") {
            view = &v_energy; need_write = true;
        } else if (name == "box" || name == "neighbors") {
            continue;  // declared by the manifest, unused by the harmonic example
        } else {
            problem = "is not a buffer of this module";
        }
        if (!problem && view->seen) problem = "bound more than once";
        if (!problem) problem = slot_problem(slot, need_read, need_write);
        if (problem) {
            s->last_error = "buffer slot '" + name + "' " + problem;
            return MOLINK_ERR_INVALID_ARG;
        }
        view->ptr = slot.ptr;
        view->nbytes = slot.nbytes;
        view->access = slot.access;
        view->seen = true;
    }

    if (!v_pos.seen || !v_ref.seen || !v_forces.seen || !v_energy.seen) {
        s->last_error = "buffer map incomplete: positions, ref_positions, "
                        "forces_s and energy_s are all required";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (v_pos.nbytes == 0 || v_pos.nbytes % (3 * sizeof(float)) != 0) {
        s->last_error = "buffer slot 'positions' nbytes must be a positive "
                        "multiple of 3 * sizeof(float)";
        return MOLINK_ERR_INVALID_ARG;
    }
    const size_t n_atoms = v_pos.nbytes / (3 * sizeof(float));
    const size_t want_forces = 3 * n_atoms * sizeof(float);
    const size_t want_ref = 3 * n_atoms * sizeof(double);
    if (v_forces.nbytes != want_forces) {
        s->last_error = "buffer slot 'forces_s' nbytes " + std::to_string(v_forces.nbytes) +
                        " != required " + std::to_string(want_forces) +
                        " (3 * " + std::to_string(n_atoms) + " atoms * sizeof(float))";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (v_ref.nbytes != want_ref) {
        s->last_error = "buffer slot 'ref_positions' nbytes " + std::to_string(v_ref.nbytes) +
                        " != required " + std::to_string(want_ref) +
                        " (3 * " + std::to_string(n_atoms) + " atoms * sizeof(double))";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (v_energy.nbytes != sizeof(double)) {
        s->last_error = "buffer slot 'energy_s' nbytes " + std::to_string(v_energy.nbytes) +
                        " != required " + std::to_string(sizeof(double));
        return MOLINK_ERR_INVALID_ARG;
    }
    const auto aligned = [](const void* p, size_t a) {
        return (reinterpret_cast<std::uintptr_t>(p) % a) == 0;
    };
    if (!aligned(v_pos.ptr, alignof(float)) || !aligned(v_forces.ptr, alignof(float)) ||
        !aligned(v_ref.ptr, alignof(double)) || !aligned(v_energy.ptr, alignof(double))) {
        s->last_error = "buffer slot pointer is not element-aligned";
        return MOLINK_ERR_INVALID_ARG;
    }

    s->ref.assign(static_cast<const double*>(v_ref.ptr),
                  static_cast<const double*>(v_ref.ptr) + 3 * n_atoms);
    s->positions = static_cast<const float*>(v_pos.ptr);
    s->forces = static_cast<float*>(v_forces.ptr);
    s->energy = static_cast<double*>(v_energy.ptr);
    s->n_atoms = n_atoms;
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    auto* s = as_state(m);
    if (!variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "cpu_vectorized") != 0) {
        s->last_error = "cpu build only implements variant 'cpu_vectorized'";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream,
                                    const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    auto* s = as_state(m);
    (void)stream; (void)wait; (void)n_wait; (void)signal; // Phase 1: synchronous
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue "
                        "(rule B1: an enqueue consumes its binding)";
        return MOLINK_ERR_CONTRACT;
    }
    // positions arrive as float nm; compute in double (manifest precision)
    std::vector<double> pos(3 * s->n_atoms);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = s->positions[i];

    std::vector<double> forces(3 * s->n_atoms);
    const double e = energy_forces_cpu(pos.data(), s->ref.data(), s->n_atoms, s->k, forces.data());

    for (size_t i = 0; i < forces.size(); ++i) s->forces[i] = static_cast<float>(forces[i]);
    *s->energy = e;
    // Rule B1: the binding is consumed — external pointers are dead after
    // this call, and the next enqueue must rebind.
    clear_binding(s);
    return MOLINK_OK;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void)m; (void)ref; (void)out;
    // TODO(Phase 1): run both paths on identical coordinates, fill report with
    // dE (relative), per-atom |dF| max/RMS (gate: <1e-8 relative, FP64).
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report* r) { (void)r; return MOLINK_OK; }

const char* molink_module_last_error(const molink_module* m) {
    return as_state(m)->last_error.c_str();
}

} // extern "C"
