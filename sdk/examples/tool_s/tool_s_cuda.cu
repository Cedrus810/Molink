/*
 * tool_s_cuda.cu — Tool S (harmonic) CUDA variant, MOLINK ABI 0.1.
 *
 * E(r) = 0.5 k sum |r - r0|^2 ;  F = -k (r - r0)
 *
 * Buffer contract (same element types as the CPU variant, tool_s_cpu.cpp):
 *   positions      read   device  float[3N]   nm
 *   ref_positions  read   device  double[3N]  nm
 *   forces_s       write  device  float[3N]   kJ/mol/nm
 *   energy_s       write  device  double[1]   kJ/mol
 * Rule B1: bind grants the pointers, the next enqueue consumes them; nothing
 * bound is cached, freed or copied by the module. Everything is enqueued on the
 * caller's stream; enqueue never synchronizes the host.
 *
 * 2026-11-01 (docs/MERGE_KOKKOS_PLAN.md §3.2 M3): energy is now reduced into
 * energy_s; wait events are honoured with cudaStreamWaitEvent; destroy frees
 * only module-owned memory; ref_positions is read in place (the old private
 * mirror was copied on the default stream, unordered with enqueue); bind is
 * validated like the CPU variant (F1) and consumed per enqueue (F3).
 */

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace {

constexpr int kThreads = 256;

__global__ void harmonic_forces_kernel(const float* __restrict__ pos,
                                       const double* __restrict__ ref,
                                       float* __restrict__ forces,
                                       double* __restrict__ energy_atom,
                                       double k, int n_atoms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;
    const int a = 3 * i;
    const double dx = static_cast<double>(pos[a])     - ref[a];
    const double dy = static_cast<double>(pos[a + 1]) - ref[a + 1];
    const double dz = static_cast<double>(pos[a + 2]) - ref[a + 2];
    forces[a]     = static_cast<float>(-k * dx);
    forces[a + 1] = static_cast<float>(-k * dy);
    forces[a + 2] = static_cast<float>(-k * dz);
    energy_atom[i] = 0.5 * k * (dx * dx + dy * dy + dz * dz);
}

// One block sums the per-atom energies in a fixed order (deterministic), then
// writes the scalar into the bound energy_s slot.
__global__ void reduce_energy_kernel(const double* __restrict__ energy_atom, int n_atoms,
                                     double* __restrict__ energy) {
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

struct HarmonicCuda {
    double k = 100.0;                 // kJ/mol/nm^2 (matches manifest physics / reference.py)
    // module-owned scratch: per-atom energies, grown on demand, freed in destroy
    double* energy_atom_d = nullptr;
    size_t energy_atom_capacity = 0;
    // bound buffers (rule B1)
    const float*  pos_d = nullptr;
    const double* ref_d = nullptr;
    float*        forces_d = nullptr;
    double*       energy_d = nullptr;
    int n_atoms = 0;
    bool bound = false;
    std::string last_error;
    std::mutex mu;
};

HarmonicCuda* as_state(molink_module* m) { return reinterpret_cast<HarmonicCuda*>(m); }
const HarmonicCuda* as_state(const molink_module* m) {
    return reinterpret_cast<const HarmonicCuda*>(m);
}

void clear_binding(HarmonicCuda* s) {
    s->pos_d = nullptr;
    s->ref_d = nullptr;
    s->forces_d = nullptr;
    s->energy_d = nullptr;
    s->n_atoms = 0;
    s->bound = false;
}

// One observed slot, remembered until the whole map has been validated.
struct SlotView {
    void* ptr = nullptr;
    size_t nbytes = 0;
    bool seen = false;
};

// nullptr on success, else the reason this slot cannot be honoured.
const char* slot_problem(const molink_buffer_slot& slot, bool need_read, bool need_write) {
    if (slot.location != MOLINK_LOC_DEVICE) return "must be device memory";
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
    *out = reinterpret_cast<molink_module*>(new HarmonicCuda());
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    // Only module-owned memory. Bound buffers belong to the runtime / OpenMM.
    cudaFree(s->energy_atom_d);
    delete s;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) {
    (void)m;
    return "{\"name\":\"tool_s\",\"variant\":\"native_cuda\",\"abi\":\"0.1\"}";
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    auto* s = as_state(m);
    std::lock_guard<std::mutex> lk(s->mu);
    // Validate the entire map before retaining anything: on any failure the
    // module keeps no usable binding.
    clear_binding(s);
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

    s->pos_d = static_cast<const float*>(v_pos.ptr);
    s->ref_d = static_cast<const double*>(v_ref.ptr);
    s->forces_d = static_cast<float*>(v_forces.ptr);
    s->energy_d = static_cast<double*>(v_energy.ptr);
    s->n_atoms = static_cast<int>(n_atoms);
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    auto* s = as_state(m);
    if (!variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        s->last_error = "cuda build only implements variant 'native_cuda'";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream,
                                    const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    auto* s = as_state(m);
    (void)signal;  // abi.h: the runtime records `signal` after the call
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue "
                        "(rule B1: an enqueue consumes its binding)";
        return MOLINK_ERR_CONTRACT;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int n = s->n_atoms;
    molink_status status = MOLINK_OK;

    if (n_wait > 0 && !wait) {
        s->last_error = "wait list is null";
        status = MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; status == MOLINK_OK && i < n_wait; ++i) {
        cudaError_t err = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait[i]), 0);
        if (err != cudaSuccess) {
            s->last_error = std::string("cudaStreamWaitEvent: ") + cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    if (status == MOLINK_OK && static_cast<size_t>(n) > s->energy_atom_capacity) {
        // Grows only when the system gets larger. cudaFree/cudaMalloc are
        // device-synchronous, so this only happens on the first call(s).
        cudaFree(s->energy_atom_d);
        s->energy_atom_d = nullptr;
        s->energy_atom_capacity = 0;
        if (cudaMalloc(&s->energy_atom_d, static_cast<size_t>(n) * sizeof(double)) != cudaSuccess) {
            s->last_error = "cudaMalloc of per-atom energy scratch failed";
            status = MOLINK_ERR_OOM;
        } else {
            s->energy_atom_capacity = static_cast<size_t>(n);
        }
    }
    if (status == MOLINK_OK) {
        const int blocks = (n + kThreads - 1) / kThreads;
        harmonic_forces_kernel<<<blocks, kThreads, 0, cs>>>(
            s->pos_d, s->ref_d, s->forces_d, s->energy_atom_d, s->k, n);
        reduce_energy_kernel<<<1, kThreads, 0, cs>>>(s->energy_atom_d, n, s->energy_d);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            s->last_error = cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    // Rule B1: the binding is consumed whether or not the call succeeded.
    clear_binding(s);
    return status;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void)m; (void)ref; (void)out;
    // TODO(Phase 1): FP64 reference comparison, gate <1e-8 relative.
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report* r) { (void)r; return MOLINK_OK; }

const char* molink_module_last_error(const molink_module* m) {
    return as_state(m)->last_error.c_str();
}

} // extern "C"
