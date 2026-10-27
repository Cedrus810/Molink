/*
 * tool_s_cuda.cu — Tool S (harmonic) CUDA variant, MOLINK ABI 0.1.
 *
 * STATUS: skeleton. No nvcc on the dev node; compile and debug on the GPU
 * node (sm_86/sm_89). Runtime binding (streams/events from abi.h) is stubbed
 * with plain CUDA; the Phase 2 event-graph path replaces the explicit sync.
 *
 * Layout per ARCH §7.3: OpenMM owns positions; module owns forces_s/energy_s;
 * everything device-resident, no host round trip.
 */

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

__global__ void harmonic_forces_kernel(const float* __restrict__ pos,
                                       const double* __restrict__ ref,
                                       float* __restrict__ forces,
                                       double* __restrict__ energy_block,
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
    energy_block[i] = 0.5 * k * (dx * dx + dy * dy + dz * dz); // block-summed below
}

struct HarmonicCuda {
    double k = 100.0;
    int n_atoms = 0;
    double* ref_d = nullptr;      // 3N (runtime-owned ref_positions mirror)
    float*  pos_d = nullptr;      // bound per enqueue (rule B1)
    float*  forces_d = nullptr;   // module-owned
    double* energy_block_d = nullptr;
    double* energy_d = nullptr;   // scalar result
    int blocks = 0, threads = 256;
    std::string last_error;
    std::mutex mu;

    cudaError_t alloc(size_t n) {
        cudaFree(ref_d); cudaFree(energy_block_d);
        if (cudaMalloc(&ref_d, 3 * n * sizeof(double)) != cudaSuccess) return cudaGetLastError();
        if (cudaMalloc(&energy_block_d, n * sizeof(double)) != cudaSuccess) return cudaGetLastError();
        return cudaSuccess;
    }
};

HarmonicCuda* as_state(molink_module* m) { return reinterpret_cast<HarmonicCuda*>(m); }
const HarmonicCuda* as_state(const molink_module* m) {
    return reinterpret_cast<const HarmonicCuda*>(m);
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
    cudaFree(s->ref_d); cudaFree(s->energy_block_d); cudaFree(s->energy_d);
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
    for (size_t i = 0; i < map->n_slots; ++i) {
        const auto& slot = map->slots[i];
        const std::string name(slot.name ? slot.name : "");
        if (name == "positions" && slot.location == MOLINK_LOC_DEVICE) {
            s->pos_d = static_cast<float*>(slot.ptr);          // not cached (B1)
            s->n_atoms = static_cast<int>(slot.nbytes / (3 * sizeof(float)));
            s->blocks = (s->n_atoms + s->threads - 1) / s->threads;
        } else if (name == "forces_s" && slot.location == MOLINK_LOC_DEVICE) {
            s->forces_d = static_cast<float*>(slot.ptr);
        } else if (name == "energy_s" && slot.location == MOLINK_LOC_DEVICE) {
            s->energy_d = static_cast<double*>(slot.ptr);
        } else if (name == "ref_positions" && slot.location == MOLINK_LOC_DEVICE) {
            // mirror into our own allocation; invalidate is declared via
            // side_effects.cuda_graph_invalidation = on_ref_positions_update
            cudaError_t err = s->alloc(slot.nbytes / sizeof(double));
            if (err != cudaSuccess) return MOLINK_ERR_OOM;
            cudaMemcpyAsync(s->ref_d, slot.ptr, slot.nbytes, cudaMemcpyDeviceToDevice);
        }
    }
    if (!s->pos_d || !s->forces_d || !s->energy_d || !s->ref_d) {
        s->last_error = "device buffer map incomplete";
        return MOLINK_ERR_INVALID_ARG;
    }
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
    std::lock_guard<std::mutex> lk(s->mu);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    // TODO(Phase 2): observe `wait` events via the runtime event graph instead
    // of a device-wide sync (ARCH §6.3 step 6).
    if (n_wait > 0) cudaStreamSynchronize(cs);

    harmonic_forces_kernel<<<s->blocks, s->threads, 0, cs>>>(
        s->pos_d, s->ref_d, s->forces_d, s->energy_block_d, s->k, s->n_atoms);

    // TODO(Phase 1 gate): replace with device-side block reduction; the scalar
    // copy is host-visible only when OpenMM asks for the energy (deferred
    // host read, ARCH risk list ".item() 同步" mitigation).
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        s->last_error = cudaGetErrorString(err);
        return MOLINK_ERR_DEVICE;
    }
    if (signal) *signal = nullptr; // Phase 2: real event handle
    return MOLINK_OK;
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
