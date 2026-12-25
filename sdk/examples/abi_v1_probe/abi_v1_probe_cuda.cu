/*
 * abi_v1_probe_cuda.cu — acceptance module of the optional symbols of molink/abi.h (ABI minor 1).
 *
 *   U = sum_{i<j} eps (1 - r^2 / rc^2)^3 for r < rc, minimum image; all pairs, FP64 on the float32 coordinates.
 *   With d = x_j - x_i and g = dU/dd = -(6 eps / rc^2) (1 - r^2/rc^2)^2 d:  F_i += g, F_j -= g; each atom gets half of the
 *   pair energy; W_cb = sum_pairs d_c g_b and dE/dh = inv(h)^T W (rows of h = box vectors, fixed fractional coordinates).
 *
 * Build options: PROBE_FORMAT 0 = float32, 1 = float64, 2 = int64_fixed_2p32; PROBE_TRICLINIC 0 = states "triclinic": false.
 * Config: {"eps": kJ/mol, "rc": nm, "fail_at": k (optional)}. fail_at: from the k-th enqueue on, check_status reports an error
 * (as a module with an asynchronous device flag would); enqueue itself keeps succeeding.
 */
#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int kThreads = 256;
constexpr int kTerms = 10;  // per atom: energy, W (9)

struct Box {
    double h[9];    // rows a, b, c
    double inv[9];  // s = d inv, d = s h (row vectors)
};

Box make_box(const double* v) {
    Box x;
    std::memcpy(x.h, v, sizeof(x.h));
    const double c0 = v[4] * v[8] - v[5] * v[7], c1 = v[5] * v[6] - v[3] * v[8], c2 = v[3] * v[7] - v[4] * v[6];
    const double det = v[0] * c0 + v[1] * c1 + v[2] * c2;
    const double inv[9] = {c0, v[2] * v[7] - v[1] * v[8], v[1] * v[5] - v[2] * v[4],
                           c1, v[0] * v[8] - v[2] * v[6], v[2] * v[3] - v[0] * v[5],
                           c2, v[1] * v[6] - v[0] * v[7], v[0] * v[4] - v[1] * v[3]};
    for (int k = 0; k < 9; ++k) x.inv[k] = inv[k] / det;
    return x;
}

__global__ void pair_kernel(const float* __restrict__ pos, int n, double eps, double rc2, bool periodic, Box box, void* forces,
                            int stride, double* __restrict__ terms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double f[3] = {0, 0, 0}, t[kTerms] = {0};
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
        if (periodic) {
            double s[3];
            for (int a = 0; a < 3; ++a) s[a] = d[0] * box.inv[a] + d[1] * box.inv[3 + a] + d[2] * box.inv[6 + a];
            for (int a = 0; a < 3; ++a) s[a] -= rint(s[a]);
            for (int k = 0; k < 3; ++k) d[k] = s[0] * box.h[k] + s[1] * box.h[3 + k] + s[2] * box.h[6 + k];
        }
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!(r2 < rc2)) continue;
        const double u = 1.0 - r2 / rc2, c = -6.0 * eps / rc2 * u * u;
        t[0] += 0.5 * eps * u * u * u;
        for (int k = 0; k < 3; ++k) f[k] += c * d[k];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) t[1 + 3 * a + b] += 0.5 * d[a] * c * d[b];
    }
    for (int k = 0; k < 3; ++k) {
#if PROBE_FORMAT == 0
        static_cast<float*>(forces)[3 * i + k] = (float) f[k];
#elif PROBE_FORMAT == 1
        static_cast<double*>(forces)[3 * i + k] = f[k];
#else
        atomicAdd(&static_cast<unsigned long long*>(forces)[i + k * (long long) stride],
                  (unsigned long long) (long long) (f[k] * 4294967296.0));
#endif
    }
    for (int k = 0; k < kTerms; ++k) terms[kTerms * i + k] = t[k];
}

__global__ void finish_kernel(const double* __restrict__ terms, int n, bool periodic, Box box, double* energy, double* virial,
                              double* atom_energies) {
    double t[kTerms] = {0};
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < kTerms; ++k) t[k] += terms[kTerms * i + k];
        if (atom_energies) atom_energies[i] = terms[kTerms * i];
    }
    *energy = t[0];
    if (virial)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double v = 0.0;
                if (periodic)
                    for (int c = 0; c < 3; ++c) v += box.inv[3 * c + a] * t[1 + 3 * c + b];
                virial[3 * a + b] = v;
            }
}

thread_local std::string create_error;

struct Probe {
    int n = 0, stride = 0;
    bool periodic = false;
    double eps = 0, rc = 0;
    long fail_at = 0, enqueues = 0;
    double* terms = nullptr;
    const float* pos = nullptr;
    void* forces = nullptr;
    double *energy = nullptr, *virial = nullptr, *atom_energies = nullptr;
    const double* box = nullptr;
    std::string last_error;
};

Probe* st(const molink_module* m) { return reinterpret_cast<Probe*>(const_cast<molink_module*>(m)); }

const char* value(const std::string& s, const char* key, size_t from = 0) {
    size_t p = s.find(std::string("\"") + key + "\"", from);
    if (p == std::string::npos || (p = s.find(':', p)) == std::string::npos) return nullptr;
    ++p;
    while (p < s.size() && s[p] == ' ') ++p;
    return s.c_str() + p;
}

const char* kForceBuffer = PROBE_FORMAT == 0 ? "forces" : PROBE_FORMAT == 1 ? "forces_f64" : "forces_fixed64";

}  // namespace

extern "C" {

const char* molink_module_capabilities(const molink_module*) {
#if PROBE_FORMAT == 0
#define FMT "float32"
#elif PROBE_FORMAT == 1
#define FMT "float64"
#else
#define FMT "int64_fixed_2p32"
#endif
#if PROBE_TRICLINIC
#define TRI "true"
#else
#define TRI "false"
#endif
    return "{\"abi_minor\": 1, \"force_formats\": [\"" FMT "\"], \"outputs\": [\"energy\", \"virial\", \"atom_energies\"], "
           "\"triclinic\": " TRI ", \"cuda_graph_safe\": false, \"multi_context_safe\": true}";
}

const char* molink_module_create_error(void) { return create_error.empty() ? nullptr : create_error.c_str(); }

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    create_error.clear();
    if (!desc || !out || desc->abi_version != MOLINK_ABI_VERSION) return MOLINK_ERR_INVALID_ARG;
    const std::string js(desc->manifest_json, desc->manifest_len);
    const size_t pc = js.find("\"config\"");
    const char *n = value(js, "n_atoms"), *per = value(js, "periodic"), *fb = value(js, "force_buffer"),
               *eps = value(js, "eps", pc), *rc = value(js, "rc", pc), *fail = value(js, "fail_at", pc);
    if (!n || !per || !eps || !rc) {
        create_error = "config needs eps and rc";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (!fb || std::string(fb).compare(0, std::strlen(kForceBuffer) + 2, std::string("\"") + kForceBuffer + "\"") != 0) {
        create_error = std::string("create JSON must have force_buffer = ") + kForceBuffer;
        return MOLINK_ERR_INVALID_ARG;
    }
    Probe p;
    p.n = std::atoi(n);
    p.periodic = !std::strncmp(per, "true", 4);
    p.eps = std::atof(eps);
    p.rc = std::atof(rc);
    p.fail_at = fail ? std::atol(fail) : 0;
    if (PROBE_FORMAT == 2) {
        const char* s = value(js, "force_stride");
        p.stride = s ? std::atoi(s) : 0;
        if (p.stride < p.n) {
            create_error = "force_stride missing or smaller than n_atoms";
            return MOLINK_ERR_INVALID_ARG;
        }
    }
    if (cudaMalloc(&p.terms, (size_t) p.n * kTerms * sizeof(double)) != cudaSuccess) return MOLINK_ERR_OOM;
    *out = reinterpret_cast<molink_module*>(new Probe(p));
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    if (st(m)) cudaFree(st(m)->terms);
    delete st(m);
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) { return "{\"name\": \"abi_v1_probe\"}"; }

molink_status molink_module_select_variant(molink_module*, const char* v) {
    return v && !std::strcmp(v, "native_cuda") ? MOLINK_OK : MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    Probe* s = st(m);
    s->pos = nullptr;
    s->forces = nullptr;
    s->energy = s->virial = s->atom_energies = nullptr;
    s->box = nullptr;
    const size_t fbytes = PROBE_FORMAT == 2 ? 24 * (size_t) s->stride : 3 * (size_t) s->n * (PROBE_FORMAT == 1 ? 8 : 4);
    for (size_t k = 0; k < map->n_slots; ++k) {
        const molink_buffer_slot& b = map->slots[k];
        if (!std::strcmp(b.name, "positions")) s->pos = (const float*) b.ptr;
        else if (!std::strcmp(b.name, kForceBuffer) && b.nbytes == fbytes) s->forces = b.ptr;
        else if (!std::strcmp(b.name, "energy")) s->energy = (double*) b.ptr;
        else if (!std::strcmp(b.name, "virial") && b.nbytes == 72) s->virial = (double*) b.ptr;
        else if (!std::strcmp(b.name, "atom_energies") && b.nbytes == 8 * (size_t) s->n) s->atom_energies = (double*) b.ptr;
        else if (!std::strcmp(b.name, "box")) s->box = (const double*) b.ptr;
    }
    if (!s->pos || !s->forces || !s->energy || (s->periodic && !s->box)) {
        s->last_error = std::string("need positions, ") + kForceBuffer + ", energy and box (periodic)";
        return MOLINK_ERR_INVALID_ARG;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t, molink_event*) {
    Probe* s = st(m);
    if (!s || !s->pos) return MOLINK_ERR_INVALID_ARG;
    const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const Box box = make_box(s->periodic ? s->box : eye);
    const cudaStream_t q = (cudaStream_t) stream;
    pair_kernel<<<(s->n + kThreads - 1) / kThreads, kThreads, 0, q>>>(s->pos, s->n, s->eps, s->rc * s->rc, s->periodic, box,
                                                                       s->forces, s->stride, s->terms);
    finish_kernel<<<1, 1, 0, q>>>(s->terms, s->n, s->periodic, box, s->energy, s->virial, s->atom_energies);
    if (cudaGetLastError() != cudaSuccess) {
        s->last_error = "kernel launch failed";
        return MOLINK_ERR_DEVICE;
    }
    ++s->enqueues;
    return MOLINK_OK;
}

molink_status molink_module_check_status(molink_module* m, char* msg, size_t cap) {
    const Probe* s = st(m);
    if (s->fail_at > 0 && s->enqueues >= s->fail_at) {
        if (msg && cap) std::snprintf(msg, cap, "injected failure at enqueue %ld", s->fail_at);
        return MOLINK_ERR_CONTRACT;
    }
    return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) { return MOLINK_ERR_UNSUPPORTED; }
molink_status molink_report_free(molink_report*) { return MOLINK_OK; }
const char* molink_module_last_error(const molink_module* m) { return st(m) ? st(m)->last_error.c_str() : "null module"; }

}  // extern "C"
