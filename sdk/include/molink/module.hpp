/*
 * molink/module.hpp — header-only C++ helper over molink/abi.h for CUDA force modules (2026-12-23; docs/SDK_MODULE_GUIDE.md).
 * It writes every exported C symbol, so a module is one class:
 *
 *   struct MyForce : molink::Module {
 *       static molink::Capabilities capabilities();              // what it can write; static: asked before any instance exists
 *       explicit MyForce(const molink::Create& c);               // read c.config; throw std::runtime_error to refuse
 *       void enqueue(cudaStream_t s, const molink::Buffers& b);  // launch kernels on s only; do not wait on the host
 *       std::string check() override;                            // optional: asynchronous errors ("" = fine)
 *       std::string buffer_contract(const std::string&) override; // optional: shared buffers (docs/MODULE_DATAFLOW_DESIGN.md §9)
 *   };
 *   MOLINK_MODULE(MyForce)                                       // once, at file scope
 *
 * Exceptions never cross the C boundary: they become a status plus molink_module_create_error / molink_module_last_error.
 * Include it in exactly one source file of the library.
 */
#ifndef MOLINK_MODULE_HPP
#define MOLINK_MODULE_HPP

#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace molink {

/* ---- JSON (what the runtime passes to create) ---- */
class Json {
public:
    enum Type { Null, Bool, Number, String, Array, Object };

    static Json parse(const std::string& text) {
        const char *p = text.c_str(), *end = p + text.size();
        Json v = value(p, end, 0);
        space(p, end);
        if (p != end) throw std::runtime_error("JSON: text after the value");
        return v;
    }
    Type type() const { return t; }
    bool has(const std::string& key) const { return t == Object && o.count(key); }
    const Json& operator[](const std::string& key) const {
        if (!has(key)) throw std::runtime_error("config: \"" + key + "\" is required");
        return o.at(key);
    }
    const Json& operator[](size_t i) const {
        if (t != Array || i >= a.size()) throw std::runtime_error("config: list index " + std::to_string(i) + " out of range");
        return a[i];
    }
    size_t size() const { return t == Array ? a.size() : t == Object ? o.size() : 0; }
    std::vector<std::string> keys() const {
        std::vector<std::string> k;
        for (const auto& e : o) k.push_back(e.first);
        return k;
    }
    double number() const { need(Number, "a number"); return d; }
    bool boolean() const { need(Bool, "true or false"); return d != 0; }
    const std::string& str() const { need(String, "a string"); return s; }
    const std::vector<Json>& list() const { need(Array, "a list"); return a; }
    int integer() const {
        need(Number, "an integer");
        if (d != std::floor(d) || std::fabs(d) > 2147483647.0) throw std::runtime_error("config: expected an integer");
        return (int) d;
    }

private:
    Type t = Null;
    double d = 0;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;

    void need(Type want, const char* what) const {
        if (t != want) throw std::runtime_error(std::string("config: expected ") + what);
    }
    static void space(const char*& p, const char* e) { while (p < e && std::strchr(" \t\r\n", *p) && *p) ++p; }
    static void expect(const char*& p, const char* e, const char* word) {
        const size_t n = std::strlen(word);
        if ((size_t) (e - p) < n || std::strncmp(p, word, n)) throw std::runtime_error("JSON: malformed value");
        p += n;
    }
    static unsigned hex4(const char*& p, const char* e) {  // p at 'u' -> at the last digit
        if (e - p < 5) throw std::runtime_error("JSON: malformed \\u escape");
        const std::string h(p + 1, 4);
        char* stop = nullptr;
        const unsigned long v = std::strtoul(h.c_str(), &stop, 16);
        if (stop != h.c_str() + 4) throw std::runtime_error("JSON: malformed \\u escape");
        p += 4;
        return (unsigned) v;
    }
    static std::string text(const char*& p, const char* e) {
        std::string out;
        for (expect(p, e, "\""); p < e && *p != '"'; ++p) {
            if (*p != '\\') { out += *p; continue; }
            if (++p >= e) break;
            switch (*p) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    unsigned c = hex4(p, e);
                    if (c >= 0xD800 && c < 0xDC00 && e - p > 2 && p[1] == '\\' && p[2] == 'u') {  // surrogate pair
                        p += 2;
                        c = 0x10000 + ((c - 0xD800) << 10) + (hex4(p, e) - 0xDC00);
                    }
                    if (c < 0x80) out += (char) c;
                    else if (c < 0x800) { out += (char) (0xC0 | c >> 6); out += (char) (0x80 | (c & 63)); }
                    else if (c < 0x10000) { out += (char) (0xE0 | c >> 12); out += (char) (0x80 | (c >> 6 & 63)); out += (char) (0x80 | (c & 63)); }
                    else { out += (char) (0xF0 | c >> 18); out += (char) (0x80 | (c >> 12 & 63)); out += (char) (0x80 | (c >> 6 & 63)); out += (char) (0x80 | (c & 63)); }
                    break;
                }
                default: out += *p;
            }
        }
        expect(p, e, "\"");
        return out;
    }
    static Json value(const char*& p, const char* e, int depth) {
        if (depth > 64) throw std::runtime_error("JSON: nested too deeply");
        Json v;
        space(p, e);
        if (p >= e) throw std::runtime_error("JSON: unexpected end");
        if (*p == '{' || *p == '[') {
            const bool obj = *p == '{';
            const char close = obj ? '}' : ']';
            v.t = obj ? Object : Array;
            ++p;
            space(p, e);
            if (p < e && *p == close) { ++p; return v; }
            for (;;) {
                if (obj) {
                    space(p, e);
                    const std::string k = text(p, e);
                    space(p, e);
                    expect(p, e, ":");
                    v.o[k] = value(p, e, depth + 1);
                } else {
                    v.a.push_back(value(p, e, depth + 1));
                }
                space(p, e);
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == close) { ++p; return v; }
                throw std::runtime_error("JSON: expected , or the end of the list / object");
            }
        }
        if (*p == '"') { v.t = String; v.s = text(p, e); return v; }
        if (*p == 't') { expect(p, e, "true"); v.t = Bool; v.d = 1; return v; }
        if (*p == 'f') { expect(p, e, "false"); v.t = Bool; return v; }
        if (*p == 'n') { expect(p, e, "null"); return v; }
        char* stop = nullptr;
        v.d = std::strtod(p, &stop);
        if (stop == p || !std::isfinite(v.d)) throw std::runtime_error("JSON: malformed value");
        v.t = Number;
        p = stop;
        return v;
    }
};

/* ---- box: rows of h are the box vectors a, b, c (nm) ---- */
struct Box {
    double h[9], inv[9];
    bool periodic;

    static Box make(const double* v, bool periodic) {
        Box x{};
        x.periodic = periodic;
        const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (!periodic) v = eye;
        const double c0 = v[4] * v[8] - v[5] * v[7], c1 = v[5] * v[6] - v[3] * v[8], c2 = v[3] * v[7] - v[4] * v[6];
        const double det = v[0] * c0 + v[1] * c1 + v[2] * c2;
        const double inv[9] = {c0, v[2] * v[7] - v[1] * v[8], v[1] * v[5] - v[2] * v[4], c1, v[0] * v[8] - v[2] * v[6],
                               v[2] * v[3] - v[0] * v[5], c2, v[1] * v[6] - v[0] * v[7], v[0] * v[4] - v[1] * v[3]};
        for (int k = 0; k < 9; ++k) { x.h[k] = v[k]; x.inv[k] = inv[k] / det; }
        return x;
    }
    /* d -> image with fractional coordinates in [-1/2, 1/2] (the nearest one whenever that is closer than half the smallest
     * box width; positions are not wrapped). s receives the fractional coordinates of the result (d = s h). */
    __host__ __device__ void image(double* d, double* s) const {
        for (int a = 0; a < 3; ++a) s[a] = 0;
        if (!periodic) return;
        for (int a = 0; a < 3; ++a) s[a] = d[0] * inv[a] + d[1] * inv[3 + a] + d[2] * inv[6 + a];
        for (int a = 0; a < 3; ++a) s[a] -= rint(s[a]);
        for (int k = 0; k < 3; ++k) d[k] = s[0] * h[k] + s[1] * h[3 + k] + s[2] * h[6 + k];
    }
};

/* ---- what create gets ---- */
struct Create {
    int n_atoms = 0;
    bool periodic = false;
    int force_stride = 0;               // "forces_fixed64" only
    std::vector<std::string> globals;   // names, in the order of Buffers::globals
    std::vector<std::string> per_particle;
    Json config, all;                   // all: the whole create JSON

    /* a config value as an atom index in [0, n_atoms) */
    int atom(const Json& v) const {
        const int i = v.integer();
        if (i < 0 || i >= n_atoms) throw std::runtime_error("config: atom " + std::to_string(i) + " is outside [0, " + std::to_string(n_atoms) + ")");
        return i;
    }
};

/* ---- buffers of one evaluation; pointers are valid during enqueue() only ---- */
struct Buffers {
    const float* positions = nullptr;        // device, float32[3N], system order, not wrapped (nm)
    float* forces = nullptr;                 // exactly one of the three is bound (Capabilities::force_format):
    double* forces_f64 = nullptr;            //   float32 / float64 [3N]: write every entry, the runtime does not clear them
    unsigned long long* forces_fixed64 = nullptr;  // value * 2^32, three planes of force_stride; cleared by the runtime, add atomically
    double* energy = nullptr;                // device, float64[1]: overwrite
    double* virial = nullptr;                // device, float64[9], dE/dh; nullptr = not asked for
    double* atom_energies = nullptr;         // device, float64[N]; nullptr = not asked for
    double* parameter_derivatives = nullptr; // device, float64[G], dE/dglobals; nullptr = not asked for
    const double* globals = nullptr;         // host: pass by value to kernels
    const double* particle_params = nullptr; // device, float64[N P]
    const double* tables = nullptr;          // device
    Box box{};                               // host copy: pass by value to kernels
    std::map<std::string, molink_buffer_slot> slots;  // everything bound, by name (shared buffers)

    /* a shared buffer declared in the module graph */
    template <class T> T* shared(const std::string& name, size_t count) const {
        auto it = slots.find(name);
        if (it == slots.end()) throw std::runtime_error("shared buffer \"" + name + "\" is not bound");
        if (it->second.nbytes < count * sizeof(T)) throw std::runtime_error("shared buffer \"" + name + "\" is too small");
        return static_cast<T*>(it->second.ptr);
    }
};

struct Capabilities {
    std::string force_format = "float32";    // "float32", "float64" or "int64_fixed_2p32"
    bool virial = false, atom_energies = false, parameter_derivatives = false;
    bool triclinic = false;                  // false: the runtime refuses non-rectangular boxes

    std::string json() const {
        return "{\"abi_minor\": " + std::to_string(MOLINK_ABI_MINOR) + ", \"force_formats\": [\"" + force_format + "\"], \"outputs\": [\"energy\"" +
               (virial ? ", \"virial\"" : "") + (atom_energies ? ", \"atom_energies\"" : "") +
               (parameter_derivatives ? ", \"parameter_derivatives\"" : "") + "], \"triclinic\": " + (triclinic ? "true" : "false") + "}";
    }
};

struct Module {
    virtual ~Module() = default;
    virtual void enqueue(cudaStream_t stream, const Buffers& b) = 0;
    virtual std::string check() { return ""; }
    virtual std::string buffer_contract(const std::string&) { return ""; }
    /* internal state that must survive a restart or a replacement (abi.h, minor 3). Empty format = none. load_state throws to refuse a format. */
    virtual std::string state_format() const { return ""; }
    virtual std::string save_state() { return ""; }
    virtual void load_state(const std::string& format, const std::string&) { throw std::runtime_error("unknown state format " + format); }
};

/* throw when a CUDA call failed */
inline void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

/* host vector -> device array owned by the module */
template <class T> class DeviceArray {
public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { if (p) cudaFree(p); }
    void allocate(size_t count) {
        if (p) { cudaFree(p); p = nullptr; }
        n = count;
        if (n) cuda(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    }
    void upload(const std::vector<T>& v) {
        allocate(v.size());
        if (n) cuda(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    }
    T* data() const { return p; }
    size_t size() const { return n; }

private:
    T* p = nullptr;
    size_t n = 0;
};

#ifdef __CUDACC__
/* add v (kJ/mol/nm) to component k of atom i in a "forces_fixed64" buffer */
__device__ inline void add_fixed(unsigned long long* f, int stride, int i, int k, double v) {
    atomicAdd(&f[i + (long long) k * stride], (unsigned long long) (long long) (v * 4294967296.0));
}
#endif

namespace detail {
struct Holder {
    Module* module = nullptr;
    Create create;
    Buffers buffers;
    std::string error, contract, state_format, saved;
    ~Holder() { delete module; }
};
inline Holder* get(const molink_module* m) { return reinterpret_cast<Holder*>(const_cast<molink_module*>(m)); }
inline std::string& create_error() { static thread_local std::string e; return e; }

inline Create read_create(const molink_manifest_desc* d) {
    Create c;
    c.all = Json::parse(std::string(d->manifest_json, d->manifest_len));
    c.n_atoms = c.all["n_atoms"].integer();
    c.periodic = c.all["periodic"].boolean();
    if (c.all.has("force_stride")) c.force_stride = c.all["force_stride"].integer();
    if (c.all.has("globals")) for (const Json& v : c.all["globals"].list()) c.globals.push_back(v.str());
    if (c.all.has("per_particle")) for (const Json& v : c.all["per_particle"].list()) c.per_particle.push_back(v.str());
    if (c.all.has("config")) c.config = c.all["config"];
    return c;
}

inline void bind(Holder& h, const molink_buffer_map* map, const std::string& format) {
    Buffers b;
    const double* box = nullptr;
    for (size_t k = 0; k < map->n_slots; ++k) b.slots[map->slots[k].name] = map->slots[k];
    auto take = [&](const char* name, size_t bytes) -> void* {
        auto it = b.slots.find(name);
        if (it == b.slots.end()) return nullptr;
        if (it->second.nbytes < bytes) throw std::runtime_error(std::string("buffer ") + name + " is smaller than expected");
        return it->second.ptr;
    };
    const size_t n = h.create.n_atoms;
    b.positions = (const float*) take("positions", 12 * n);
    if (format == "float64") b.forces_f64 = (double*) take("forces_f64", 24 * n);
    else if (format == "int64_fixed_2p32") b.forces_fixed64 = (unsigned long long*) take("forces_fixed64", 24 * (size_t) h.create.force_stride);
    else b.forces = (float*) take("forces", 12 * n);
    b.energy = (double*) take("energy", 8);
    b.virial = (double*) take("virial", 72);
    b.atom_energies = (double*) take("atom_energies", 8 * n);
    b.parameter_derivatives = (double*) take("parameter_derivatives", 8 * h.create.globals.size());
    b.globals = (const double*) take("globals", 8 * h.create.globals.size());
    b.particle_params = (const double*) take("particle_params", 8 * n * h.create.per_particle.size());
    b.tables = (const double*) take("tables", 0);
    box = (const double*) take("box", 72);
    if (!b.positions) throw std::runtime_error("buffer positions is missing");
    if (h.create.periodic && !box) throw std::runtime_error("buffer box is missing");
    if (!h.create.globals.empty() && !b.globals) throw std::runtime_error("buffer globals is missing");
    b.box = Box::make(box, h.create.periodic);
    h.buffers = std::move(b);
}
}  // namespace detail
}  // namespace molink

#define MOLINK_MODULE(CLASS)                                                                                                       \
    extern "C" {                                                                                                                   \
    const char* molink_module_capabilities(const molink_module*) {                                                                 \
        static const std::string j = CLASS::capabilities().json();                                                                 \
        return j.c_str();                                                                                                          \
    }                                                                                                                              \
    const char* molink_module_create_error(void) {                                                                                 \
        return molink::detail::create_error().empty() ? nullptr : molink::detail::create_error().c_str();                          \
    }                                                                                                                              \
    molink_status molink_module_create(const molink_manifest_desc* d, molink_module** out) {                                       \
        molink::detail::create_error().clear();                                                                                    \
        if (!d || !out || d->abi_version != MOLINK_ABI_VERSION) return MOLINK_ERR_INVALID_ARG;                                     \
        molink::detail::Holder* h = nullptr;                                                                                       \
        try {                                                                                                                      \
            h = new molink::detail::Holder;                                                                                        \
            h->create = molink::detail::read_create(d);                                                                            \
            h->module = new CLASS(h->create);                                                                                      \
        } catch (const std::exception& e) {                                                                                        \
            molink::detail::create_error() = e.what();                                                                             \
            delete h;                                                                                                              \
            return MOLINK_ERR_INVALID_ARG;                                                                                         \
        }                                                                                                                          \
        *out = reinterpret_cast<molink_module*>(h);                                                                                \
        return MOLINK_OK;                                                                                                          \
    }                                                                                                                              \
    molink_status molink_module_destroy(molink_module* m) { delete molink::detail::get(m); return MOLINK_OK; }                     \
    const char* molink_module_describe(const molink_module*) { return "{\"name\": \"" #CLASS "\"}"; }                              \
    molink_status molink_module_select_variant(molink_module*, const char* v) {                                                    \
        return v && !std::strcmp(v, "native_cuda") ? MOLINK_OK : MOLINK_ERR_UNSUPPORTED;                                           \
    }                                                                                                                              \
    molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {                                     \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        try { molink::detail::bind(*h, map, CLASS::capabilities().force_format); }                                                 \
        catch (const std::exception& e) { h->error = e.what(); return MOLINK_ERR_INVALID_ARG; }                                    \
        return MOLINK_OK;                                                                                                          \
    }                                                                                                                              \
    molink_status molink_module_enqueue(molink_module* m, molink_stream s, const molink_event*, size_t, molink_event*) {           \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        try {                                                                                                                      \
            h->module->enqueue((cudaStream_t) s, h->buffers);                                                                      \
            molink::cuda(cudaGetLastError(), "enqueue");                                                                           \
        } catch (const std::exception& e) { h->error = e.what(); return MOLINK_ERR_DEVICE; }                                       \
        return MOLINK_OK;                                                                                                          \
    }                                                                                                                              \
    molink_status molink_module_check_status(molink_module* m, char* msg, size_t cap) {                                            \
        std::string e;                                                                                                             \
        try { e = molink::detail::get(m)->module->check(); } catch (const std::exception& x) { e = x.what(); }                     \
        if (e.empty()) return MOLINK_OK;                                                                                           \
        if (msg && cap) std::snprintf(msg, cap, "%s", e.c_str());                                                                  \
        return MOLINK_ERR_CONTRACT;                                                                                                \
    }                                                                                                                              \
    const char* molink_module_buffer_contract(const molink_module* m, const char* name) {                                          \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        try { h->contract = h->module->buffer_contract(name); } catch (const std::exception&) { return nullptr; }                  \
        return h->contract.empty() ? nullptr : h->contract.c_str();                                                                \
    }                                                                                                                              \
    const char* molink_module_state_format(const molink_module* m) {                                                               \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        h->state_format = h->module->state_format();                                                                               \
        return h->state_format.empty() ? nullptr : h->state_format.c_str();                                                        \
    }                                                                                                                              \
    molink_status molink_module_save_state(molink_module* m, void* buf, size_t* n) {                                               \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        if (!n) return MOLINK_ERR_INVALID_ARG;                                                                                     \
        try { if (!buf) h->saved = h->module->save_state(); }                                                                      \
        catch (const std::exception& e) { h->error = e.what(); return MOLINK_ERR_INTERNAL; }                                       \
        if (buf) {                                                                                                                 \
            if (*n < h->saved.size()) { h->error = "state buffer is too small"; return MOLINK_ERR_INVALID_ARG; }                   \
            std::memcpy(buf, h->saved.data(), h->saved.size());                                                                    \
        }                                                                                                                          \
        *n = h->saved.size();                                                                                                      \
        return MOLINK_OK;                                                                                                          \
    }                                                                                                                              \
    molink_status molink_module_load_state(molink_module* m, const char* format, const void* buf, size_t n) {                      \
        molink::detail::Holder* h = molink::detail::get(m);                                                                        \
        try { h->module->load_state(format ? format : "", std::string((const char*) buf, n)); }                                    \
        catch (const std::exception& e) { h->error = e.what(); return MOLINK_ERR_CONTRACT; }                                       \
        return MOLINK_OK;                                                                                                          \
    }                                                                                                                              \
    molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) { return MOLINK_ERR_UNSUPPORTED; } \
    molink_status molink_report_free(molink_report*) { return MOLINK_OK; }                                                         \
    const char* molink_module_last_error(const molink_module* m) { return m ? molink::detail::get(m)->error.c_str() : "null module"; } \
    }

#endif /* MOLINK_MODULE_HPP */
