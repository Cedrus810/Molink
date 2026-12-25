/*
 * molink/abi.h — MOLINK Module C ABI v1 (docs/DESIGN_2026-12-18_ABI_V1_CONVERGENCE.md; 2026-12-22)
 *
 * Rules (ARCH §4/§5):
 *  - C ABI boundary only; C++ SDK wrapper comes on top. No OpenMM / Torch
 *    types may appear in this header.
 *  - Buffer pointers passed via enqueue() are valid ONLY for the duration of
 *    that call (rule B1); modules must not cache them.
 *  - A module that cannot honour its declared side-effect contract must fail
 *    the call; the runtime demotes it to opaque on the next build.
 *
 * Versioning: MOLINK_ABI_VERSION is what the runtime passes in molink_manifest_desc.abi_version and what modules compare
 * for equality; it only changes when the required symbols change incompatibly. Everything added since is an OPTIONAL symbol
 * found with dlsym (section "optional symbols" below) and reported through molink_module_capabilities ("abi_minor"), so
 * module libraries built before keep loading and behave as before.
 */

#ifndef MOLINK_ABI_H
#define MOLINK_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOLINK_ABI_VERSION 0x00010000u /* required symbols; unchanged since v0.1 */
#define MOLINK_ABI_MINOR 3             /* optional symbols of this header ("abi_minor" in the capabilities) */

typedef enum molink_status {
    MOLINK_OK = 0,
    MOLINK_ERR_INVALID_ARG = 1,
    MOLINK_ERR_UNSUPPORTED = 2,   /* e.g. variant not built for this arch */
    MOLINK_ERR_CONTRACT = 3,      /* module cannot honour its contract */
    MOLINK_ERR_DEVICE = 4,
    MOLINK_ERR_OOM = 5,
    MOLINK_ERR_INTERNAL = 6
} molink_status;

typedef enum molink_buffer_owner {
    MOLINK_OWNER_OPENMM = 0,      /* positions/box/main force buffer          */
    MOLINK_OWNER_RUNTIME = 1,     /* shared resources: neighbors, staging     */
    MOLINK_OWNER_MODULE = 2       /* module-allocated outputs                 */
} molink_buffer_owner;

typedef enum molink_access {
    MOLINK_ACCESS_READ = 1,
    MOLINK_ACCESS_WRITE = 2,
    MOLINK_ACCESS_READWRITE = 3
} molink_access;

typedef enum molink_location {
    MOLINK_LOC_DEVICE = 0,
    MOLINK_LOC_HOST = 1,
    MOLINK_LOC_EXTERNAL = 2
} molink_location;

typedef void* molink_stream;      /* opaque: CUDA stream / CPU queue handle   */
typedef void* molink_event;       /* opaque: runtime-allocated event          */

/* One bound buffer slot. `ptr` is device or host memory per `location`. */
typedef struct molink_buffer_slot {
    const char*    name;          /* must match manifest buffer name          */
    void*          ptr;
    size_t         nbytes;
    molink_location location;
    molink_access   access;
} molink_buffer_slot;

typedef struct molink_buffer_map {
    const molink_buffer_slot* slots;
    size_t                    n_slots;
} molink_buffer_map;

/* Minimal runtime-provided description of the module to instantiate. */
typedef struct molink_manifest_desc {
    const char*    manifest_json; /* serialized manifest (validated upstream) */
    size_t         manifest_len;
    const char*    variant_id;    /* selected variant, e.g. "native_cuda"     */
    uint32_t       abi_version;   /* must equal MOLINK_ABI_VERSION            */
} molink_manifest_desc;

typedef struct molink_module     molink_module;     /* opaque handle */
typedef struct molink_reference  molink_reference;  /* validation oracle  */
typedef struct molink_report     molink_report;     /* timeline/physics   */

/* ---- lifecycle ---------------------------------------------------------- */

molink_status molink_module_create(const molink_manifest_desc* desc,
                                   molink_module** out);
molink_status molink_module_destroy(molink_module* m);
const char*   molink_module_describe(const molink_module* m); /* manifest JSON */

/* ---- resources ----------------------------------------------------------- */

/* Bind buffers for the next enqueue (rule B1: not cached across calls).
 * Precondition: runtime validated the map against the manifest read/write
 * sets; a mismatch returns MOLINK_ERR_INVALID_ARG. */
molink_status molink_module_bind_buffers(molink_module* m,
                                         const molink_buffer_map* map);

/* Select/switch variant; invalidates captured graphs (ARCH §5.1). */
molink_status molink_module_select_variant(molink_module* m,
                                           const char* variant_id);

/* ---- execution -----------------------------------------------------------
 * Phase 1: single stream, synchronous.  Phase 2: stages + events.
 * `wait` events must be observed before work starts; `signal` is recorded
 * by the runtime after the call returns (host-side) or is enqueued (device).
 * time_policy == same_step: implementations MUST consume the coordinates
 * bound in this call — never state carried from a previous step. */
molink_status molink_module_enqueue(molink_module* m,
                                    molink_stream stream,
                                    const molink_event* wait, size_t n_wait,
                                    molink_event* signal /* nullable */);

/* ---- validation & diagnostics ------------------------------------------- */

/* Compare module outputs against a reference implementation (analytic or
 * FP64); fills `out` with per-quantity errors (energy, per-atom forces). */
molink_status molink_module_validate(molink_module* m,
                                     const molink_reference* ref,
                                     molink_report** out);
molink_status molink_report_free(molink_report* r);
const char*   molink_module_last_error(const molink_module* m);

/* ---- optional symbols (ABI minor 1) --------------------------------------
 * A module exports the ones it supports; the runtime looks them up with dlsym. */

/* Reason of this thread's last failed create, or NULL. */
const char* molink_module_create_error(void);

/* What the module writes into / requires of a shared buffer: a flat JSON object, or NULL
 * (docs/MODULE_DATAFLOW_DESIGN.md §9, §11). */
const char* molink_module_buffer_contract(const molink_module* m, const char* buffer_name);

/* What the module supports: a flat JSON object (strings, numbers, booleans, lists of strings).
 * Called with m == NULL before create (to choose the force buffer; must not depend on an instance) and may be called
 * with the instance afterwards. Keys, all optional:
 *   "abi_minor"           MOLINK_ABI_MINOR the module was written for
 *   "force_formats"       force buffers it can write, preferred first: "float32" (buffer "forces", float32[3N], default),
 *                         "float64" ("forces_f64", float64[3N]), "int64_fixed_2p32" ("forces_fixed64", int64, three planes
 *                         x, y, z of "force_stride" entries, value * 2^32, system order). forces / forces_f64 must be written
 *                         completely by every enqueue; forces_fixed64 is cleared by the runtime before every enqueue and the
 *                         module adds to it (atomically where threads share an atom). Exactly one of the three is bound; its
 *                         name is "force_buffer" in the create JSON.
 *   "outputs"             quantities it can write: "energy", "virial", "atom_energies". Buffer "virial": float64[9],
 *                         row-major dE/dh (rows of h = box vectors a, b, c) at fixed fractional coordinates, kJ/mol/nm
 *                         (Cauchy stress = h^T dE/dh / V). Buffer "atom_energies": float64[N], system order, kJ/mol, summing to
 *                         "energy". "parameter_derivatives" (minor 2): float64[G], dE/dg for each of the module's global
 *                         parameters at fixed positions and box, in the order of "globals", without the module weight.
 *                         Bound only when the Force asks for them; written completely by every enqueue.
 *   "triclinic"           false = wrong results in a non-rectangular box: the runtime refuses such a box
 *   "cuda_graph_safe", "multi_context_safe"   reported only (MOLINKForce.getModuleInfo) */
const char* molink_module_capabilities(const molink_module* m);

/* Errors the module only finds asynchronously (capacity overflow, device guard flags). Waits for the module's own last
 * enqueue, returns MOLINK_OK or an error with the reason in msg_buf ('\0'-terminated, at most msg_cap bytes). The runtime calls
 * it for every module of a Context before results are committed (output lines, checkpoints), in the thread that runs the
 * Context, never concurrently with enqueue. An error stays until the instance is destroyed. */
molink_status molink_module_check_status(molink_module* m, char* msg_buf, size_t msg_cap);

/* Internal state (minor 3; docs/DESIGN_2026-12-23_MODULE_LIFECYCLE.md): what an instance keeps between enqueues and needs to go
 * on after a restart, as bytes the module defines. All three symbols or none. The runtime calls them in the thread that runs the
 * Context, with no work of the module pending, and never concurrently with enqueue.
 *   state_format  a name with a version, e.g. "my_bias/2"; NULL = this instance has no state
 *   save_state    buf == NULL: put the size into *nbytes; otherwise write at most *nbytes bytes and set *nbytes to the size
 *   load_state    replace the state of m. `format` is the state_format of the instance that saved: the module takes its own and any
 *                 older or foreign one it can convert, and refuses the rest with MOLINK_ERR_CONTRACT and a reason in last_error,
 *                 leaving its state as it was */
const char*   molink_module_state_format(const molink_module* m);
molink_status molink_module_save_state(molink_module* m, void* buf, size_t* nbytes);
molink_status molink_module_load_state(molink_module* m, const char* format, const void* buf, size_t nbytes);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MOLINK_ABI_H */
