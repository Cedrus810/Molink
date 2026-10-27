/*
 * molink/abi.h — MOLINK Module C ABI v0.1 (PROPOSAL, ADR-001 pending)
 *
 * Rules (ARCH §4/§5):
 *  - C ABI boundary only; C++ SDK wrapper comes on top. No OpenMM / Torch
 *    types may appear in this header.
 *  - Buffer pointers passed via enqueue() are valid ONLY for the duration of
 *    that call (rule B1); modules must not cache them.
 *  - A module that cannot honour its declared side-effect contract must fail
 *    the call; the runtime demotes it to opaque on the next build.
 *
 * STATUS: skeleton, not yet compiled against a live runtime.
 */

#ifndef MOLINK_ABI_H
#define MOLINK_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOLINK_ABI_VERSION 0x00010000u /* 0.1.0 */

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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MOLINK_ABI_H */
