#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_ARRAYS 14

static const char *array_names[MAX_ARRAYS] = {
    "batch_sizes",
    "buffer_batch_dim",
    "buffer_num_segments",
    "buffer_segments_dim",
    "index_configuration",
    "index_extent",
    "buffer_dtype",
    "operation_num_operands",
    "operation_buffers",
    "operation_num_paths",
    "operation_start_indices",
    "operation_start_coeffs",
    "path_indices",
    "path_coefficients",
};

typedef struct {
    int64_t *values;
    int64_t length;
} Array;

typedef struct {
    char *name;
    int64_t scalars[5];
    Array arrays[MAX_ARRAYS];
    int64_t tail;
    int64_t handle_at_export;
} Plan;

typedef struct {
    char **preload;
    size_t preload_count;
    char *ops_jax;
    Plan *plans;
    size_t plan_count;
} Record;

typedef int64_t (*compile_uniform_1d_fn)(
    const char *name,
    int64_t math_dtype,
    int64_t operand_extent,
    int64_t num_inputs,
    int64_t num_outputs,
    int64_t num_indices,
    int64_t *batch_sizes, int64_t batch_sizes_len,
    int64_t *buffer_batch_dim, int64_t buffer_batch_dim_len,
    int64_t *buffer_num_segments, int64_t buffer_num_segments_len,
    int64_t *buffer_segments_dim, int64_t buffer_segments_dim_len,
    int64_t *index_configuration, int64_t index_configuration_len,
    int64_t *index_extent, int64_t index_extent_len,
    int64_t *buffer_dtype, int64_t buffer_dtype_len,
    int64_t *operation_num_operands, int64_t operation_num_operands_len,
    int64_t *operation_buffers, int64_t operation_buffers_len,
    int64_t *operation_num_paths, int64_t operation_num_paths_len,
    int64_t *operation_start_indices, int64_t operation_start_indices_len,
    int64_t *operation_start_coeffs, int64_t operation_start_coeffs_len,
    int64_t *path_indices, int64_t path_indices_len,
    int64_t *path_coefficients, int64_t path_coefficients_len,
    int64_t tail);

static void die(const char *message) {
    fprintf(stderr, "cueq_replay: %s\n", message);
    exit(1);
}

static void *xmalloc(size_t size) {
    void *ptr = malloc(size ? size : 1);
    if (!ptr) die("out of memory");
    return ptr;
}

static char *xstrdup(const char *text) {
    char *copy = strdup(text);
    if (!copy) die("out of memory");
    return copy;
}

static int array_index(const char *name) {
    for (int i = 0; i < MAX_ARRAYS; ++i) {
        if (strcmp(name, array_names[i]) == 0) return i;
    }
    return -1;
}

static void read_record(const char *path, Record *record) {
    FILE *file = fopen(path, "r");
    if (!file) {
        fprintf(stderr, "cueq_replay: cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char *line = NULL;
    size_t line_capacity = 0;
    Plan *current = NULL;
    int seen_header = 0;
    while (getline(&line, &line_capacity, file) >= 0) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') continue;
        if (!seen_header) {
            if (strcmp(line, "CUEQ_B2_0 1") != 0) die("bad record header");
            seen_header = 1;
            continue;
        }
        if (strncmp(line, "PRELOAD ", 8) == 0) {
            record->preload = realloc(record->preload, (record->preload_count + 1) * sizeof(char *));
            if (!record->preload) die("out of memory");
            record->preload[record->preload_count++] = xstrdup(line + 8);
            continue;
        }
        if (strncmp(line, "OPS_JAX ", 8) == 0) {
            free(record->ops_jax);
            record->ops_jax = xstrdup(line + 8);
            continue;
        }
        if (strncmp(line, "PLAN ", 5) == 0) {
            record->plans = realloc(record->plans, (record->plan_count + 1) * sizeof(Plan));
            if (!record->plans) die("out of memory");
            current = &record->plans[record->plan_count++];
            memset(current, 0, sizeof(*current));
            char name[512];
            int arrays = 0;
            int matched = sscanf(
                line + 5,
                "%511s %" SCNd64 " %" SCNd64 " %" SCNd64 " %" SCNd64 " %" SCNd64
                " %" SCNd64 " %" SCNd64 " %d",
                name,
                &current->scalars[0],
                &current->scalars[1],
                &current->scalars[2],
                &current->scalars[3],
                &current->scalars[4],
                &current->tail,
                &current->handle_at_export,
                &arrays
            );
            if (matched != 9 || arrays != MAX_ARRAYS) die("malformed PLAN line");
            current->name = xstrdup(name);
            continue;
        }
        if (strncmp(line, "ARRAY ", 6) == 0) {
            if (!current) die("ARRAY before PLAN");
            char name[128];
            long long length = -1;
            char *values_text = NULL;
            int matched = sscanf(line + 6, "%127s %lld %m[^\n]", name, &length, &values_text);
            int index = array_index(name);
            if (matched < 2 || index < 0 || length < 0) die("malformed ARRAY line");
            if (current->arrays[index].values) die("duplicate ARRAY");
            current->arrays[index].length = (int64_t)length;
            current->arrays[index].values = xmalloc((size_t)length * sizeof(int64_t));
            char *save = NULL;
            char *token = strtok_r(values_text ? values_text : (char *)"", " ", &save);
            int64_t count = 0;
            while (token) {
                if (count >= length) die("too many ARRAY values");
                errno = 0;
                char *end = NULL;
                current->arrays[index].values[count++] = strtoll(token, &end, 10);
                if (errno || !end || *end) die("invalid ARRAY integer");
                token = strtok_r(NULL, " ", &save);
            }
            if (count != length) die("wrong ARRAY value count");
            free(values_text);
            continue;
        }
        if (strcmp(line, "END_PLAN") == 0) {
            current = NULL;
            continue;
        }
        fprintf(stderr, "cueq_replay: unknown line: %s\n", line);
        die("malformed record");
    }
    free(line);
    fclose(file);
    if (!seen_header || !record->ops_jax || record->plan_count == 0) die("incomplete record");
}

static void validate_record(const Record *record) {
    for (size_t p = 0; p < record->plan_count; ++p) {
        for (int i = 0; i < MAX_ARRAYS; ++i) {
            if (!record->plans[p].arrays[i].values && record->plans[p].arrays[i].length != 0) {
                fprintf(stderr, "cueq_replay: plan %zu missing array %s\n", p, array_names[i]);
                exit(1);
            }
        }
    }
}

static void *load_library(const char *path) {
    void *handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        fprintf(stderr, "cueq_replay: dlopen %s failed: %s\n", path, dlerror());
        exit(1);
    }
    printf("loaded %s\n", path);
    return handle;
}

static void *load_symbol(void *handle, const char *symbol) {
    dlerror();
    void *address = dlsym(handle, symbol);
    const char *error = dlerror();
    if (error || !address) {
        fprintf(stderr, "cueq_replay: dlsym %s failed: %s\n", symbol, error ? error : "null");
        exit(1);
    }
    return address;
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s plans.txt\n", argv[0]);
        return 2;
    }
    Record record = {0};
    read_record(argv[1], &record);
    validate_record(&record);
    for (size_t i = 0; i < record.preload_count; ++i) load_library(record.preload[i]);
    void *ops_jax = load_library(record.ops_jax);
    compile_uniform_1d_fn compile_uniform_1d = load_symbol(ops_jax, "compile_uniform_1d_ctypes");

    void *cuda = load_library("libcuda.so.1");
    int (*cuInit)(unsigned int) = load_symbol(cuda, "cuInit");
    int (*cuDeviceGet)(int *, int) = load_symbol(cuda, "cuDeviceGet");
    int (*cuDevicePrimaryCtxRetain)(void **, int) = load_symbol(cuda, "cuDevicePrimaryCtxRetain");
    int (*cuCtxSetCurrent)(void *) = load_symbol(cuda, "cuCtxSetCurrent");
    int device = 0;
    void *context = NULL;
    if (cuInit(0) != 0 || cuDeviceGet(&device, 0) != 0 ||
        cuDevicePrimaryCtxRetain(&context, device) != 0 || cuCtxSetCurrent(context) != 0) {
        die("failed to initialize CUDA primary context");
    }
    printf("CUDA primary context ready (device %d)\n", device);

    for (size_t i = 0; i < record.plan_count; ++i) {
        Plan *plan = &record.plans[i];
        double started = now_seconds();
        int64_t handle = compile_uniform_1d(
            plan->name,
            plan->scalars[0], plan->scalars[1], plan->scalars[2], plan->scalars[3], plan->scalars[4],
            plan->arrays[0].values, plan->arrays[0].length,
            plan->arrays[1].values, plan->arrays[1].length,
            plan->arrays[2].values, plan->arrays[2].length,
            plan->arrays[3].values, plan->arrays[3].length,
            plan->arrays[4].values, plan->arrays[4].length,
            plan->arrays[5].values, plan->arrays[5].length,
            plan->arrays[6].values, plan->arrays[6].length,
            plan->arrays[7].values, plan->arrays[7].length,
            plan->arrays[8].values, plan->arrays[8].length,
            plan->arrays[9].values, plan->arrays[9].length,
            plan->arrays[10].values, plan->arrays[10].length,
            plan->arrays[11].values, plan->arrays[11].length,
            plan->arrays[12].values, plan->arrays[12].length,
            plan->arrays[13].values, plan->arrays[13].length,
            plan->tail
        );
        double elapsed = now_seconds() - started;
        printf(
            "plan %zu name=%s handle_at_export=%" PRId64 " handle_replay=%" PRId64
            " replay_seconds=%.6f\n",
            i, plan->name, plan->handle_at_export, handle, elapsed
        );
    }
    return 0;
}
