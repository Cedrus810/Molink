// DPA4（JAX 导出，PJRT 执行）作为 abi.module 模块（docs/JAX_MLP_DESIGN.md 第 3 步）。
// 与 sdk/examples/jax_probe 同一套排序做法（第 1、2 步已验收），多了邻居表与盒子：
//
// 实例配置: {"plugin": "<xla_cuda_plugin.so>", "executable": "<model.pjrt>", "meta": "<meta.json>"}
// MOLINKForce 侧: addNeighborList(<name>, 全部原子, [], d_max >= meta.rcut_nm)，只能有这一张表；
//                 System 需要一个带 cutoff 的 NonbondedForce（OpenMM 才建邻居表；参数可全为 0）。
// 缓冲区: positions / forces / energy（标准）、neighbor_pairs / neighbor_counts（邻居表）、box（周期时，host）。
//
// 每次 enqueue（全部排在 OpenMM 的 stream 上，不同步 host）:
//   1. 若上次读回的溢出标记已置位 -> 报错（候选对数超过 C，或截断内对数超过 C2；需按更大容量重新导出）。
//      用户 2026-11-19 同意这道检查（防边被悄悄丢掉、力算错；误拦代价 = 重新导出再重跑）。
//      标记读回滞后 1–2 步：报错前最后一两步的力已经用了截断的边，那几步结果作废。
//   2. neighbor_pairs 前 min(绑定容量, C) 对 -> 模块的 pairs 缓冲；neighbor_counts(起点, 对数) + 绑定容量 -> counts 缓冲；
//      周期时 box（host f64[9]）-> 模块的 box 缓冲。
//   3. event -> PJRT 外部就绪 stream -> positions 的 view；其余输入 view；forces / energy / flag 三个输出 donate 到宿主 / 模块缓冲。
//   4. 输出就绪 -> relay stream -> event -> OpenMM stream；flag 异步拷回 pinned host。
#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#include "molink/abi.h"
#include "pjrt_util.h"

namespace {

thread_local std::string g_create_error;

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

size_t key_pos(const std::string& json, const std::string& key, size_t from = 0) {
  const size_t p = json.find("\"" + key + "\"", from);
  if (p == std::string::npos) throw std::runtime_error("JSON has no \"" + key + "\"");
  return json.find(':', p) + 1;
}

std::string str_value(const std::string& json, const std::string& key, size_t from = 0) {
  size_t p = json.find('"', key_pos(json, key, from));
  const size_t e = json.find('"', p + 1);
  return json.substr(p + 1, e - p - 1);
}

double num_value(const std::string& json, const std::string& key, size_t from = 0) {
  return std::strtod(json.c_str() + key_pos(json, key, from), nullptr);
}

bool bool_value(const std::string& json, const std::string& key, size_t from = 0) {
  size_t p = key_pos(json, key, from);
  while (json[p] == ' ') p++;
  return json.compare(p, 4, "true") == 0;
}

bool debug_counts() {
  static bool v = std::getenv("MOLINK_JAX_DPA4_COUNTS") != nullptr;
  return v;
}

bool verbose() {
  static bool v = std::getenv("MOLINK_JAX_PROBE_VERBOSE") != nullptr;
  return v;
}

struct CtxGuard {
  CUcontext saved = nullptr;
  CtxGuard() { cuCtxGetCurrent(&saved); }
  ~CtxGuard() { cuCtxSetCurrent(saved); }
};

void cu(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "?"));
  }
}

}  // namespace

struct molink_module {
  pjrtu::Api A;
  PJRT_Client* client = nullptr;
  PJRT_Device* dev = nullptr;
  PJRT_LoadedExecutable* exe = nullptr;
  int n_atoms = 0, cap = 0, pair_cap = 0;
  bool periodic = false;
  CUcontext create_ctx = nullptr, primary = nullptr;
  CUdevice cudev = 0;
  CUstream ext = nullptr;
  // 模块自己的设备缓冲（create 时在宿主 context 里分配）
  CUdeviceptr d_pairs = 0, d_counts = 0, d_box = 0, d_flag = 0;
  int32_t* h_flag = nullptr;  // pinned
  CUevent ev = nullptr, ev_out = nullptr;
  CUstream relay = nullptr;
  // 本次绑定
  void* pos = nullptr;
  void* forces = nullptr;
  void* energy = nullptr;
  void* nb_pairs = nullptr;
  void* nb_counts = nullptr;
  const double* box = nullptr;
  int bind_cap = 0;
  long enqueues = 0;
  int max_count = -1;  // 只在 MOLINK_JAX_DPA4_COUNTS 时记录（每步同步读回，测容量用）
  std::string last_error;
};

extern "C" {

const char* molink_module_create_error(void) { return g_create_error.empty() ? nullptr : g_create_error.c_str(); }

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
  g_create_error.clear();
  if (!desc || !out || desc->abi_version != MOLINK_ABI_VERSION) {
    g_create_error = "bad descriptor or ABI version";
    return MOLINK_ERR_INVALID_ARG;
  }
  CtxGuard guard;
  auto* m = new molink_module();
  try {
    const std::string json(desc->manifest_json, desc->manifest_len);
    const size_t pc = json.find("\"config\"");
    if (pc == std::string::npos) throw std::runtime_error("create JSON has no \"config\"");
    const std::string plugin = str_value(json, "plugin", pc);
    const std::string exe_path = str_value(json, "executable", pc);
    const std::string meta = slurp(str_value(json, "meta", pc));
    m->n_atoms = (int)num_value(meta, "n_atoms");
    m->cap = (int)num_value(meta, "capacity");
    m->pair_cap = meta.find("\"pair_capacity\"") != std::string::npos ? (int)num_value(meta, "pair_capacity") : m->cap;
    m->periodic = bool_value(meta, "periodic");
    const double rcut = num_value(meta, "rcut_nm");
    if ((int)num_value(json, "n_atoms") != m->n_atoms)
      throw std::runtime_error("executable exported for " + std::to_string(m->n_atoms) + " atoms, System has " +
                               std::to_string((long)num_value(json, "n_atoms")) + " (re-export)");
    if (bool_value(json, "periodic") != m->periodic)
      throw std::runtime_error(std::string("executable exported as ") + (m->periodic ? "periodic" : "non-periodic") +
                               ", System differs (re-export)");
    // 恰好一张邻居表，d_max >= rcut
    const size_t pl = json.find("\"neighbor_lists\"");
    if (pl == std::string::npos) throw std::runtime_error("MOLINKForce needs addNeighborList(...) for DPA4");
    const size_t lb = json.find('[', pl), rb = json.find(']', lb);
    const std::string lists = json.substr(lb, rb - lb + 1);
    if (std::count(lists.begin(), lists.end(), '{') != 1)
      throw std::runtime_error("exactly one neighbor list expected");
    const double dmax = num_value(lists, "d_max");
    if (dmax + 1e-12 < rcut)
      throw std::runtime_error("neighbor list d_max " + std::to_string(dmax) + " nm < model cutoff " +
                               std::to_string(rcut) + " nm");

    cu(cuCtxGetCurrent(&m->create_ctx), "cuCtxGetCurrent");
    if (!m->create_ctx) throw std::runtime_error("no current CUDA context at create");
    cu(cuCtxGetDevice(&m->cudev), "cuCtxGetDevice");
    cu(cuDevicePrimaryCtxRetain(&m->primary, m->cudev), "cuDevicePrimaryCtxRetain");
    cu(cuMemAlloc(&m->d_pairs, (size_t)m->cap * 8), "cuMemAlloc pairs");
    cu(cuMemsetD32(m->d_pairs, 0, (size_t)m->cap * 2), "memset pairs");
    cu(cuMemAlloc(&m->d_counts, 12), "cuMemAlloc counts");
    cu(cuMemsetD32(m->d_counts, 0, 3), "memset counts");
    cu(cuMemAlloc(&m->d_box, 72), "cuMemAlloc box");
    const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    cu(cuMemcpyHtoD(m->d_box, eye, 72), "box init");
    cu(cuMemAlloc(&m->d_flag, 4), "cuMemAlloc flag");
    cu(cuMemsetD32(m->d_flag, 0, 1), "memset flag");
    cu(cuMemAllocHost((void**)&m->h_flag, 4), "cuMemAllocHost");
    *m->h_flag = 0;

    m->A = pjrtu::load(plugin);
    const PJRT_Api* api = m->A.api;
    m->client = pjrtu::client_create(api);
    m->dev = pjrtu::device_for_ordinal(api, m->client, (int)m->cudev);
    const std::string blob = slurp(exe_path);
    PJRT_Executable_DeserializeAndLoad_Args d{};
    d.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
    d.client = m->client;
    d.serialized_executable = blob.data();
    d.serialized_executable_size = blob.size();
    pjrtu::ok(api, api->PJRT_Executable_DeserializeAndLoad(&d), "PJRT_Executable_DeserializeAndLoad");
    m->exe = d.loaded_executable;
    PJRT_Get_Stream_For_External_Ready_Events_Args s{};
    s.struct_size = PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE;
    s.device = m->dev;
    pjrtu::ok(api, m->A.stream->get_stream(&s), "get_stream");
    m->ext = reinterpret_cast<CUstream>(s.stream);
    cuCtxSetCurrent(guard.saved);
    cu(cuEventCreate(&m->ev, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
    cu(cuEventCreate(&m->ev_out, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
    cu(cuStreamCreate(&m->relay, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    if (verbose())
      std::fprintf(stderr, "[jax_dpa4] create: host ctx %s primary; N %d capacity %d periodic %d rcut %.3f d_max %.3f\n",
                   m->create_ctx == m->primary ? "==" : "!=", m->n_atoms, m->cap, (int)m->periodic, rcut, dmax);
  } catch (const std::exception& e) {
    g_create_error = e.what();
    delete m;
    return MOLINK_ERR_INVALID_ARG;
  }
  *out = m;
  return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
  if (!m) return MOLINK_OK;
  CtxGuard guard;
  if (m->A.api) {
    const PJRT_Api* api = m->A.api;
    if (m->exe) {
      PJRT_LoadedExecutable_Destroy_Args a{};
      a.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      a.executable = m->exe;
      PJRT_Error* e = api->PJRT_LoadedExecutable_Destroy(&a);
      if (e) pjrtu::take_error(api, e);
    }
    if (m->client) {
      PJRT_Client_Destroy_Args a{};
      a.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      a.client = m->client;
      PJRT_Error* e = api->PJRT_Client_Destroy(&a);
      if (e) pjrtu::take_error(api, e);
    }
  }
  cuCtxSetCurrent(m->create_ctx);
  if (m->relay) cuStreamSynchronize(m->relay);
  if (m->ev) cuEventDestroy(m->ev);
  if (m->ev_out) cuEventDestroy(m->ev_out);
  if (m->relay) cuStreamDestroy(m->relay);
  for (CUdeviceptr p : {m->d_pairs, m->d_counts, m->d_box, m->d_flag})
    if (p) cuMemFree(p);
  if (m->h_flag) cuMemFreeHost(m->h_flag);
  if (m->primary) cuDevicePrimaryCtxRelease(m->cudev);
  if (verbose())
    std::fprintf(stderr, "[jax_dpa4] destroy after %ld enqueues; max neighbor pairs seen %d (capacity %d)\n",
                 m->enqueues, m->max_count, m->cap);
  delete m;
  return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
  return "{\"name\": \"jax_dpa4\", \"kind\": \"force_provider\", \"buffers\": [\"positions\", \"forces\", \"energy\", "
         "\"neighbor_pairs\", \"neighbor_counts\", \"box\"]}";
}

molink_status molink_module_select_variant(molink_module* m, const char* v) {
  return (m && v && !std::strcmp(v, "native_cuda")) ? MOLINK_OK : MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
  if (!m || !map) return MOLINK_ERR_INVALID_ARG;
  m->pos = m->forces = m->energy = m->nb_pairs = m->nb_counts = nullptr;
  m->box = nullptr;
  const size_t fb = (size_t)m->n_atoms * 3 * sizeof(float);
  for (size_t i = 0; i < map->n_slots; i++) {
    const molink_buffer_slot& s = map->slots[i];
    if (!s.name) continue;
    const bool dev = s.location == MOLINK_LOC_DEVICE;
    if (dev && !std::strcmp(s.name, "positions") && s.nbytes == fb) m->pos = s.ptr;
    else if (dev && !std::strcmp(s.name, "forces") && s.nbytes == fb) m->forces = s.ptr;
    else if (dev && !std::strcmp(s.name, "energy") && s.nbytes == sizeof(double)) m->energy = s.ptr;
    else if (dev && !std::strcmp(s.name, "neighbor_pairs")) {
      m->nb_pairs = s.ptr;
      m->bind_cap = (int)(s.nbytes / 8);
    } else if (dev && !std::strcmp(s.name, "neighbor_counts") && s.nbytes >= 8) m->nb_counts = s.ptr;
    else if (!dev && !std::strcmp(s.name, "box") && s.nbytes == 72) m->box = static_cast<const double*>(s.ptr);
  }
  if (!m->pos || !m->forces || !m->energy || !m->nb_pairs || !m->nb_counts || (m->periodic && !m->box)) {
    m->last_error = "need positions/forces/energy, neighbor_pairs/neighbor_counts, and box (periodic)";
    return MOLINK_ERR_INVALID_ARG;
  }
  return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t,
                                    molink_event*) {
  if (!m || !m->pos) return MOLINK_ERR_INVALID_ARG;
  CtxGuard guard;  // OpenMM 的 context
  const PJRT_Api* api = m->A.api;
  CUstream s = reinterpret_cast<CUstream>(stream);
  PJRT_Buffer* v[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  PJRT_Buffer* out[3] = {nullptr, nullptr, nullptr};
  try {
    if (*m->h_flag != 0)
      throw std::runtime_error("neighbor pairs exceeded the exported capacity (candidate pairs " + std::to_string(m->cap) +
                               " or pairs within the cutoff " + std::to_string(m->pair_cap) +
                               "); the last 1-2 steps used truncated edges; re-export with larger --capacity / "
                               "--pair-capacity");
    const size_t ncopy = (size_t)std::min(m->bind_cap, m->cap);
    cu(cuMemcpyDtoDAsync(m->d_pairs, (CUdeviceptr)m->nb_pairs, ncopy * 8, s), "copy pairs");
    cu(cuMemcpyDtoDAsync(m->d_counts, (CUdeviceptr)m->nb_counts, 8, s), "copy counts");
    cu(cuMemsetD32Async(m->d_counts + 8, (unsigned)m->bind_cap, 1, s), "set bind cap");
    if (m->periodic) cu(cuMemcpyHtoDAsync(m->d_box, m->box, 72, s), "copy box");  // 可分页源：立即拷入暂存
    cu(cuEventRecord(m->ev, s), "cuEventRecord");
    cu(cuStreamWaitEvent(m->ext, m->ev, 0), "cuStreamWaitEvent");
    const int64_t n = m->n_atoms, c = m->cap;
    v[0] = pjrtu::view(api, m->client, m->dev, m->pos, PJRT_Buffer_Type_F32, {n, 3}, (intptr_t)m->ext);
    v[1] = pjrtu::view(api, m->client, m->dev, (void*)m->d_pairs, PJRT_Buffer_Type_S32, {c, 2}, 0);
    v[2] = pjrtu::view(api, m->client, m->dev, (void*)m->d_counts, PJRT_Buffer_Type_S32, {3}, 0);
    v[3] = pjrtu::view(api, m->client, m->dev, (void*)m->d_box, PJRT_Buffer_Type_F64, {3, 3}, 0);
    v[4] = pjrtu::view(api, m->client, m->dev, m->forces, PJRT_Buffer_Type_F32, {n, 3}, 0);
    v[5] = pjrtu::view(api, m->client, m->dev, m->energy, PJRT_Buffer_Type_F64, {1}, 0);
    v[6] = pjrtu::view(api, m->client, m->dev, (void*)m->d_flag, PJRT_Buffer_Type_S32, {1}, 0);
    pjrtu::ok(api, pjrtu::execute(api, m->exe, v, 7, out), "execute");
    if (pjrtu::buffer_ptr(api, out[0]) != m->forces || pjrtu::buffer_ptr(api, out[1]) != m->energy ||
        pjrtu::buffer_ptr(api, out[2]) != (void*)m->d_flag)
      throw std::runtime_error("PJRT outputs are not aliased to forces/energy/flag");
    PJRT_Wait_Until_Buffer_Ready_On_Stream_Args w{};
    w.struct_size = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args_STRUCT_SIZE;
    w.stream = reinterpret_cast<intptr_t>(m->relay);
    for (PJRT_Buffer* b : out) {
      w.buffer = b;
      pjrtu::ok(api, m->A.stream->wait_stream(&w), "wait_stream");
    }
    cuCtxSetCurrent(guard.saved);
    cu(cuEventRecord(m->ev_out, m->relay), "relay event");
    cu(cuStreamWaitEvent(s, m->ev_out, 0), "OpenMM stream wait");
    cu(cuMemcpyDtoHAsync(m->h_flag, m->d_flag, 4, s), "flag readback");
    m->enqueues++;
    if (debug_counts()) {  // 调试：同步读回本次对数（会同步 host，只在测容量时开）
      int32_t c2[2];
      cu(cuStreamSynchronize(s), "debug sync");
      cu(cuMemcpyDtoH(c2, (CUdeviceptr)m->nb_counts, 8), "debug counts");
      m->max_count = std::max(m->max_count, (int)c2[1]);
    }
  } catch (const std::exception& e) {
    m->last_error = e.what();
    for (PJRT_Buffer* b : v) pjrtu::buffer_destroy(api, b);
    for (PJRT_Buffer* b : out) pjrtu::buffer_destroy(api, b);
    return MOLINK_ERR_CONTRACT;
  }
  for (PJRT_Buffer* b : v) pjrtu::buffer_destroy(api, b);
  for (PJRT_Buffer* b : out) pjrtu::buffer_destroy(api, b);
  return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) {
  return MOLINK_ERR_UNSUPPORTED;
}
molink_status molink_report_free(molink_report*) { return MOLINK_OK; }
const char* molink_module_last_error(const molink_module* m) { return m ? m->last_error.c_str() : ""; }

}  // extern "C"
