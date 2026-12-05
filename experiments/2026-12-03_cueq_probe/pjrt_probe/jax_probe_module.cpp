// JAX 导出的谐和键势作为 abi.module 模块（docs/JAX_MLP_DESIGN.md §3.2、§4.2 第 2 步）。
// 运行期不 import jax、不编译：dlopen PJRT CUDA 插件，DeserializeAndLoad 构建期产物 .pjrt。
//
// 实例配置（MOLINKForce::setModuleConfig）:
//   {"plugin": "<xla_cuda_plugin.so>", "executable": "<model.pjrt>", "weights": "<weights.bin>"}
// weights.bin: int32 n_atoms, int32 n_pairs, int32 pairs[n_pairs*2], float32 params[2] (k kJ/mol/nm^2, r0 nm)
// 可执行文件签名: (pos f32[N,3], pairs i32[P,2], params f32[2], forces_in f32[N,3] donated->0,
//                  energy_in f64[1] donated->1) -> (forces f32[N,3], energy f64[1])
//
// 缓冲区（ABI_MODULE_LOADER_DESIGN.md §2.3）: positions 读；forces 写满 3N（覆盖）；energy f64[1] 覆盖。
// 排序（第 1 步实验 experiments/2026-11-19_jax_pjrt_feasibility）:
//   OpenMM stream 上记 event -> PJRT 外部就绪 stream 等它 -> positions 的 view 带该 stream
//   -> execute（forces / energy 的 view donate 给输出，输出直接写进宿主缓冲）
//   -> Stream 扩展 wait_stream 让模块的 relay stream（宿主 context）等两个输出 -> event -> OpenMM stream 等它。
//   全程不同步 host（primary context 下）。
// PJRT 调用会把线程当前 context 换成 primary：每个入口存 / 恢复。
#include <cuda.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "cueq_loader.h"
#include "molink/abi.h"
#include "pjrt_util.h"

namespace {

thread_local std::string g_create_error;

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// 取 "key": "value"（只认字符串值；配置由使用者写，不做完整 JSON 解析）
std::string string_value(const std::string& json, size_t from, const std::string& key) {
  const std::string k = "\"" + key + "\"";
  size_t p = json.find(k, from);
  if (p == std::string::npos) throw std::runtime_error("config has no \"" + key + "\"");
  p = json.find(':', p + k.size());
  p = json.find('"', p);
  const size_t e = json.find('"', p + 1);
  if (p == std::string::npos || e == std::string::npos) throw std::runtime_error("config \"" + key + "\" not a string");
  return json.substr(p + 1, e - p - 1);
}

long int_value(const std::string& json, const std::string& key) {
  const std::string k = "\"" + key + "\"";
  size_t p = json.find(k);
  if (p == std::string::npos) throw std::runtime_error("create JSON has no \"" + key + "\"");
  p = json.find(':', p + k.size());
  return std::strtol(json.c_str() + p + 1, nullptr, 10);
}

bool verbose() {
  static bool v = std::getenv("MOLINK_JAX_PROBE_VERBOSE") != nullptr;
  return v;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct CtxGuard {  // 进入时记下当前 context，离开时恢复
  CUcontext saved = nullptr;
  CtxGuard() { cuCtxGetCurrent(&saved); }
  ~CtxGuard() { cuCtxSetCurrent(saved); }
};

}  // namespace

struct molink_module {
  pjrtu::Api A;
  PJRT_Client* client = nullptr;
  PJRT_Device* dev = nullptr;
  PJRT_LoadedExecutable* exe = nullptr;
  PJRT_Buffer* pairs = nullptr;
  PJRT_Buffer* params = nullptr;
  int n_atoms = 0, n_pairs = 0;
  CUcontext create_ctx = nullptr, primary = nullptr;
  CUdevice cudev = 0;
  CUevent ev = nullptr;      // OpenMM stream -> PJRT（输入就绪）
  CUevent ev_out = nullptr;  // relay stream -> OpenMM stream（输出就绪）
  CUstream relay = nullptr;  // 宿主 context 里的非阻塞 stream，给 PJRT wait_stream 用
  CUcontext ev_ctx = nullptr;
  bool logged_stream = false;
  CUstream ext = nullptr;
  void* pos = nullptr;
  void* forces = nullptr;
  void* energy = nullptr;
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
    const double t0 = now_ms();
    const std::string json(desc->manifest_json, desc->manifest_len);
    const size_t pc = json.find("\"config\"");
    if (pc == std::string::npos) throw std::runtime_error("create JSON has no \"config\"");
    const std::string plugin = string_value(json, pc, "plugin");
    const std::string exe_path = string_value(json, pc, "executable");
    const std::string w = slurp(string_value(json, pc, "weights"));
    const long n_atoms = int_value(json, "n_atoms");

    if (w.size() < 8) throw std::runtime_error("weights file too short");
    int32_t hdr[2];
    std::memcpy(hdr, w.data(), 8);
    m->n_atoms = hdr[0];
    m->n_pairs = hdr[1];
    if (m->n_atoms != n_atoms)
      throw std::runtime_error("executable exported for " + std::to_string(m->n_atoms) + " atoms, System has " +
                               std::to_string(n_atoms) + " (re-export)");
    const size_t need = 8 + (size_t)m->n_pairs * 2 * 4 + 2 * 4;
    if (w.size() != need) throw std::runtime_error("weights file size mismatch");
    const int32_t* pairs = reinterpret_cast<const int32_t*>(w.data() + 8);
    for (int i = 0; i < 2 * m->n_pairs; i++)
      if (pairs[i] < 0 || pairs[i] >= m->n_atoms) throw std::runtime_error("pair atom index out of range");

    // 宿主（OpenMM）context 与设备
    if (cuCtxGetCurrent(&m->create_ctx) != CUDA_SUCCESS || m->create_ctx == nullptr)
      throw std::runtime_error("no current CUDA context at create");
    cuCtxGetDevice(&m->cudev);
    cuDevicePrimaryCtxRetain(&m->primary, m->cudev);

    m->A = pjrtu::load(plugin);
    const PJRT_Api* api = m->A.api;
    const double t1 = now_ms();
    m->client = pjrtu::client_create(api);
    // PJRT 设备编号 = CUDA 设备序号（CUdevice 在 driver API 里就是序号）
    m->dev = pjrtu::device_for_ordinal(api, m->client, (int)m->cudev);
    const double t2 = now_ms();

    if (json.find("\"cueq_plans\"", pc) != std::string::npos) {
      const std::string plans_path = string_value(json, pc, "cueq_plans");
      cueq::Loaded cueq_loaded = cueq::load_and_replay(plans_path);
      cueq::register_uniform_1d(m->A, cueq_loaded.ops_jax);
      if (verbose()) std::fprintf(stderr, "[jax_probe] cueq plans replayed: %zu\n", cueq_loaded.handles.size());
    }

    const std::string blob = slurp(exe_path);
    PJRT_Executable_DeserializeAndLoad_Args d{};
    d.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
    d.client = m->client;
    d.serialized_executable = blob.data();
    d.serialized_executable_size = blob.size();
    pjrtu::ok(api, api->PJRT_Executable_DeserializeAndLoad(&d), "PJRT_Executable_DeserializeAndLoad");
    m->exe = d.loaded_executable;
    const double t3 = now_ms();

    m->pairs = pjrtu::from_host(api, m->client, m->dev, pairs, PJRT_Buffer_Type_S32, {m->n_pairs, 2});
    m->params = pjrtu::from_host(api, m->client, m->dev, w.data() + 8 + (size_t)m->n_pairs * 8, PJRT_Buffer_Type_F32,
                                 {2});
    PJRT_Get_Stream_For_External_Ready_Events_Args s{};
    s.struct_size = PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE;
    s.device = m->dev;
    pjrtu::ok(api, m->A.stream->get_stream(&s), "get_stream");
    m->ext = reinterpret_cast<CUstream>(s.stream);
    if (verbose())
      std::fprintf(stderr,
                   "[jax_probe] create: host ctx %s primary (%p vs %p); n_atoms %d n_pairs %d; plugin load %.0f ms, "
                   "client %.0f ms, deserialize %.0f ms, weights %.0f ms\n",
                   m->create_ctx == m->primary ? "==" : "!=", (void*)m->create_ctx, (void*)m->primary, m->n_atoms,
                   m->n_pairs, t1 - t0, t2 - t1, t3 - t2, now_ms() - t3);
  } catch (const std::exception& e) {
    g_create_error = e.what();
    delete m;  // 句柄泄漏可以接受：create 失败只发生在建 Context 时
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
    pjrtu::buffer_destroy(api, m->pairs);
    pjrtu::buffer_destroy(api, m->params);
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
  if (m->ev) cuEventDestroy(m->ev);
  if (m->ev_out) cuEventDestroy(m->ev_out);
  if (m->relay) cuStreamDestroy(m->relay);
  if (m->primary) cuDevicePrimaryCtxRelease(m->cudev);
  delete m;
  return MOLINK_OK;
}

const char* molink_module_describe(const molink_module*) {
  return "{\"name\": \"jax_probe\", \"kind\": \"force_provider\", \"buffers\": [\"positions\", \"forces\", \"energy\"]}";
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
  if (!m || !variant_id || std::strcmp(variant_id, "native_cuda") != 0) return MOLINK_ERR_UNSUPPORTED;
  return MOLINK_OK;
}

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
  if (!m || !map) return MOLINK_ERR_INVALID_ARG;
  m->pos = m->forces = m->energy = nullptr;
  const size_t fb = (size_t)m->n_atoms * 3 * sizeof(float);
  for (size_t i = 0; i < map->n_slots; i++) {
    const molink_buffer_slot& s = map->slots[i];
    if (!s.name || s.location != MOLINK_LOC_DEVICE) continue;
    if (!std::strcmp(s.name, "positions") && s.nbytes == fb) m->pos = s.ptr;
    else if (!std::strcmp(s.name, "forces") && s.nbytes == fb) m->forces = s.ptr;
    else if (!std::strcmp(s.name, "energy") && s.nbytes == sizeof(double)) m->energy = s.ptr;
  }
  if (!m->pos || !m->forces || !m->energy) {
    m->last_error = "need device positions/forces (float32[3N]) and energy (float64[1])";
    return MOLINK_ERR_INVALID_ARG;
  }
  return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event*, size_t,
                                    molink_event*) {
  if (!m || !m->pos) return MOLINK_ERR_INVALID_ARG;
  CtxGuard guard;  // 调用时是 OpenMM 的 context
  const PJRT_Api* api = m->A.api;
  CUstream s = reinterpret_cast<CUstream>(stream);
  PJRT_Buffer* v[5] = {nullptr, m->pairs, m->params, nullptr, nullptr};
  PJRT_Buffer* out[2] = {nullptr, nullptr};
  try {
    CUcontext cur = guard.saved;
    if (m->ev == nullptr || m->ev_ctx != cur) {  // event / relay stream 必须与 OpenMM stream 同 context
      if (m->ev) cuEventDestroy(m->ev);
      if (m->ev_out) cuEventDestroy(m->ev_out);
      if (m->relay) cuStreamDestroy(m->relay);
      if (cuEventCreate(&m->ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
          cuEventCreate(&m->ev_out, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
          cuStreamCreate(&m->relay, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
        throw std::runtime_error("cuEventCreate / cuStreamCreate");
      m->ev_ctx = cur;
    }
    if (verbose() && !m->logged_stream) {
      std::fprintf(stderr, "[jax_probe] first enqueue: OpenMM stream handle %p, current ctx %s primary\n", (void*)s,
                   cur == m->primary ? "==" : "!=");
      m->logged_stream = true;
    }
    if (cuEventRecord(m->ev, s) != CUDA_SUCCESS) throw std::runtime_error("cuEventRecord on OpenMM stream");
    if (cuStreamWaitEvent(m->ext, m->ev, 0) != CUDA_SUCCESS) throw std::runtime_error("cuStreamWaitEvent");
    const int64_t n = m->n_atoms;
    v[0] = pjrtu::view(api, m->client, m->dev, m->pos, PJRT_Buffer_Type_F32, {n, 3}, (intptr_t)m->ext);
    v[3] = pjrtu::view(api, m->client, m->dev, m->forces, PJRT_Buffer_Type_F32, {n, 3}, 0);
    v[4] = pjrtu::view(api, m->client, m->dev, m->energy, PJRT_Buffer_Type_F64, {1}, 0);
    pjrtu::ok(api, pjrtu::execute(api, m->exe, v, 5, out), "execute");
    // 输出必须就是宿主的 forces / energy（donation 别名）；否则 PJRT 的输出内存会在 OpenMM stream 读完前被回收
    if (pjrtu::buffer_ptr(api, out[0]) != m->forces || pjrtu::buffer_ptr(api, out[1]) != m->energy)
      throw std::runtime_error("PJRT outputs are not aliased to the bound forces/energy buffers");
    // 输出就绪 -> OpenMM stream。不把 OpenMM 的 stream 句柄直接交给 PJRT：OpenMM 用的可能是 legacy 默认 stream（句柄 0），
    // PJRT 收到 0 时落到的不一定是 OpenMM context 的默认 stream。改经本模块在宿主 context 里建的 relay stream 中转。
    PJRT_Wait_Until_Buffer_Ready_On_Stream_Args w{};
    w.struct_size = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args_STRUCT_SIZE;
    w.stream = reinterpret_cast<intptr_t>(m->relay);
    w.buffer = out[0];
    pjrtu::ok(api, m->A.stream->wait_stream(&w), "wait_stream(forces)");
    w.buffer = out[1];
    pjrtu::ok(api, m->A.stream->wait_stream(&w), "wait_stream(energy)");
    cuCtxSetCurrent(cur);
    if (cuEventRecord(m->ev_out, m->relay) != CUDA_SUCCESS || cuStreamWaitEvent(s, m->ev_out, 0) != CUDA_SUCCESS)
      throw std::runtime_error("relay event to OpenMM stream");
  } catch (const std::exception& e) {
    m->last_error = e.what();
    for (PJRT_Buffer* b : {v[0], v[3], v[4], out[0], out[1]}) pjrtu::buffer_destroy(api, b);
    return MOLINK_ERR_DEVICE;
  }
  // view 与别名输出都不拥有内存；销毁只释放句柄
  for (PJRT_Buffer* b : {v[0], v[3], v[4], out[0], out[1]}) pjrtu::buffer_destroy(api, b);
  return MOLINK_OK;
}

molink_status molink_module_validate(molink_module*, const molink_reference*, molink_report**) {
  return MOLINK_ERR_UNSUPPORTED;
}
molink_status molink_report_free(molink_report*) { return MOLINK_OK; }
const char* molink_module_last_error(const molink_module* m) { return m ? m->last_error.c_str() : ""; }

}  // extern "C"
