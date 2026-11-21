// JAX_MLP_DESIGN.md §4 第 1 步：PJRT C API 能否在"OpenMM 式" CUDA context / stream 上干活。
// 不 import jax；只 dlopen PJRT CUDA 插件，编译 export_harmonic.py 导出的 StableHLO。
//
// 用法: pjrt_probe <plugin.so> <artifacts_dir> <created|primary> [loop_iters] [platform|bfc|cuda_async]
//   created : 宿主 context 用 cuCtxCreate 自建（OpenMM CUDA 平台的做法，见 MERGE_KOKKOS_PLAN §1.1 P0-3）
//   primary : 宿主 context 用设备 primary context（等价于 primary-context shim 之后的 OpenMM）
//
// 回答 §3.3 四问：
//   Q1 PJRT 用哪个 context            -> 输出缓冲的 CU_POINTER_ATTRIBUTE_CONTEXT、get_stream 返回的 stream 的 context
//   Q2 外部设备指针当输入（不拷贝）    -> CreateViewOfDeviceBuffer 包宿主 context 里 cuMemAlloc 的内存
//   Q3 与宿主 stream 排序、不同步 host -> 输入：宿主 event -> PJRT 外部就绪 stream -> view；输出：Stream 扩展 wait_stream
//                                        各配一个负对照（去掉排序，应读到旧数据）
//   Q4 输出写进宿主缓冲               -> donate 一个 view 作 aliasing 输入，看输出指针是否就是宿主指针
#include <cuda.h>
#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_stream_extension.h"

static const PJRT_Api* api = nullptr;
static const PJRT_Stream_Extension* sext = nullptr;

#define CU(x)                                                                         \
  do {                                                                                \
    CUresult r_ = (x);                                                                \
    if (r_ != CUDA_SUCCESS) {                                                         \
      const char* s_ = nullptr;                                                       \
      cuGetErrorString(r_, &s_);                                                      \
      std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", (int)r_, s_ ? s_ : "?", \
                   __FILE__, __LINE__, #x);                                           \
      std::exit(3);                                                                   \
    }                                                                                 \
  } while (0)

static std::string err_msg(PJRT_Error* e) {
  PJRT_Error_Message_Args m{};
  m.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  m.error = e;
  api->PJRT_Error_Message(&m);
  std::string s(m.message, m.message_size);
  PJRT_Error_Destroy_Args d{};
  d.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  d.error = e;
  api->PJRT_Error_Destroy(&d);
  return s;
}

#define PJ(x)                                                                    \
  do {                                                                           \
    PJRT_Error* e_ = (x);                                                        \
    if (e_) {                                                                    \
      std::fprintf(stderr, "PJRT error at %s:%d: %s\n  -> %s\n", __FILE__, __LINE__, \
                   #x, err_msg(e_).c_str());                                     \
      std::exit(4);                                                              \
    }                                                                            \
  } while (0)

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(2); }
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void await_event(PJRT_Event* ev) {
  if (!ev) return;
  PJRT_Event_Await_Args a{};
  a.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  a.event = ev;
  PJ(api->PJRT_Event_Await(&a));
  PJRT_Event_Destroy_Args d{};
  d.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  d.event = ev;
  PJ(api->PJRT_Event_Destroy(&d));
}

static void buf_destroy(PJRT_Buffer* b) {
  if (!b) return;
  PJRT_Buffer_Destroy_Args d{};
  d.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  d.buffer = b;
  PJ(api->PJRT_Buffer_Destroy(&d));
}

static void* buf_ptr(PJRT_Buffer* b) {
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args a{};
  a.struct_size = PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
  a.buffer = b;
  PJ(api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&a));
  return a.device_memory_ptr;
}

static PJRT_Client* client = nullptr;
static PJRT_Device* device = nullptr;

static PJRT_Buffer* from_host(const void* data, PJRT_Buffer_Type t, std::vector<int64_t> dims) {
  PJRT_Client_BufferFromHostBuffer_Args a{};
  a.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  a.client = client;
  a.data = data;
  a.type = t;
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  a.device = device;
  PJ(api->PJRT_Client_BufferFromHostBuffer(&a));
  await_event(a.done_with_host_buffer);
  PJRT_Buffer_ReadyEvent_Args r{};
  r.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
  r.buffer = a.buffer;
  PJ(api->PJRT_Buffer_ReadyEvent(&r));
  await_event(r.event);
  return a.buffer;
}

static void noop_delete(void*, void*) {}

// 返回 nullptr 并打印错误（而不是退出），用于"能不能"的探测
static PJRT_Buffer* view(void* dptr, PJRT_Buffer_Type t, std::vector<int64_t> dims, CUstream s,
                         std::string* err = nullptr) {
  PJRT_Client_CreateViewOfDeviceBuffer_Args a{};
  a.struct_size = PJRT_Client_CreateViewOfDeviceBuffer_Args_STRUCT_SIZE;
  a.client = client;
  a.device_buffer_ptr = dptr;
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.element_type = t;
  a.device = device;
  a.stream = reinterpret_cast<intptr_t>(s);
  // 头文件说可空；实测空指针在 view 销毁时 std::bad_function_call（见 RESULTS.md），给个空操作
  a.on_delete_callback = noop_delete;
  PJRT_Error* e = api->PJRT_Client_CreateViewOfDeviceBuffer(&a);
  if (e) {
    std::string m = err_msg(e);
    if (err) *err = m; else { std::fprintf(stderr, "CreateView failed: %s\n", m.c_str()); std::exit(4); }
    return nullptr;
  }
  return a.buffer;
}

static PJRT_LoadedExecutable* compile(const std::string& mlir, const std::string& opts) {
  PJRT_Program prog{};
  prog.struct_size = PJRT_Program_STRUCT_SIZE;
  prog.code = const_cast<char*>(mlir.data());
  prog.code_size = mlir.size();
  prog.format = "mlir";
  prog.format_size = 4;
  PJRT_Client_Compile_Args c{};
  c.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  c.client = client;
  c.program = &prog;
  c.compile_options = opts.data();
  c.compile_options_size = opts.size();
  PJ(api->PJRT_Client_Compile(&c));
  return c.executable;
}

// 执行一次；outs 收两个输出（forces, energy）。返回 PJRT_Error 文本（空 = 成功）
static std::string execute(PJRT_LoadedExecutable* exe, std::vector<PJRT_Buffer*> args,
                           PJRT_Buffer* outs[2], const int64_t* nondonate = nullptr,
                           size_t n_nondonate = 0) {
  PJRT_ExecuteOptions o{};
  o.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  o.non_donatable_input_indices = nondonate;
  o.num_non_donatable_input_indices = n_nondonate;
  PJRT_Buffer* const* arg_list = args.data();
  PJRT_Buffer** out_list = outs;
  PJRT_LoadedExecutable_Execute_Args e{};
  e.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  e.executable = exe;
  e.options = &o;
  e.argument_lists = &arg_list;
  e.num_devices = 1;
  e.num_args = args.size();
  e.output_lists = &out_list;
  e.device_complete_events = nullptr;
  PJRT_Error* err = api->PJRT_LoadedExecutable_Execute(&e);
  return err ? err_msg(err) : std::string();
}

static void to_host(PJRT_Buffer* b, void* dst, size_t n) {
  PJRT_Buffer_ToHostBuffer_Args a{};
  a.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  a.src = b;
  a.dst = dst;
  a.dst_size = n;
  PJ(api->PJRT_Buffer_ToHostBuffer(&a));
  await_event(a.event);
}

static void wait_on_stream(CUstream s, PJRT_Buffer* b) {
  PJRT_Wait_Until_Buffer_Ready_On_Stream_Args a{};
  a.struct_size = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args_STRUCT_SIZE;
  a.stream = reinterpret_cast<intptr_t>(s);
  a.buffer = b;
  PJ(sext->wait_stream(&a));
}

static CUstream pjrt_ext_stream() {
  PJRT_Get_Stream_For_External_Ready_Events_Args a{};
  a.struct_size = PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE;
  a.device = device;
  PJ(sext->get_stream(&a));
  return reinterpret_cast<CUstream>(a.stream);
}

static constexpr int N = 64, P = 63;
static float ref_f[N * 3], ref_e;

// 与 CPU float32 参考比；返回 max|Δf|，energy 差写进 de
static double cmp(const float* f, float e, double* de) {
  double m = 0;
  for (int i = 0; i < N * 3; i++) {
    double d = std::fabs((double)f[i] - (double)ref_f[i]);
    if (!(d == d)) d = INFINITY;  // NaN
    m = d > m ? d : m;
  }
  *de = std::fabs((double)e - (double)ref_e);
  if (!(*de == *de)) *de = INFINITY;
  return m;
}

static const char* ctxname(CUcontext c, CUcontext host, CUcontext prim) {
  if (c == host && c == prim) return "host(=primary)";
  if (c == host) return "host";
  if (c == prim) return "primary";
  static char buf[64];
  std::snprintf(buf, sizeof buf, "OTHER(%p)", (void*)c);
  return buf;
}

static void CUDA_CB sleep_cb(void* ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds((long)(intptr_t)ms));
}

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: %s plugin.so artifacts created|primary [iters]\n", argv[0]); return 2; }
  const std::string plugin = argv[1], dir = argv[2], mode = argv[3];
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const int iters = argc > 4 ? std::atoi(argv[4]) : 2000;
  const std::string alloc = argc > 5 ? argv[5] : "platform";  // platform | bfc | cuda_async
  const long DELAY_MS = 300;

  // ---- 宿主（"OpenMM"）context ----
  CU(cuInit(0));
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));
  char dname[256];
  CU(cuDeviceGetName(dname, sizeof dname, dev));
  int drv = 0;
  CU(cuDriverGetVersion(&drv));
  CUcontext prim, host;
  CU(cuDevicePrimaryCtxRetain(&prim, dev));
  if (mode == "created") {
    CU(cuCtxCreate(&host, 0, dev));  // 与 OpenMM CudaContext 相同：cuCtxCreate_v2，成为当前
  } else if (mode == "primary") {
    host = prim;
    CU(cuCtxPushCurrent(host));
  } else { std::fprintf(stderr, "mode?\n"); return 2; }
  std::printf("device=%s driver=%d mode=%s allocator=%s host_ctx=%p primary_ctx=%p\n", dname, drv, mode.c_str(), alloc.c_str(),
              (void*)host, (void*)prim);

  // ---- PJRT ----
  void* h = dlopen(plugin.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  auto get = reinterpret_cast<const PJRT_Api* (*)()>(dlsym(h, "GetPjrtApi"));
  api = get();
  std::printf("PJRT api %d.%d (header %d.%d)\n", api->pjrt_api_version.major_version,
              api->pjrt_api_version.minor_version, PJRT_API_MAJOR, PJRT_API_MINOR);
  for (PJRT_Extension_Base* e = api->extension_start; e; e = e->next)
    if (e->type == PJRT_Extension_Type_Stream) sext = reinterpret_cast<const PJRT_Stream_Extension*>(e);
  if (!sext) { std::fprintf(stderr, "no stream extension\n"); return 2; }
  {
    PJRT_Plugin_Initialize_Args a{};
    a.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    PJ(api->PJRT_Plugin_Initialize(&a));
  }
  double t = now_us();
  {
    // 不预占显存（181/183 的卡是共用的）；分配器由命令行选
    PJRT_NamedValue o[2]{};
    o[0].struct_size = PJRT_NamedValue_STRUCT_SIZE;
    o[0].name = "allocator"; o[0].name_size = 9;
    o[0].type = PJRT_NamedValue_kString; o[0].string_value = alloc.c_str(); o[0].value_size = alloc.size();
    o[1].struct_size = PJRT_NamedValue_STRUCT_SIZE;
    o[1].name = "preallocate"; o[1].name_size = 11;
    o[1].type = PJRT_NamedValue_kBool; o[1].bool_value = false; o[1].value_size = 1;
    PJRT_Client_Create_Args c{};
    c.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    c.create_options = o;
    c.num_options = 2;
    PJ(api->PJRT_Client_Create(&c));
    client = c.client;
    PJRT_Client_AddressableDevices_Args d{};
    d.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    d.client = client;
    PJ(api->PJRT_Client_AddressableDevices(&d));
    device = d.addressable_devices[0];
    std::printf("client create %.0f ms, %zu device(s)\n", (now_us() - t) / 1e3, d.num_addressable_devices);
  }
  CUcontext cur;
  CU(cuCtxGetCurrent(&cur));
  std::printf("[ctx] current after client create: %s\n", ctxname(cur, host, prim));

  const std::string opts = slurp(dir + "/compile_options.pb");
  t = now_us();
  PJRT_LoadedExecutable* exe = compile(slurp(dir + "/harmonic.mlir"), opts);
  std::printf("compile %.0f ms\n", (now_us() - t) / 1e3);
  CU(cuCtxGetCurrent(&cur));
  std::printf("[ctx] current after compile: %s\n", ctxname(cur, host, prim));

  // ---- 输入与参考 ----
  std::string inb = slurp(dir + "/inputs.bin"), refb = slurp(dir + "/ref.bin");
  const float* pos = reinterpret_cast<const float*>(inb.data());
  const int32_t* pairs = reinterpret_cast<const int32_t*>(inb.data() + N * 3 * 4);
  const float* params = reinterpret_cast<const float*>(inb.data() + N * 3 * 4 + P * 2 * 4);
  std::memcpy(ref_f, refb.data(), sizeof ref_f);
  std::memcpy(&ref_e, refb.data() + sizeof ref_f, 4);
  const size_t FB = N * 3 * 4;
  double de, df;

  // ===== Q1：基线（输入由 PJRT 自己上传），看 PJRT 的 context =====
  {
    PJRT_Buffer* a0 = from_host(pos, PJRT_Buffer_Type_F32, {N, 3});
    PJRT_Buffer* a1 = from_host(pairs, PJRT_Buffer_Type_S32, {P, 2});
    PJRT_Buffer* a2 = from_host(params, PJRT_Buffer_Type_F32, {2});
    PJRT_Buffer* out[2] = {nullptr, nullptr};
    std::string e = execute(exe, {a0, a1, a2}, out);
    if (!e.empty()) { std::fprintf(stderr, "execute: %s\n", e.c_str()); return 4; }
    float f[N * 3], en;
    to_host(out[0], f, FB);
    to_host(out[1], &en, 4);
    df = cmp(f, en, &de);
    CUcontext oc = nullptr;
    void* op = buf_ptr(out[0]);
    CU(cuPointerGetAttribute(&oc, CU_POINTER_ATTRIBUTE_CONTEXT, (CUdeviceptr)op));
    CUstream es = pjrt_ext_stream();
    CUcontext sc = nullptr;
    CUresult sr = cuStreamGetCtx(es, &sc);
    std::printf("[Q1] baseline E=%.6f max|dF|=%.3g |dE|=%.3g ; output alloc ctx=%s ; ext-ready stream ctx=%s (rc %d)\n",
                en, df, de, ctxname(oc, host, prim), sr == CUDA_SUCCESS ? ctxname(sc, host, prim) : "?", (int)sr);
    CU(cuCtxGetCurrent(&cur));
    std::printf("[ctx] current after execute/readback: %s\n", ctxname(cur, host, prim));
    for (auto* b : {a0, a1, a2, out[0], out[1]}) buf_destroy(b);
  }

  // ---- 宿主侧缓冲（宿主 context 里分配，模拟 OpenMM 的 posq / 模块输出 forces）----
  CU(cuCtxSetCurrent(host));
  CUdeviceptr d_pos, d_pairs, d_params, d_forces;
  CU(cuMemAlloc(&d_pos, FB));
  CU(cuMemAlloc(&d_pairs, P * 2 * 4));
  CU(cuMemAlloc(&d_params, 8));
  CU(cuMemAlloc(&d_forces, FB));
  CUcontext pc = nullptr;
  CU(cuPointerGetAttribute(&pc, CU_POINTER_ATTRIBUTE_CONTEXT, d_pos));
  std::printf("[host] input alloc ctx=%s\n", ctxname(pc, host, prim));
  CU(cuMemcpyHtoD(d_pairs, pairs, P * 2 * 4));
  CU(cuMemcpyHtoD(d_params, params, 8));
  float* h_pos;
  float* h_f;
  float* h_e;
  CU(cuMemAllocHost((void**)&h_pos, FB));
  CU(cuMemAllocHost((void**)&h_f, FB));
  CU(cuMemAllocHost((void**)&h_e, 4));
  std::memcpy(h_pos, pos, FB);
  CUstream sA, sB;  // sA = 宿主计算 stream；sB = 制造延迟的 stream
  CU(cuStreamCreate(&sA, CU_STREAM_NON_BLOCKING));
  CU(cuStreamCreate(&sB, CU_STREAM_NON_BLOCKING));
  CUevent evIn;
  CU(cuEventCreate(&evIn, CU_EVENT_DISABLE_TIMING));
  CUstream ext = pjrt_ext_stream();

  // 一轮：sB 上 sleep DELAY_MS 再把真坐标拷进 d_pos；PJRT 以 view 方式读 d_pos；
  //   in_order: 0 = 不排序（负对照），1 = view 的 stream 直接给 sB，2 = 宿主 event -> PJRT ext stream -> view(stream=ext)
//             3 = 宿主 event -> PJRT ext stream，view(stream=null)（看 ext stream 是否就是执行 stream）
  //   out_order: 是否让 sA 用 wait_stream 等 PJRT 输出
  auto round = [&](const char* tag, int in_order, bool out_order) {
    CU(cuCtxSetCurrent(host));
    CU(cuMemsetD32(d_pos, 0, N * 3));
    CU(cuMemsetD32(d_forces, 0, N * 3));
    CU(cuCtxSynchronize());
    CU(cuLaunchHostFunc(sB, sleep_cb, (void*)(intptr_t)DELAY_MS));
    CU(cuMemcpyHtoDAsync(d_pos, h_pos, FB, sB));
    CUstream vs = nullptr;
    if (in_order == 1) vs = sB;
    if (in_order == 2 || in_order == 3) {
      CU(cuEventRecord(evIn, sB));
      CU(cuStreamWaitEvent(ext, evIn, 0));
      vs = in_order == 2 ? ext : nullptr;  // 3: 只让 PJRT ext stream 等 event，view 不带 stream
    }
    double t0 = now_us();
    std::string verr;
    PJRT_Buffer* v0 = view((void*)d_pos, PJRT_Buffer_Type_F32, {N, 3}, vs, &verr);
    if (!v0) {
      std::printf("[%s] CreateView(stream=%s) FAILED: %s\n", tag, in_order == 1 ? "host sB" : "?", verr.c_str());
      CU(cuCtxSetCurrent(host));
      CU(cuCtxSynchronize());
      return;
    }
    PJRT_Buffer* v1 = view((void*)d_pairs, PJRT_Buffer_Type_S32, {P, 2}, nullptr);
    PJRT_Buffer* v2 = view((void*)d_params, PJRT_Buffer_Type_F32, {2}, nullptr);
    PJRT_Buffer* out[2] = {nullptr, nullptr};
    double t1 = now_us();
    std::string e = execute(exe, {v0, v1, v2}, out);
    double t2 = now_us();
    if (!e.empty()) { std::printf("[%s] execute FAILED: %s\n", tag, e.c_str()); return; }
    if (out_order) { wait_on_stream(sA, out[0]); wait_on_stream(sA, out[1]); }
    double t3 = now_us();
    CU(cuCtxSetCurrent(host));
    CU(cuMemcpyDtoDAsync(d_forces, (CUdeviceptr)buf_ptr(out[0]), FB, sA));
    CU(cuMemcpyDtoHAsync(h_e, (CUdeviceptr)buf_ptr(out[1]), 4, sA));
    CU(cuMemcpyDtoHAsync(h_f, d_forces, FB, sA));
    double t4 = now_us();
    CU(cuStreamSynchronize(sA));
    double t5 = now_us();
    df = cmp(h_f, *h_e, &de);
    bool ok = df < 1e-3 && de < 1e-3;
    std::printf("[%s] %s max|dF|=%.3g |dE|=%.3g | host us: views %.0f, execute %.0f, wait_stream %.0f, enqueue copies %.0f, sA sync %.0f (delay %ld ms)\n",
                tag, ok ? "MATCH" : "MISMATCH", df, de, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, DELAY_MS);
    // 等 PJRT 真正做完再释放（负对照下 sA 先走完）
    PJRT_Buffer_ReadyEvent_Args r{};
    r.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
    r.buffer = out[0];
    PJ(api->PJRT_Buffer_ReadyEvent(&r));
    await_event(r.event);
    for (auto* b : {v0, v1, v2, out[0], out[1]}) buf_destroy(b);
    CU(cuCtxSetCurrent(host));
    CU(cuCtxSynchronize());
  };

  round("Q2/Q3 in=event->ext, out=wait_stream", 2, true);
  round("Q3 neg: in=none", 0, true);
  round("Q3 neg: out=none", 2, false);
  round("Q3 alt: in=event->ext, view(stream=null)", 3, true);
  round("Q3 alt: in=view(stream=host sB)", 1, true);

  // ===== Q4：donate 一个包住宿主 d_forces 的 view，输出能否直接落在 d_forces =====
  {
    PJRT_LoadedExecutable* exa = compile(slurp(dir + "/harmonic_alias.mlir"), opts);
    CU(cuCtxSetCurrent(host));
    CU(cuMemcpyHtoD(d_pos, pos, FB));
    CU(cuMemsetD32(d_forces, 0, N * 3));
    PJRT_Buffer* v0 = view((void*)d_pos, PJRT_Buffer_Type_F32, {N, 3}, nullptr);
    PJRT_Buffer* v1 = view((void*)d_pairs, PJRT_Buffer_Type_S32, {P, 2}, nullptr);
    PJRT_Buffer* v2 = view((void*)d_params, PJRT_Buffer_Type_F32, {2}, nullptr);
    PJRT_Buffer* v3 = view((void*)d_forces, PJRT_Buffer_Type_F32, {N, 3}, nullptr);
    PJRT_Buffer* out[2] = {nullptr, nullptr};
    std::string e = execute(exa, {v0, v1, v2, v3}, out);
    if (!e.empty()) {
      std::printf("[Q4] execute with donated view FAILED: %s\n", e.c_str());
    } else {
      void* op = buf_ptr(out[0]);
      wait_on_stream(sA, out[0]);
      wait_on_stream(sA, out[1]);
      CU(cuCtxSetCurrent(host));
      CU(cuMemcpyDtoHAsync(h_f, d_forces, FB, sA));
      CU(cuMemcpyDtoHAsync(h_e, (CUdeviceptr)buf_ptr(out[1]), 4, sA));
      CU(cuStreamSynchronize(sA));
      df = cmp(h_f, *h_e, &de);
      std::printf("[Q4] output ptr %s host d_forces (%p vs %p); d_forces content max|dF|=%.3g |dE|=%.3g\n",
                  op == (void*)d_forces ? "==" : "!=", op, (void*)d_forces, df, de);
      buf_destroy(out[0]);
      buf_destroy(out[1]);
    }
    for (auto* b : {v0, v1, v2, v3}) buf_destroy(b);
  }

  // ===== 开销：模拟每步 enqueue（不同步 host），K 步窗口回收 =====
  {
    CU(cuCtxSetCurrent(host));
    CU(cuMemcpyHtoD(d_pos, pos, FB));
    CU(cuCtxSynchronize());
    const int K = 8;
    std::vector<CUevent> done(K);
    for (auto& ev : done) CU(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING));
    std::vector<std::vector<PJRT_Buffer*>> held(K);
    auto step = [&](int i, bool pjrt) {
      int s = i % K;
      if (i >= K) {
        CU(cuEventSynchronize(done[s]));
        for (auto* b : held[s]) buf_destroy(b);
        held[s].clear();
      }
      CU(cuCtxSetCurrent(host));
      CU(cuMemsetD32Async(d_forces, 0, N * 3, sA));  // 宿主自己的一点工作
      if (pjrt) {
        CU(cuEventRecord(evIn, sA));
        CU(cuStreamWaitEvent(ext, evIn, 0));
        PJRT_Buffer* v0 = view((void*)d_pos, PJRT_Buffer_Type_F32, {N, 3}, ext);
        PJRT_Buffer* v1 = view((void*)d_pairs, PJRT_Buffer_Type_S32, {P, 2}, nullptr);
        PJRT_Buffer* v2 = view((void*)d_params, PJRT_Buffer_Type_F32, {2}, nullptr);
        PJRT_Buffer* out[2] = {nullptr, nullptr};
        std::string e = execute(exe, {v0, v1, v2}, out);
        if (!e.empty()) { std::fprintf(stderr, "loop execute: %s\n", e.c_str()); std::exit(4); }
        wait_on_stream(sA, out[0]);
        wait_on_stream(sA, out[1]);
        CU(cuCtxSetCurrent(host));
        CU(cuMemcpyDtoDAsync(d_forces, (CUdeviceptr)buf_ptr(out[0]), FB, sA));
        held[s] = {v0, v1, v2, out[0], out[1]};
      } else {
        CU(cuMemcpyDtoDAsync(d_forces, d_pos, FB, sA));  // 对照：只有宿主自己的一次拷贝
      }
      CU(cuEventRecord(done[s], sA));
    };
    for (bool pjrt : {false, true}) {
      for (int i = 0; i < 200; i++) step(i, pjrt);  // 预热
      CU(cuStreamSynchronize(sA));
      for (int s = 0; s < K; s++) { for (auto* b : held[s]) buf_destroy(b); held[s].clear(); }
      double t0 = now_us();
      for (int i = 0; i < iters; i++) step(i, pjrt);
      CU(cuStreamSynchronize(sA));
      double dt = (now_us() - t0) / iters;
      for (int s = 0; s < K; s++) { for (auto* b : held[s]) buf_destroy(b); held[s].clear(); }
      std::printf("[cost] %s: %.1f us/step (wall, %d steps, window %d)\n",
                  pjrt ? "host work + PJRT enqueue/execute/copy" : "host work only (floor)", dt, iters, K);
    }
    CU(cuMemcpyDtoH(h_f, d_forces, FB));
    df = cmp(h_f, ref_e, &de);
    std::printf("[cost] last-step forces max|dF|=%.3g\n", df);
  }
  CU(cuCtxGetCurrent(&cur));
  std::printf("[ctx] current at end: %s\n", ctxname(cur, host, prim));
  std::printf("DONE\n");
  std::fflush(stdout);
  std::_Exit(0);  // 不走 PJRT 析构（只关心探针结果）
}
