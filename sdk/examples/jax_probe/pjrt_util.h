// PJRT C API 的薄封装：构建工具 jaxc 与运行期模块共用（docs/JAX_MLP_DESIGN.md §3、§4.2）。
// 头文件取自 OpenXLA dcf304bc5dca1932b99f740b911dbd73631a1a69（jax v0.11.1 所钉），API 0.114。
#pragma once

#include <dlfcn.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_gpu_extension.h"
#include "xla/pjrt/c/pjrt_c_api_stream_extension.h"

namespace pjrtu {

struct Api {
  const PJRT_Api* api = nullptr;
  const PJRT_Stream_Extension* stream = nullptr;
  const PJRT_Gpu_Custom_Call* gpu_custom_call = nullptr;  // 可选：只有含 custom_call 的模型（cueq）要用
  void* handle = nullptr;
};

inline std::string take_error(const PJRT_Api* api, PJRT_Error* e) {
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

inline void ok(const PJRT_Api* api, PJRT_Error* e, const char* what) {
  if (e) throw std::runtime_error(std::string(what) + ": " + take_error(api, e));
}

// dlopen 插件、GetPjrtApi、PJRT_Plugin_Initialize、找 Stream 扩展（必需）与 Gpu_Custom_Call 扩展（可选）。同一插件重复 dlopen 得到同一句柄，初始化只做一次。
inline Api load(const std::string& path) {
  Api a;
  a.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!a.handle) throw std::runtime_error(std::string("dlopen PJRT plugin: ") + dlerror());
  auto get = reinterpret_cast<const PJRT_Api* (*)()>(dlsym(a.handle, "GetPjrtApi"));
  if (!get) throw std::runtime_error("PJRT plugin has no GetPjrtApi");
  a.api = get();
  if (a.api->pjrt_api_version.major_version != PJRT_API_MAJOR ||
      a.api->pjrt_api_version.minor_version < PJRT_API_MINOR)
    throw std::runtime_error("PJRT plugin API " + std::to_string(a.api->pjrt_api_version.major_version) + "." +
                             std::to_string(a.api->pjrt_api_version.minor_version) + " older than header " +
                             std::to_string(PJRT_API_MAJOR) + "." + std::to_string(PJRT_API_MINOR));
  static bool initialized = false;
  if (!initialized) {
    PJRT_Plugin_Initialize_Args i{};
    i.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    ok(a.api, a.api->PJRT_Plugin_Initialize(&i), "PJRT_Plugin_Initialize");
    initialized = true;
  }
  for (PJRT_Extension_Base* e = a.api->extension_start; e; e = e->next) {
    if (e->type == PJRT_Extension_Type_Stream) a.stream = reinterpret_cast<const PJRT_Stream_Extension*>(e);
    if (e->type == PJRT_Extension_Type_Gpu_Custom_Call)
      a.gpu_custom_call = reinterpret_cast<const PJRT_Gpu_Custom_Call*>(e);
  }
  if (!a.stream) throw std::runtime_error("PJRT plugin has no Stream extension");
  return a;
}

// 不预占显存；bfc 分配器（第 1 步实验：platform 分配器会让 execute 卡 host）。
inline PJRT_Client* client_create(const PJRT_Api* api) {
  PJRT_NamedValue o[2]{};
  o[0].struct_size = PJRT_NamedValue_STRUCT_SIZE;
  o[0].name = "allocator";
  o[0].name_size = 9;
  o[0].type = PJRT_NamedValue_kString;
  o[0].string_value = "bfc";
  o[0].value_size = 3;
  o[1].struct_size = PJRT_NamedValue_STRUCT_SIZE;
  o[1].name = "preallocate";
  o[1].name_size = 11;
  o[1].type = PJRT_NamedValue_kBool;
  o[1].bool_value = false;
  o[1].value_size = 1;
  PJRT_Client_Create_Args c{};
  c.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  c.create_options = o;
  c.num_options = 2;
  ok(api, api->PJRT_Client_Create(&c), "PJRT_Client_Create");
  return c.client;
}

// 本地硬件编号 = CUDA 设备序号的那个 PJRT 设备
inline PJRT_Device* device_for_ordinal(const PJRT_Api* api, PJRT_Client* client, int ordinal) {
  PJRT_Client_AddressableDevices_Args d{};
  d.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
  d.client = client;
  ok(api, api->PJRT_Client_AddressableDevices(&d), "PJRT_Client_AddressableDevices");
  for (size_t i = 0; i < d.num_addressable_devices; i++) {
    PJRT_Device_LocalHardwareId_Args h{};
    h.struct_size = PJRT_Device_LocalHardwareId_Args_STRUCT_SIZE;
    h.device = d.addressable_devices[i];
    ok(api, api->PJRT_Device_LocalHardwareId(&h), "PJRT_Device_LocalHardwareId");
    if (h.local_hardware_id == ordinal) return d.addressable_devices[i];
  }
  throw std::runtime_error("no PJRT device with local hardware id " + std::to_string(ordinal));
}

inline void event_await_destroy(const PJRT_Api* api, PJRT_Event* ev) {
  if (!ev) return;
  PJRT_Event_Await_Args a{};
  a.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  a.event = ev;
  PJRT_Error* e = api->PJRT_Event_Await(&a);
  PJRT_Event_Destroy_Args d{};
  d.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  d.event = ev;
  api->PJRT_Event_Destroy(&d);
  ok(api, e, "PJRT_Event_Await");
}

inline void buffer_destroy(const PJRT_Api* api, PJRT_Buffer* b) {
  if (!b) return;
  PJRT_Buffer_Destroy_Args d{};
  d.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  d.buffer = b;
  PJRT_Error* e = api->PJRT_Buffer_Destroy(&d);
  if (e) take_error(api, e);
}

inline void* buffer_ptr(const PJRT_Api* api, PJRT_Buffer* b) {
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args a{};
  a.struct_size = PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
  a.buffer = b;
  ok(api, api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&a), "PJRT_Buffer_OpaqueDeviceMemoryDataPointer");
  return a.device_memory_ptr;
}

// 同步上传（只在 create 时用）
inline PJRT_Buffer* from_host(const PJRT_Api* api, PJRT_Client* client, PJRT_Device* dev, const void* data,
                              PJRT_Buffer_Type t, const std::vector<int64_t>& dims) {
  PJRT_Client_BufferFromHostBuffer_Args a{};
  a.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  a.client = client;
  a.data = data;
  a.type = t;
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  a.device = dev;
  ok(api, api->PJRT_Client_BufferFromHostBuffer(&a), "PJRT_Client_BufferFromHostBuffer");
  event_await_destroy(api, a.done_with_host_buffer);
  PJRT_Buffer_ReadyEvent_Args r{};
  r.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
  r.buffer = a.buffer;
  ok(api, api->PJRT_Buffer_ReadyEvent(&r), "PJRT_Buffer_ReadyEvent");
  event_await_destroy(api, r.event);
  return a.buffer;
}

inline void noop_delete(void*, void*) {}

// 外部设备内存的 view。on_delete_callback 必须非空（第 1 步实验：空指针在销毁时 std::bad_function_call）。
inline PJRT_Buffer* view(const PJRT_Api* api, PJRT_Client* client, PJRT_Device* dev, void* ptr, PJRT_Buffer_Type t,
                         const std::vector<int64_t>& dims, intptr_t stream) {
  PJRT_Client_CreateViewOfDeviceBuffer_Args a{};
  a.struct_size = PJRT_Client_CreateViewOfDeviceBuffer_Args_STRUCT_SIZE;
  a.client = client;
  a.device_buffer_ptr = ptr;
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.element_type = t;
  a.device = dev;
  a.on_delete_callback = noop_delete;
  a.stream = stream;
  ok(api, api->PJRT_Client_CreateViewOfDeviceBuffer(&a), "PJRT_Client_CreateViewOfDeviceBuffer");
  return a.buffer;
}

inline PJRT_Error* execute(const PJRT_Api* api, PJRT_LoadedExecutable* exe, PJRT_Buffer* const* args, size_t nargs,
                           PJRT_Buffer** outs) {
  PJRT_ExecuteOptions o{};
  o.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  PJRT_Buffer* const* arg_list = args;
  PJRT_Buffer** out_list = outs;
  PJRT_LoadedExecutable_Execute_Args e{};
  e.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  e.executable = exe;
  e.options = &o;
  e.argument_lists = &arg_list;
  e.num_devices = 1;
  e.num_args = nargs;
  e.output_lists = &out_list;
  return api->PJRT_LoadedExecutable_Execute(&e);
}

}  // namespace pjrtu
