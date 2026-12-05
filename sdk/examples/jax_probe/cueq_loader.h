// cuEquivariance uniform_1d 的运行库装载、plan 回放与 PJRT 注册：jaxc 与 jax_mlp 模块共用
// （docs/DESIGN_2026-12-03_CUEQ_ROUTE_B.md §5.3；由 experiments/2026-12-03_cueq_probe/pjrt_probe/cueq_loader.h 转正）。
//
// plan 记录（molink.jaxmlp.export --custom-call-lib cueq 写出的 cueq_plans.txt，文本）：
//   MOLINK_CUEQ_PLANS 1            （旧实验头 CUEQ_B2_0 1 也接受）
//   PRELOAD <绝对路径>             按序预载：nvrtc、cublasLt、cublas、libcue_ops.so
//   OPS_JAX <绝对路径>             libcue_ops_jax.so（compile_uniform_1d_ctypes 与 FFI handler）
//   PLAN <name> <5 个标量> <tail> <handle_at_export> 14
//   ARRAY <名字> <长度> <int64 …>   ×14
//   END_PLAN
//
// 相对实验版的改动（2026-12-03 验收发现）：
//   1. 回放在调用方给定设备的 primary context 下做（实验版固定 0 号卡），做完恢复调用线程原来的 context；
//   2. 预载前先按文件名（SONAME）用 RTLD_NOLOAD 找进程里已有的同名库，有就复用，避免同一进程出现两份 libnvrtc.so.12 等；
//   3. 同一 PJRT_Api 上 uniform_1d_cuda 只注册一次。
// handle：B2-0/验收实测为进程内按首次编译顺序分配、按参数去重的下标。同一进程重复回放同一组 plan 得到同样的 handle；
// 进程里先编过别的 uniform_1d plan 时 handle 会错位，这里报错（不回退：handle 不同则 .pjrt 里写死的 handle 指向别的 plan）。
#pragma once

#include <cuda.h>
#include <dlfcn.h>
#include <link.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pjrt_util.h"

namespace cueq {

constexpr size_t kArrayCount = 14;
constexpr const char* kTarget = "uniform_1d_cuda";
constexpr const char* kHandlerSymbol = "execute_uniform_1d_cuda_handler";

inline const char* array_name(size_t i) {
  static const char* names[kArrayCount] = {
      "batch_sizes",          "buffer_batch_dim",        "buffer_num_segments",
      "buffer_segments_dim",  "index_configuration",     "index_extent",
      "buffer_dtype",         "operation_num_operands",  "operation_buffers",
      "operation_num_paths",  "operation_start_indices", "operation_start_coeffs",
      "path_indices",         "path_coefficients",
  };
  return names[i];
}

struct Plan {
  std::string name;
  std::array<int64_t, 5> scalars{};
  std::array<std::vector<int64_t>, kArrayCount> arrays;
  std::array<bool, kArrayCount> seen{};
  int64_t tail = 0;
  int64_t handle_at_export = 0;
};

struct Record {
  std::vector<std::string> preload;
  std::string ops_jax;
  std::vector<Plan> plans;
};

inline std::string trim(const std::string& s) {
  const size_t first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const size_t last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

inline Record read_record(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open cueq record " + path);
  Record record;
  std::string line;
  bool header = false;
  Plan* current = nullptr;
  while (std::getline(file, line)) {
    line = trim(line);
    if (line.empty()) continue;
    if (!header) {
      if (line != "MOLINK_CUEQ_PLANS 1" && line != "CUEQ_B2_0 1")
        throw std::runtime_error("bad cueq record header in " + path + ": " + line);
      header = true;
      continue;
    }
    if (line.rfind("PRELOAD ", 0) == 0) {
      record.preload.push_back(line.substr(8));
      continue;
    }
    if (line.rfind("OPS_JAX ", 0) == 0) {
      record.ops_jax = line.substr(8);
      continue;
    }
    if (line.rfind("PLAN ", 0) == 0) {
      if (current) throw std::runtime_error("PLAN without END_PLAN in " + path);
      std::istringstream in(line.substr(5));
      Plan plan;
      int array_count = 0;
      in >> plan.name >> plan.scalars[0] >> plan.scalars[1] >> plan.scalars[2] >> plan.scalars[3] >>
          plan.scalars[4] >> plan.tail >> plan.handle_at_export >> array_count;
      if (!in || array_count != static_cast<int>(kArrayCount))
        throw std::runtime_error("malformed PLAN line: " + line);
      record.plans.push_back(std::move(plan));
      current = &record.plans.back();
      continue;
    }
    if (line.rfind("ARRAY ", 0) == 0) {
      if (!current) throw std::runtime_error("ARRAY before PLAN in " + path);
      std::istringstream in(line.substr(6));
      std::string name;
      int64_t length = -1;
      in >> name >> length;
      if (!in || length < 0) throw std::runtime_error("malformed ARRAY line: " + line.substr(0, 80));
      size_t index = kArrayCount;
      for (size_t i = 0; i < kArrayCount; ++i)
        if (name == array_name(i)) index = i;
      if (index == kArrayCount) throw std::runtime_error("unknown ARRAY " + name);
      if (current->seen[index]) throw std::runtime_error("duplicate ARRAY " + name);
      current->seen[index] = true;
      auto& values = current->arrays[index];
      values.reserve(static_cast<size_t>(length));
      for (int64_t i = 0; i < length; ++i) {
        int64_t value = 0;
        if (!(in >> value)) throw std::runtime_error("short ARRAY " + name);
        values.push_back(value);
      }
      std::string extra;
      if (in >> extra) throw std::runtime_error("too many values in ARRAY " + name);
      continue;
    }
    if (line == "END_PLAN") {
      if (!current) throw std::runtime_error("END_PLAN without PLAN in " + path);
      for (size_t i = 0; i < kArrayCount; ++i)
        if (!current->seen[i])
          throw std::runtime_error("plan " + current->name + " misses ARRAY " + array_name(i));
      current = nullptr;
      continue;
    }
    throw std::runtime_error("unknown cueq record line: " + line.substr(0, 80));
  }
  if (!header || current || record.ops_jax.empty() || record.plans.empty())
    throw std::runtime_error("incomplete cueq record " + path);
  return record;
}

inline std::string loaded_path(void* handle) {
  link_map* lm = nullptr;
  if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) == 0 && lm && lm->l_name) return lm->l_name;
  return "?";
}

// 同 SONAME（取文件名）已在进程里就复用（提升为 RTLD_GLOBAL），否则按绝对路径装。返回 (句柄, 实际文件, 是否复用)。
struct Lib {
  void* handle = nullptr;
  std::string file;
  bool reused = false;
};

inline Lib load_library(const std::string& path) {
  Lib lib;
  const std::string base = path.substr(path.rfind('/') + 1);
  lib.handle = dlopen(base.c_str(), RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
  if (lib.handle) {
    lib.reused = true;
  } else {
    lib.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!lib.handle) {
      const char* error = dlerror();
      throw std::runtime_error("dlopen " + path + " failed: " + (error ? error : "unknown"));
    }
  }
  lib.file = loaded_path(lib.handle);
  return lib;
}

inline void* load_symbol(void* handle, const char* symbol, const std::string& library) {
  dlerror();
  void* address = dlsym(handle, symbol);
  const char* error = dlerror();
  if (error || !address)
    throw std::runtime_error(std::string("dlsym ") + symbol + " in " + library + " failed: " + (error ? error : "null"));
  return address;
}

inline void cu_check(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string("cueq: ") + what + ": " + (s ? s : "?"));
  }
}

using CompileUniform1D = int64_t (*)(const char*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t*, int64_t,
                                     int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
                                     int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
                                     int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
                                     int64_t*, int64_t, int64_t);

struct Loaded {
  Record record;
  void* ops_jax = nullptr;
  std::vector<Lib> libs;  // 预载库 + ops_jax，按装载顺序
  std::vector<int64_t> handles;
  std::vector<double> replay_seconds;
};

inline std::mutex& replay_mutex() {
  static std::mutex m;
  return m;
}

// 读记录、预载库、在 device 的 primary context 下按序回放全部 plan，逐个核对 handle。
// primary context 的引用一直持有到进程结束（plan 编译可能把 kernel 装进该 context，不能让它被销毁）。
inline Loaded load_and_replay(const std::string& record_path, CUdevice device, bool verbose) {
  Loaded loaded;
  loaded.record = read_record(record_path);
  for (const auto& path : loaded.record.preload) loaded.libs.push_back(load_library(path));
  loaded.libs.push_back(load_library(loaded.record.ops_jax));
  loaded.ops_jax = loaded.libs.back().handle;
  auto compile = reinterpret_cast<CompileUniform1D>(
      load_symbol(loaded.ops_jax, "compile_uniform_1d_ctypes", loaded.record.ops_jax));
  if (verbose)
    for (const Lib& lib : loaded.libs)
      std::fprintf(stderr, "[cueq] %s %s\n", lib.reused ? "reuse " : "loaded", lib.file.c_str());

  std::lock_guard<std::mutex> lock(replay_mutex());
  cu_check(cuInit(0), "cuInit");
  CUcontext previous = nullptr;
  cu_check(cuCtxGetCurrent(&previous), "cuCtxGetCurrent");
  static std::set<CUdevice> retained;
  CUcontext primary = nullptr;
  cu_check(cuDevicePrimaryCtxRetain(&primary, device), "cuDevicePrimaryCtxRetain");
  if (!retained.insert(device).second) cuDevicePrimaryCtxRelease(device);  // 每个设备只留一份引用
  cu_check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)");
  try {
    for (size_t i = 0; i < loaded.record.plans.size(); ++i) {
      Plan& plan = loaded.record.plans[i];
      auto& a = plan.arrays;
      auto n = [&](size_t k) { return static_cast<int64_t>(a[k].size()); };
      const auto start = std::chrono::steady_clock::now();
      const int64_t handle = compile(
          plan.name.c_str(), plan.scalars[0], plan.scalars[1], plan.scalars[2], plan.scalars[3], plan.scalars[4],
          a[0].data(), n(0), a[1].data(), n(1), a[2].data(), n(2), a[3].data(), n(3), a[4].data(), n(4), a[5].data(),
          n(5), a[6].data(), n(6), a[7].data(), n(7), a[8].data(), n(8), a[9].data(), n(9), a[10].data(), n(10),
          a[11].data(), n(11), a[12].data(), n(12), a[13].data(), n(13), plan.tail);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      loaded.handles.push_back(handle);
      loaded.replay_seconds.push_back(seconds);
      if (verbose)
        std::fprintf(stderr, "[cueq] plan %zu %s device %d handle_at_export %lld replayed %lld (%.3f s)\n", i,
                     plan.name.c_str(), (int)device, (long long)plan.handle_at_export, (long long)handle, seconds);
      if (handle != plan.handle_at_export)
        throw std::runtime_error(
            "cueq handle mismatch for plan " + std::to_string(i) + " (" + plan.name + "): exported " +
            std::to_string(plan.handle_at_export) + ", replayed " + std::to_string(handle) +
            " (" + record_path + "). uniform_1d handles are per-process indices in first-compile order: either this "
            "process compiled other uniform_1d plans first (e.g. another cueq model; load one cueq model per process), "
            "or the plans file does not belong to this export (re-export).");
    }
  } catch (...) {
    cuCtxSetCurrent(previous);
    throw;
  }
  cu_check(cuCtxSetCurrent(previous), "cuCtxSetCurrent(restore)");
  return loaded;
}

// 经 PJRT Gpu_Custom_Call 扩展注册 uniform_1d_cuda（typed FFI，api_version 1）。同一 PJRT_Api 只注册一次；
// 返回 true = 本次新注册，false = 已注册过。
inline bool register_uniform_1d(const pjrtu::Api& api, void* ops_jax, const std::string& ops_jax_path) {
  static std::mutex mutex;
  static std::set<const PJRT_Api*> done;
  std::lock_guard<std::mutex> lock(mutex);
  if (done.count(api.api)) return false;
  if (!api.gpu_custom_call)
    throw std::runtime_error("PJRT plugin (API " + std::to_string(api.api->pjrt_api_version.major_version) + "." +
                             std::to_string(api.api->pjrt_api_version.minor_version) +
                             ") has no Gpu_Custom_Call extension; cannot register " + kTarget);
  void* handler = load_symbol(ops_jax, kHandlerSymbol, ops_jax_path);
  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  args.function_name = kTarget;
  args.function_name_size = std::char_traits<char>::length(kTarget);
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = handler;
  args.traits = 0;
  pjrtu::ok(api.api, api.gpu_custom_call->custom_call(&args), "PJRT_Gpu_Register_Custom_Call(uniform_1d_cuda)");
  done.insert(api.api);
  return true;
}

}  // namespace cueq
