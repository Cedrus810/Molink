#pragma once

#include <cuda.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pjrt_util.h"

namespace cueq {

constexpr size_t kArrayCount = 14;

inline const char* array_name(size_t i) {
  static const char* names[kArrayCount] = {
      "batch_sizes",          "buffer_batch_dim",   "buffer_num_segments",
      "buffer_segments_dim",  "index_configuration", "index_extent",
      "buffer_dtype",         "operation_num_operands", "operation_buffers",
      "operation_num_paths",  "operation_start_indices", "operation_start_coeffs",
      "path_indices",         "path_coefficients",
  };
  return names[i];
}

struct Array {
  std::vector<int64_t> values;
};

struct Plan {
  std::string name;
  std::array<int64_t, 5> scalars{};
  std::array<Array, kArrayCount> arrays;
  int64_t tail = 0;
  int64_t handle_at_export = 0;
};

struct Record {
  std::vector<std::string> preload;
  std::string ops_jax;
  std::vector<Plan> plans;
};

inline std::string trim(std::string s) {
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
      if (line != "CUEQ_B2_0 1") throw std::runtime_error("bad cueq record header");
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
      std::istringstream in(line.substr(5));
      Plan plan;
      int array_count = 0;
      in >> plan.name >> plan.scalars[0] >> plan.scalars[1] >> plan.scalars[2] >>
          plan.scalars[3] >> plan.scalars[4] >> plan.tail >> plan.handle_at_export >>
          array_count;
      if (!in || array_count != static_cast<int>(kArrayCount))
        throw std::runtime_error("malformed PLAN line: " + line);
      record.plans.push_back(std::move(plan));
      current = &record.plans.back();
      continue;
    }
    if (line.rfind("ARRAY ", 0) == 0) {
      if (!current) throw std::runtime_error("ARRAY before PLAN");
      std::istringstream in(line.substr(6));
      std::string name;
      int64_t length = -1;
      in >> name >> length;
      if (!in || length < 0) throw std::runtime_error("malformed ARRAY line: " + line);
      size_t index = kArrayCount;
      for (size_t i = 0; i < kArrayCount; ++i)
        if (name == array_name(i)) index = i;
      if (index == kArrayCount) throw std::runtime_error("unknown ARRAY " + name);
      if (!current->arrays[index].values.empty())
        throw std::runtime_error("duplicate ARRAY " + name);
      std::string rest;
      std::getline(in, rest);
      std::istringstream values(rest);
      for (int64_t i = 0; i < length; ++i) {
        int64_t value = 0;
        if (!(values >> value)) throw std::runtime_error("short ARRAY " + name);
        current->arrays[index].values.push_back(value);
      }
      continue;
    }
    if (line == "END_PLAN") {
      current = nullptr;
      continue;
    }
    throw std::runtime_error("unknown cueq record line: " + line);
  }
  if (!header || record.ops_jax.empty() || record.plans.empty())
    throw std::runtime_error("incomplete cueq record " + path);
  return record;
}

inline void* load_library(const std::string& path) {
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!handle) {
    const char* error = dlerror();
    throw std::runtime_error("dlopen " + path + " failed: " + (error ? error : "unknown"));
  }
  std::cout << "cueq: loaded " << path << "\n";
  return handle;
}

inline void* load_symbol(void* handle, const char* symbol) {
  dlerror();
  void* address = dlsym(handle, symbol);
  const char* error = dlerror();
  if (error || !address)
    throw std::runtime_error(std::string("dlsym ") + symbol + " failed: " +
                             (error ? error : "null"));
  return address;
}

using CompileUniform1D = int64_t (*)(
    const char*, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
    int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
    int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t, int64_t*, int64_t,
    int64_t*, int64_t, int64_t*, int64_t, int64_t);

struct Loaded {
  Record record;
  void* ops = nullptr;
  void* ops_jax = nullptr;
  std::vector<int64_t> handles;
};

inline Loaded load_and_replay(const std::string& record_path) {
  Loaded loaded;
  loaded.record = read_record(record_path);
  for (const auto& path : loaded.record.preload) loaded.ops = load_library(path);
  loaded.ops_jax = load_library(loaded.record.ops_jax);
  auto compile = reinterpret_cast<CompileUniform1D>(
      load_symbol(loaded.ops_jax, "compile_uniform_1d_ctypes"));

  CUdevice device = 0;
  CUcontext context = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(context) != CUDA_SUCCESS)
    throw std::runtime_error("failed to initialize CUDA primary context");

  for (size_t i = 0; i < loaded.record.plans.size(); ++i) {
    Plan plan = loaded.record.plans[i];
    const auto start = std::chrono::steady_clock::now();
    int64_t handle = compile(
        plan.name.c_str(), plan.scalars[0], plan.scalars[1], plan.scalars[2],
        plan.scalars[3], plan.scalars[4],
        plan.arrays[0].values.data(), static_cast<int64_t>(plan.arrays[0].values.size()),
        plan.arrays[1].values.data(), static_cast<int64_t>(plan.arrays[1].values.size()),
        plan.arrays[2].values.data(), static_cast<int64_t>(plan.arrays[2].values.size()),
        plan.arrays[3].values.data(), static_cast<int64_t>(plan.arrays[3].values.size()),
        plan.arrays[4].values.data(), static_cast<int64_t>(plan.arrays[4].values.size()),
        plan.arrays[5].values.data(), static_cast<int64_t>(plan.arrays[5].values.size()),
        plan.arrays[6].values.data(), static_cast<int64_t>(plan.arrays[6].values.size()),
        plan.arrays[7].values.data(), static_cast<int64_t>(plan.arrays[7].values.size()),
        plan.arrays[8].values.data(), static_cast<int64_t>(plan.arrays[8].values.size()),
        plan.arrays[9].values.data(), static_cast<int64_t>(plan.arrays[9].values.size()),
        plan.arrays[10].values.data(), static_cast<int64_t>(plan.arrays[10].values.size()),
        plan.arrays[11].values.data(), static_cast<int64_t>(plan.arrays[11].values.size()),
        plan.arrays[12].values.data(), static_cast<int64_t>(plan.arrays[12].values.size()),
        plan.arrays[13].values.data(), static_cast<int64_t>(plan.arrays[13].values.size()),
        plan.tail);
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    loaded.handles.push_back(handle);
    std::cout << "cueq: plan " << i << " name=" << plan.name
              << " handle_at_export=" << plan.handle_at_export
              << " handle_replay=" << handle << " replay_seconds=" << seconds << "\n";
    if (handle != plan.handle_at_export)
      throw std::runtime_error("cueq handle mismatch for plan " + std::to_string(i) +
                               ": exported " + std::to_string(plan.handle_at_export) +
                               ", replayed " + std::to_string(handle));
  }
  return loaded;
}

inline void register_uniform_1d(const pjrtu::Api& api, void* ops_jax) {
  if (!api.gpu_custom_call)
    throw std::runtime_error("PJRT plugin has no Gpu_Custom_Call extension");
  void* handler = load_symbol(ops_jax, "execute_uniform_1d_cuda_handler");
  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  args.function_name = "uniform_1d_cuda";
  args.function_name_size = sizeof("uniform_1d_cuda") - 1;
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = handler;
  args.traits = 0;
  pjrtu::ok(api.api, api.gpu_custom_call->custom_call(&args),
            "PJRT_Gpu_Register_Custom_Call(uniform_1d_cuda)");
  std::cout << "cueq: registered uniform_1d_cuda api_version=1\n";
}

}  // namespace cueq
