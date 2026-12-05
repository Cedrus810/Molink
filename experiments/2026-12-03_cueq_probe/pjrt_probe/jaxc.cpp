// 构建期工具：StableHLO 文本 -> PJRT（GPU）编译 -> PJRT_Executable_Serialize -> .pjrt 文件。
// docs/JAX_MLP_DESIGN.md §3.1。产物与插件版本、GPU 架构绑定；身份写进 <out>.json（不用 hash）。
// 用法: jaxc <plugin.so> <model.mlir> <compile_options.pb> <out.pjrt> [cueq_plans.txt]
#include <cuda.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

#include "cueq_loader.h"
#include "pjrt_util.h"

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) try {
  if (argc != 5 && argc != 6) {
    std::fprintf(stderr, "usage: %s plugin.so model.mlir compile_options.pb out.pjrt [cueq_plans.txt]\n", argv[0]);
    return 2;
  }
  const std::string plugin = argv[1], mlir = slurp(argv[2]), opts = slurp(argv[3]), out = argv[4];
  pjrtu::Api A = pjrtu::load(plugin);
  const PJRT_Api* api = A.api;
  PJRT_Client* client = pjrtu::client_create(api);

  cueq::Loaded cueq_loaded;
  if (argc == 6) {
    cueq_loaded = cueq::load_and_replay(argv[5]);
    cueq::register_uniform_1d(A, cueq_loaded.ops_jax);
  }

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
  pjrtu::ok(api, api->PJRT_Client_Compile(&c), "PJRT_Client_Compile");

  PJRT_LoadedExecutable_GetExecutable_Args g{};
  g.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
  g.loaded_executable = c.executable;
  pjrtu::ok(api, api->PJRT_LoadedExecutable_GetExecutable(&g), "GetExecutable");
  PJRT_Executable_Serialize_Args s{};
  s.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE;
  s.executable = g.executable;
  pjrtu::ok(api, api->PJRT_Executable_Serialize(&s), "PJRT_Executable_Serialize");
  {
    std::ofstream f(out, std::ios::binary);
    f.write(s.serialized_bytes, (std::streamsize)s.serialized_bytes_size);
    if (!f) throw std::runtime_error("cannot write " + out);
  }

  // 身份：插件 API 版本 + 设备名 + compute capability（反序列化时由 PJRT 自己再查一遍）
  CUdevice dev;
  char name[256] = {0};
  int ma = 0, mi = 0;
  cuInit(0);
  cuDeviceGet(&dev, 0);
  cuDeviceGetName(name, sizeof name, dev);
  cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  {
    std::ofstream f(out + ".json");
    f << "{\"pjrt_api\": \"" << api->pjrt_api_version.major_version << "." << api->pjrt_api_version.minor_version
      << "\", \"device\": \"" << name << "\", \"compute_capability\": \"" << ma << "." << mi
      << "\", \"plugin\": \"" << plugin << "\", \"bytes\": " << s.serialized_bytes_size;
    if (argc == 6) {
      f << ", \"handle_mode\": \"stable\", \"custom_calls\": [{"
        << "\"target\": \"uniform_1d_cuda\", \"api_version\": 1, "
        << "\"symbol\": \"execute_uniform_1d_cuda_handler\", "
        << "\"library\": \"" << cueq_loaded.record.ops_jax << "\"}]";
    }
    f << "}\n";
  }
  std::printf("wrote %s (%zu bytes) for %s sm_%d%d, PJRT %d.%d\n", out.c_str(), s.serialized_bytes_size, name, ma,
              mi, api->pjrt_api_version.major_version, api->pjrt_api_version.minor_version);
  std::fflush(stdout);
  std::_Exit(0);
} catch (const std::exception& e) {
  std::fprintf(stderr, "jaxc: %s\n", e.what());
  return 1;
}
