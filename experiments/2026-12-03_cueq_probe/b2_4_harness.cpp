#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "molink/abi.h"

namespace {

void cuda_ok(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(r));
}

template <typename T>
void read_vector(std::ifstream& in, std::vector<T>& out, size_t count) {
  out.resize(count);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
  if (!in) throw std::runtime_error("short reference.bin");
}

struct Reference {
  int32_t n_atoms = 0;
  std::vector<float> pos;
  double energy_ref = 0;
  std::vector<double> force_ref;
  double energy_naive32 = 0;
  std::vector<double> force_naive32;
};

Reference read_reference(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  Reference ref;
  in.read(reinterpret_cast<char*>(&ref.n_atoms), sizeof(ref.n_atoms));
  if (!in || ref.n_atoms <= 0) throw std::runtime_error("bad reference.n_atoms");
  const size_t n3 = static_cast<size_t>(ref.n_atoms) * 3;
  read_vector(in, ref.pos, n3);
  in.read(reinterpret_cast<char*>(&ref.energy_ref), sizeof(double));
  read_vector(in, ref.force_ref, n3);
  in.read(reinterpret_cast<char*>(&ref.energy_naive32), sizeof(double));
  read_vector(in, ref.force_naive32, n3);
  if (!in) throw std::runtime_error("short reference.bin");
  return ref;
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 6 || argc > 7) {
    std::cerr << "usage: " << argv[0]
              << " module.so plugin.so model_dir out_dir repeats [bad_plans]\n";
    return 2;
  }
  const std::string module_path = argv[1];
  const std::string plugin = argv[2];
  const std::string model_dir = argv[3];
  const std::string out_dir = argv[4];
  const int repeats = std::stoi(argv[5]);
  const bool bad_plans = argc == 7 && std::string(argv[6]) == "bad_plans";
  if (repeats < 5) throw std::runtime_error("repeats must be >= 5");

  Reference ref = read_reference(model_dir + "/reference.bin");
  const size_t n3 = static_cast<size_t>(ref.n_atoms) * 3;
  const size_t force_bytes = n3 * sizeof(float);

  cuda_ok(cuInit(0), "cuInit");
  CUdevice device = 0;
  cuda_ok(cuDeviceGet(&device, 0), "cuDeviceGet");
  CUcontext context = nullptr;
  cuda_ok(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
  cuda_ok(cuCtxSetCurrent(context), "cuCtxSetCurrent");

  CUdeviceptr d_pos = 0, d_forces = 0, d_energy = 0;
  cuda_ok(cuMemAlloc(&d_pos, force_bytes), "cuMemAlloc(pos)");
  cuda_ok(cuMemAlloc(&d_forces, force_bytes), "cuMemAlloc(forces)");
  cuda_ok(cuMemAlloc(&d_energy, sizeof(double)), "cuMemAlloc(energy)");
  cuda_ok(cuMemcpyHtoD(d_pos, ref.pos.data(), force_bytes), "cuMemcpyHtoD(pos)");
  CUstream stream = nullptr;
  cuda_ok(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");

  void* module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!module) throw std::runtime_error(std::string("dlopen module: ") + dlerror());
  auto create = reinterpret_cast<molink_status (*)(const molink_manifest_desc*, molink_module**)>(
      dlsym(module, "molink_module_create"));
  auto destroy = reinterpret_cast<molink_status (*)(molink_module*)>(dlsym(module, "molink_module_destroy"));
  auto bind = reinterpret_cast<molink_status (*)(molink_module*, const molink_buffer_map*)>(
      dlsym(module, "molink_module_bind_buffers"));
  auto enqueue = reinterpret_cast<molink_status (*)(molink_module*, molink_stream, const molink_event*,
                                                     size_t, molink_event*)>(
      dlsym(module, "molink_module_enqueue"));
  auto last_error = reinterpret_cast<const char* (*)(molink_module*)>(dlsym(module, "molink_module_last_error"));
  auto create_error = reinterpret_cast<const char* (*)()>(dlsym(module, "molink_module_create_error"));
  if (!create || !destroy || !bind || !enqueue || !last_error || !create_error)
    throw std::runtime_error("module missing ABI symbols");

  const std::string plans = model_dir + (bad_plans ? "/does_not_exist.plans.txt" : "/plans.txt");
  const std::string manifest =
      "{\"n_atoms\":" + std::to_string(ref.n_atoms) + ",\"config\":{" +
      "\"plugin\":\"" + json_escape(plugin) + "\"," +
      "\"executable\":\"" + json_escape(model_dir + "/model.pjrt") + "\"," +
      "\"weights\":\"" + json_escape(model_dir + "/weights.bin") + "\"," +
      "\"cueq_plans\":\"" + json_escape(plans) + "\"}}";
  molink_manifest_desc desc{manifest.c_str(), manifest.size(), "native_cuda", MOLINK_ABI_VERSION};
  molink_module* m = nullptr;
  molink_status status = create(&desc, &m);
  if (bad_plans) {
    const char* error = create_error();
    const std::string error_text = error ? error : "";
    const bool pass = status != MOLINK_OK && error_text.find("cannot open cueq record") != std::string::npos;
    std::ofstream out(out_dir + "/result.json");
    out << "{\"pass\":" << (pass ? "true" : "false") << ",\"status\":" << status
        << ",\"error\":\"" << json_escape(error_text) << "\"}\n";
    std::cout << "bad_plans status=" << status << " error=" << error_text << "\n";
    return pass ? 0 : 1;
  }
  if (status != MOLINK_OK) {
    const char* error = create_error();
    throw std::runtime_error(std::string("molink_module_create failed: ") +
                             (error ? error : "unknown"));
  }

  molink_buffer_slot slots[3] = {
      {"positions", reinterpret_cast<void*>(d_pos), force_bytes, MOLINK_LOC_DEVICE, MOLINK_ACCESS_READ},
      {"forces", reinterpret_cast<void*>(d_forces), force_bytes, MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
      {"energy", reinterpret_cast<void*>(d_energy), sizeof(double), MOLINK_LOC_DEVICE, MOLINK_ACCESS_WRITE},
  };
  molink_buffer_map map{slots, 3};
  status = bind(m, &map);
  if (status != MOLINK_OK) throw std::runtime_error(std::string("bind failed: ") + last_error(m));

  std::vector<double> energies;
  std::vector<std::vector<double>> forces;
  for (int i = 0; i < repeats; ++i) {
    status = enqueue(m, reinterpret_cast<molink_stream>(stream), nullptr, 0, nullptr);
    if (status != MOLINK_OK)
      throw std::runtime_error(std::string("enqueue failed: ") + last_error(m));
    cuda_ok(cuStreamSynchronize(stream), "cuStreamSynchronize");
    double energy = 0;
    std::vector<float> force_f32(n3);
    cuda_ok(cuMemcpyDtoH(&energy, d_energy, sizeof(double)), "cuMemcpyDtoH(energy)");
    cuda_ok(cuMemcpyDtoH(force_f32.data(), d_forces, force_bytes), "cuMemcpyDtoH(forces)");
    energies.push_back(energy);
    forces.emplace_back(force_f32.begin(), force_f32.end());
  }
  destroy(m);

  double noise_e = *std::max_element(energies.begin(), energies.end()) -
                   *std::min_element(energies.begin(), energies.end());
  double noise_f = 0;
  for (size_t i = 0; i < n3; ++i) {
    double lo = forces[0][i], hi = forces[0][i];
    for (const auto& f : forces) {
      lo = std::min(lo, f[i]);
      hi = std::max(hi, f[i]);
    }
    noise_f = std::max(noise_f, hi - lo);
  }
  const double energy_error = std::abs(energies[0] - ref.energy_ref);
  const double energy_baseline = std::abs(ref.energy_naive32 - ref.energy_ref);
  const double force_error = max_abs_diff(forces[0], ref.force_ref);
  const double force_baseline = max_abs_diff(ref.force_naive32, ref.force_ref);
  const bool finite = std::isfinite(energies[0]) &&
                      std::all_of(forces[0].begin(), forces[0].end(), [](double x) { return std::isfinite(x); });
  const bool energy_ok = energy_error <= 2.0 * std::max(energy_baseline, noise_e);
  const bool force_ok = force_error <= 2.0 * std::max(force_baseline, noise_f);
  const bool pass = energy_ok && force_ok && finite;

  std::ofstream out(out_dir + "/result.json");
  out << "{\"pass\":" << (pass ? "true" : "false") << ",\"checks\":{"
      << "\"energy\":" << (energy_ok ? "true" : "false") << ","
      << "\"force\":" << (force_ok ? "true" : "false") << ","
      << "\"finite\":" << (finite ? "true" : "false") << "},"
      << "\"repeats\":" << repeats << ","
      << "\"energy\":" << energies[0] << ","
      << "\"energy_error\":" << energy_error << ","
      << "\"energy_baseline\":" << energy_baseline << ","
      << "\"energy_noise\":" << noise_e << ","
      << "\"force_error\":" << force_error << ","
      << "\"force_baseline\":" << force_baseline << ","
      << "\"force_noise\":" << noise_f << "}\n";
  std::cout << "B2-4 pass=" << pass << " energy_error=" << energy_error
            << " force_error=" << force_error << " noise_e=" << noise_e
            << " noise_f=" << noise_f << "\n";

  std::ofstream force_out(out_dir + "/forces.bin", std::ios::binary);
  force_out.write(reinterpret_cast<const char*>(forces[0].data()), n3 * sizeof(double));
  std::ofstream energy_out(out_dir + "/energy.txt");
  energy_out << energies[0] << "\n";

  cuda_ok(cuMemFree(d_pos), "cuMemFree(pos)");
  cuda_ok(cuMemFree(d_forces), "cuMemFree(forces)");
  cuda_ok(cuMemFree(d_energy), "cuMemFree(energy)");
  cuda_ok(cuStreamDestroy(stream), "cuStreamDestroy");
  cuda_ok(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  return pass ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "b2_4_harness: " << e.what() << "\n";
  return 1;
}
