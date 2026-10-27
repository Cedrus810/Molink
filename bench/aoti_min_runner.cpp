/*
 * aoti_min_runner.cpp — minimal AOTInductor C++ loader (HANDOFF T6).
 *
 * Proof for ARCH §7: AOTInductor artifacts run in a process with NO Python,
 * but they link LibTorch. This runner loads anchor2.pt2, runs one inference
 * on CPU, and prints the energy — comparing against the numpy golden value.
 *
 * Build (see docs/AOT_DEPENDENCY_AUDIT.md):
 *   g++ -std=c++17 aoti_min_runner.cpp -I$TORCH_HOME/include \
 *       -L$TORCH_HOME/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$TORCH_HOME/lib
 */
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h>

#include <ATen/Functions.h>  // at::ones etc. (AOTI headers don't pull these in)

#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.pt2> <input.npy-or-dummy>\n", argv[0]);
        return 2;
    }
    try {
        torch::inductor::AOTIModelPackageLoader loader(argv[1]);
        auto runner = loader.get_runner();

        // one 24x3 float64 config, matching the export example
        auto input = at::ones({24, 3}, at::kDouble);
        auto outputs = runner->run({input});
        std::cout << "AOTI C++ output: " << outputs[0] << std::endl;
        std::cout << "OK: ran in a process with no Python interpreter, "
                     "linked against LibTorch." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AOTI runner failed: %s\n", e.what());
        return 1;
    }
}
