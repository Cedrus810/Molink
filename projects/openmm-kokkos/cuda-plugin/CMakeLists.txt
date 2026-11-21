# CUDA 平台插件子工程: 用 Kokkos CUDA 安装的 nvcc_wrapper 编译器构建。
# Kokkos 5.x CUDA 后端一个安装只含一个 GPU 架构(P0-1 实测),
# 通过 KOKKOS_CUDA_DIR 指向对应前缀切换 sm_75 / sm_86 / sm_120。
cmake_minimum_required(VERSION 3.16)
project(OpenMMMOLINKCuda CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(OPENMM_DIR "$ENV{OPENMM_DIR}" CACHE PATH "openmm_dev prefix")
set(KOKKOS_CUDA_DIR "" CACHE PATH "Kokkos CUDA install prefix (single arch)")
if(NOT OPENMM_DIR OR NOT KOKKOS_CUDA_DIR)
    message(FATAL_ERROR "Set OPENMM_DIR and KOKKOS_CUDA_DIR (e.g. third_party/kokkos-install-cuda-sm75).")
endif()

find_library(OPENMM_LIBRARY OpenMM PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
find_library(CUDA_DRIVER_LIBRARY cuda
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/lib/stubs ${OPENMM_DIR}/lib/stubs
          /usr/local/cuda/lib64/stubs /usr/lib64 /usr/lib
    NO_DEFAULT_PATH REQUIRED)
find_path(CUDA_INCLUDE_DIR cuda.h
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/include ${OPENMM_DIR}/include
          /usr/local/cuda/include
    NO_DEFAULT_PATH)

list(APPEND CMAKE_PREFIX_PATH ${KOKKOS_CUDA_DIR})
find_package(Kokkos REQUIRED)

# OpenMM 标准插件布局:
#   libOpenMMMOLINK.so            API 库(MOLINKForce/Impl + KokkosForce), 不依赖 CUDA 与 Kokkos, 应用直接链接;
#   plugins/libOpenMMMOLINKCuda.so  CUDA 平台 kernel(公共层 + 后端), 经 Platform::loadPluginsFromDirectory 装载。
# 应用不直接链接 libOpenMMCUDA: "链接 libOpenMMCUDA + loadPluginsFromDirectory" 的进程退出时
# double free(2026-10-28 用无 Kokkos 的最小程序复现, 见 results/P0-3/kasuga01/CONCLUSIONS.md)。
add_library(OpenMMMOLINK SHARED
    ../src/MOLINKForce.cpp
    ../src/MOLINKForceImpl.cpp
    ../src/MOLINKForceProxy.cpp
    ../src/KokkosForce.cpp)
target_include_directories(OpenMMMOLINK PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(OpenMMMOLINK PRIVATE ${OPENMM_LIBRARY})
set_target_properties(OpenMMMOLINK PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib" INSTALL_RPATH "${OPENMM_DIR}/lib")

add_library(OpenMMMOLINKCuda SHARED
    ../src/CudaCalcMOLINKForceKernel.cpp
    ../src/HostCalcMOLINKForceKernel.cpp
    ../src/backends/CudaBackends.cpp
    ../src/backends/KokkosRestraintCuda.cpp
    ../src/backends/NativeRestraintCuda.cpp
    ../src/backends/AbiToolSCuda.cpp
    ../src/backends/NeighborPairsCuda.cpp
    ../src/registerCuda.cpp)
# MOLINK 模块 C ABI 头文件(molink/sdk/include/molink/abi.h), C ABI 后端用 dlopen 装载模块。
set(MOLINK_SDK_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../../sdk/include" CACHE PATH "molink sdk/include")
target_include_directories(OpenMMMOLINKCuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include ${CUDA_INCLUDE_DIR} ${MOLINK_SDK_INCLUDE})
target_link_libraries(OpenMMMOLINKCuda PRIVATE
    OpenMMMOLINK ${OPENMM_LIBRARY} ${OPENMM_CUDA_LIBRARY} ${CUDA_DRIVER_LIBRARY} Kokkos::kokkos ${CMAKE_DL_LIBS})
set_target_properties(OpenMMMOLINKCuda PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/plugins
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${OPENMM_DIR}/lib;${KOKKOS_CUDA_DIR}/lib"
    INSTALL_RPATH "${OPENMM_DIR}/lib;${KOKKOS_CUDA_DIR}/lib")

# P1-4 GPU 三方对拍(Reference CEF / CUDA CEF / CUDA KokkosForce = MOLINKForce("kokkos.restraint")), GPU 节点运行。
# 只链接 API 库; CUDA kernel 经插件目录装载(与真实应用同一通道)。
add_executable(test_kokkos_force_cuda ../tests/test_kokkos_force_cuda.cpp)
target_include_directories(test_kokkos_force_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_kokkos_force_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_kokkos_force_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_kokkos_force_cuda OpenMMMOLINKCuda)
set_target_properties(test_kokkos_force_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# 全局参数(2026-11-02): kokkos.restraint 的 "scale" 槽绑定 Context 参数, 对照带同名全局参数的 CEF; GPU 节点运行。
add_executable(test_molink_globals_cuda ../tests/test_molink_globals_cuda.cpp)
target_include_directories(test_molink_globals_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_molink_globals_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_molink_globals_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_molink_globals_cuda OpenMMMOLINKCuda)
set_target_properties(test_molink_globals_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# 通用 C ABI 装载器 abi.module 的验收(docs/ABI_MODULE_LOADER_DESIGN.md §4 步 3), 被测模块 sdk/examples/abi_probe。
add_executable(test_abi_module_cuda ../tests/test_abi_module_cuda.cpp)
target_include_directories(test_abi_module_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_abi_module_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_abi_module_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_abi_module_cuda OpenMMMOLINKCuda)
set_target_properties(test_abi_module_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# 邻居表(docs/NEIGHBOR_LIST_DESIGN.md): abi_probe 的对势, 邻居表 vs 全部对暴力枚举, 逐位相等。
add_executable(test_neighbor_pairs_cuda ../tests/test_neighbor_pairs_cuda.cpp)
target_include_directories(test_neighbor_pairs_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_neighbor_pairs_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_neighbor_pairs_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_neighbor_pairs_cuda OpenMMMOLINKCuda)
set_target_properties(test_neighbor_pairs_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# 一个 Force 挂多个模块(docs/MULTI_MODULE_FORCE_DESIGN.md §4): 4 个模块一个 Force vs 4 个 Force, 力逐位相同。
add_executable(test_multi_module_cuda ../tests/test_multi_module_cuda.cpp)
target_include_directories(test_multi_module_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_multi_module_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_multi_module_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_multi_module_cuda OpenMMMOLINKCuda)
set_target_properties(test_multi_module_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# MOLINKForce 的 XML 序列化(src/MOLINKForceProxy.cpp): 存 -> 读 -> 再存、字段、读回后数值逐位相同。
add_executable(test_molink_serialization_cuda ../tests/test_molink_serialization_cuda.cpp)
target_include_directories(test_molink_serialization_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_molink_serialization_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_molink_serialization_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(test_molink_serialization_cuda OpenMMMOLINKCuda)
set_target_properties(test_molink_serialization_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# 实验(2026-11-02, §3.9): openmm-ES 的 φ/ψ C ABI 模块经 MOLINKForce("abi.module") 端到端, 对照 CustomTorsionForce; 只报数。
add_executable(exp_abi_module_cuda ../tests/exp_abi_module_cuda.cpp)
target_include_directories(exp_abi_module_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(exp_abi_module_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(exp_abi_module_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(exp_abi_module_cuda OpenMMMOLINKCuda)
set_target_properties(exp_abi_module_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# M3 GPU 三方对拍(Reference CEF / CUDA CEF / CUDA MOLINKForce("abi.tool_s")), GPU 节点运行。
# Tool S 模块另行构建(sdk/examples/tool_s, -DMOLINK_WITH_CUDA=ON); 路径可用环境变量 MOLINK_TOOL_S_CUDA_LIB 覆盖。
set(MOLINK_TOOL_S_CUDA_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/tool_s/libmolink_tool_s_cuda.so"
    CACHE FILEPATH "Tool S CUDA module (.so)")
add_executable(test_tool_s_cuda ../tests/test_tool_s_cuda.cpp)
target_include_directories(test_tool_s_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_tool_s_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_tool_s_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins"
    MOLINK_TOOL_S_CUDA_LIB="${MOLINK_TOOL_S_CUDA_LIB}")
add_dependencies(test_tool_s_cuda OpenMMMOLINKCuda)
set_target_properties(test_tool_s_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# M4: 后端任务声明 -> MOLINK IR JSON(只用 API 库, 不需要 GPU)。
add_executable(molink_backend_tasks ../src/molink_backend_tasks.cpp)
target_include_directories(molink_backend_tasks PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(molink_backend_tasks PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
set_target_properties(molink_backend_tasks PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# M4 GPU 对照: 按 MOLINK 计划执行 vs 后端手写顺序(数值逐位一致、调度开销、非法顺序被拒)。
add_executable(test_m4_plan_cuda ../tests/test_m4_plan_cuda.cpp)
target_include_directories(test_m4_plan_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(test_m4_plan_cuda PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(test_m4_plan_cuda PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins"
    MOLINK_TOOL_S_CUDA_LIB="${MOLINK_TOOL_S_CUDA_LIB}")
add_dependencies(test_m4_plan_cuda OpenMMMOLINKCuda)
set_target_properties(test_m4_plan_cuda PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# P0-3 互操作实验程序(GPU 节点运行): 采集 Go/No-Go 证据 A-D。
add_executable(interop_experiments ../src/interop_experiments.cpp)
target_include_directories(interop_experiments PRIVATE
    ${OPENMM_DIR}/include ${CUDA_INCLUDE_DIR})
target_link_libraries(interop_experiments PRIVATE
    ${OPENMM_LIBRARY} ${OPENMM_CUDA_LIBRARY} ${CUDA_DRIVER_LIBRARY} Kokkos::kokkos)
set_target_properties(interop_experiments PROPERTIES BUILD_RPATH "${OPENMM_DIR}/lib;${KOKKOS_CUDA_DIR}/lib")

# P1-4 基准: 挂/不挂约束插件的 µs/step 对照(只链接 API 库, kernel 经插件目录装载)。
add_executable(bench_kokkos_force ../benchmarks/bench_kokkos_force.cpp)
target_include_directories(bench_kokkos_force PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include)
target_link_libraries(bench_kokkos_force PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
target_compile_definitions(bench_kokkos_force PRIVATE
    KOKKOS_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_dependencies(bench_kokkos_force OpenMMMOLINKCuda)
set_target_properties(bench_kokkos_force PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")

# Python 包装(SWIG, docs/ABI_MODULE_LOADER_DESIGN.md §2.6 A): 构建目录里的 molinkforce.py + _molinkforce.so,
# 经 PYTHONPATH 使用, 不装进 Python 环境。默认不构建(要 swig 与 Python 头文件; openmm_dev 里都有)。
option(MOLINK_PYTHON "Build the SWIG Python wrapper of MOLINKForce" OFF)
if(MOLINK_PYTHON)
    find_program(SWIG_EXECUTABLE swig PATHS ${OPENMM_DIR}/bin NO_DEFAULT_PATH REQUIRED)
    set(MOLINK_PYTHON_INCLUDE "${OPENMM_DIR}/include/python3.12" CACHE PATH "Python.h directory")
    set(MOLINK_NUMPY_INCLUDE "${OPENMM_DIR}/lib/python3.12/site-packages/numpy/_core/include" CACHE PATH
        "numpy/arrayobject.h directory (OpenMM's swig typemaps use the numpy C API)")
    set(MOLINK_SWIG_DIR "${CMAKE_CURRENT_BINARY_DIR}/python")
    add_custom_command(
        OUTPUT ${MOLINK_SWIG_DIR}/molinkforce_wrap.cxx ${MOLINK_SWIG_DIR}/molinkforce.py
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MOLINK_SWIG_DIR}
        COMMAND ${SWIG_EXECUTABLE} -python -c++ -I${OPENMM_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR}/../src
                -outdir ${MOLINK_SWIG_DIR} -o ${MOLINK_SWIG_DIR}/molinkforce_wrap.cxx
                ${CMAKE_CURRENT_SOURCE_DIR}/../python/molinkforce.i
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../python/molinkforce.i ${CMAKE_CURRENT_SOURCE_DIR}/../src/MOLINKForce.h)
    add_library(_molinkforce MODULE ${MOLINK_SWIG_DIR}/molinkforce_wrap.cxx)
    target_include_directories(_molinkforce PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src ${OPENMM_DIR}/include ${MOLINK_PYTHON_INCLUDE} ${MOLINK_NUMPY_INCLUDE})
    target_link_libraries(_molinkforce PRIVATE OpenMMMOLINK ${OPENMM_LIBRARY})
    set_target_properties(_molinkforce PROPERTIES PREFIX "" SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY ${MOLINK_SWIG_DIR}
        BUILD_RPATH "${OPENMM_DIR}/lib;${CMAKE_CURRENT_BINARY_DIR}")
endif()

# 过渡方案: LD_PRELOAD 的 primary-context shim(让 OpenMM 用设备 primary context, 见 src/shim/primary_ctx_shim.cpp)。
add_library(primary_ctx_shim SHARED ../src/shim/primary_ctx_shim.cpp)
target_include_directories(primary_ctx_shim PRIVATE ${CUDA_INCLUDE_DIR})
target_link_libraries(primary_ctx_shim PRIVATE ${CMAKE_DL_LIBS})
