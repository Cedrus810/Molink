cmake_minimum_required(VERSION 3.16)
project(OpenMMMOLINK CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenMM 安装前缀: openmm_dev 环境(只读, 绝不向其安装任何东西)。
set(OPENMM_DIR "$ENV{OPENMM_DIR}" CACHE PATH "openmm_dev prefix")
if(NOT OPENMM_DIR)
    message(FATAL_ERROR "Set OPENMM_DIR to the openmm_dev prefix (source env.sh first).")
endif()

find_library(OPENMM_LIBRARY OpenMM PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
# CUDA 平台库经运行时 dlopen 注册(Platform::loadPluginsFromDirectory), smoke 不直接链接它;
# 此处仅定位并缓存变量, P0-3/P1 直接调 driver API 的代码会链接它。
find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA PATHS ${OPENMM_DIR}/lib NO_DEFAULT_PATH REQUIRED)
# 链接期用 env 内 driver stub 即可; 真实 libcuda.so.1 由 GPU 节点驱动提供(登录节点缺它是预期)。
find_library(CUDA_DRIVER_LIBRARY cuda
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/lib/stubs ${OPENMM_DIR}/lib/stubs
          /usr/local/cuda/lib64/stubs /usr/local/cuda/lib /usr/lib64 /usr/lib
    NO_DEFAULT_PATH REQUIRED)
find_path(CUDA_INCLUDE_DIR cuda.h
    PATHS ${OPENMM_DIR}/targets/x86_64-linux/include ${OPENMM_DIR}/include
          /usr/local/cuda/include
    NO_DEFAULT_PATH)

find_package(Threads REQUIRED)

# ---- Kokkos host 后端(Serial/OpenMP, 项目内前缀) ----
set(KOKKOS_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kokkos-install-host"
    CACHE PATH "Kokkos host install prefix")
list(APPEND CMAKE_PREFIX_PATH ${KOKKOS_HOST_DIR})
find_package(Kokkos REQUIRED)

# ---- P0-0: 工具链 smoke ----
add_executable(toolchain_smoke tests/toolchain_smoke.cpp)
target_include_directories(toolchain_smoke PRIVATE ${OPENMM_DIR}/include)
target_link_libraries(toolchain_smoke PRIVATE ${OPENMM_LIBRARY} ${CMAKE_DL_LIBS} Threads::Threads)
set_target_properties(toolchain_smoke PROPERTIES BUILD_RPATH ${OPENMM_DIR}/lib)

# ---- P1/M2: Reference 平台插件(MOLINKForce 公共层 + Kokkos host 后端) ----
set(KOKKOS_PLUGIN_SOURCES
    src/MOLINKForce.cpp
    src/MOLINKForceImpl.cpp
    src/KokkosForce.cpp
    src/ReferenceCalcMOLINKForceKernel.cpp
    src/backends/ReferenceBackends.cpp
    src/backends/KokkosRestraintReference.cpp)
set(KOKKOS_PLUGIN_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src ${OPENMM_DIR}/include)

add_library(OpenMMMOLINKRef SHARED
    ${KOKKOS_PLUGIN_SOURCES}
    src/registerReference.cpp)
target_include_directories(OpenMMMOLINKRef PRIVATE ${KOKKOS_PLUGIN_INCLUDES})
target_link_libraries(OpenMMMOLINKRef PRIVATE ${OPENMM_LIBRARY} Kokkos::kokkos)
set_target_properties(OpenMMMOLINKRef PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${KOKKOS_HOST_DIR}/lib"
    INSTALL_RPATH "${OPENMM_DIR}/lib;${KOKKOS_HOST_DIR}/lib")

# ---- P1: 登录节点验证测试(直接链接插件对象, 显式调用注册函数) ----
add_executable(test_kokkos_force tests/test_kokkos_force.cpp
    ${KOKKOS_PLUGIN_SOURCES} src/registerReference.cpp)
target_include_directories(test_kokkos_force PRIVATE ${KOKKOS_PLUGIN_INCLUDES})
target_link_libraries(test_kokkos_force PRIVATE ${OPENMM_LIBRARY} Kokkos::kokkos Threads::Threads)
set_target_properties(test_kokkos_force PROPERTIES BUILD_RPATH ${OPENMM_DIR}/lib)

# ---- P1-1: 插件 .so 动态装载协议验证 ----
add_executable(test_plugin_load tests/test_plugin_load.cpp)
target_include_directories(test_plugin_load PRIVATE ${KOKKOS_PLUGIN_INCLUDES})
target_link_libraries(test_plugin_load PRIVATE OpenMMMOLINKRef ${OPENMM_LIBRARY} Kokkos::kokkos Threads::Threads)
target_compile_definitions(test_plugin_load PRIVATE
    MOLINK_REFERENCE_PLUGIN_FILE="$<TARGET_FILE:OpenMMMOLINKRef>")
set_target_properties(test_plugin_load PROPERTIES
    BUILD_RPATH "${OPENMM_DIR}/lib;${KOKKOS_HOST_DIR}/lib;$<TARGET_FILE_DIR:OpenMMMOLINKRef>")

# CUDA 平台插件用独立子工程构建(nvcc_wrapper 作为编译器):
#   cmake -S cuda-plugin -B build-cuda -DOPENMM_DIR=... -DKOKKOS_CUDA_DIR=...
# 主工程保持宿主编译器, 登录节点日常迭代不被 CUDA 编译拖慢。
set(KOKKOS_CUDA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kokkos-install-cuda-sm75"
    CACHE PATH "Kokkos CUDA install prefix (single arch)")
add_custom_target(cuda_plugin
    COMMAND ${CMAKE_COMMAND} -S ${CMAKE_CURRENT_SOURCE_DIR}/cuda-plugin
            -B ${CMAKE_CURRENT_BINARY_DIR}/cuda-plugin-build
            -DOPENMM_DIR=${OPENMM_DIR}
            -DKOKKOS_CUDA_DIR=${KOKKOS_CUDA_DIR}
            -DCMAKE_BUILD_TYPE=Release
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_CURRENT_BINARY_DIR}/cuda-plugin-build -j
    COMMENT "Building CUDA platform plugin (libOpenMMMOLINKCuda.so)"
    VERBATIM)
