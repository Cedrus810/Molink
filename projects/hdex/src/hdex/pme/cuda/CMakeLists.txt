# hdex_cross_pme: MOLINKForce("abi.module") module (plan Task 4b). Build with build.sh (conda nvcc 12.9 + openmm_dev's
# libcudart.so.12 / libcufft.so.11, the same runtime the MOLINK plugin loads).
cmake_minimum_required(VERSION 3.18)
project(hdex_cross_pme CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(MOLINK_INCLUDE "/home/ruigengji/molink/sdk/include" CACHE PATH "molink/abi.h")
set(CUFFT_INCLUDE "" CACHE PATH "cufft.h matching the runtime libcufft")
set(CUFFT_LIBRARY "" CACHE FILEPATH "libcufft.so.11 of openmm_dev")
add_library(hdex_cross_pme SHARED hdex_cross_pme.cu)
target_include_directories(hdex_cross_pme PRIVATE ${MOLINK_INCLUDE} ${CUFFT_INCLUDE})
target_link_libraries(hdex_cross_pme PRIVATE ${CUFFT_LIBRARY})
set_target_properties(hdex_cross_pme PROPERTIES
    CUDA_ARCHITECTURES "75;86;89;120"
    CUDA_STANDARD 17
    CUDA_RUNTIME_LIBRARY Shared)
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(hdex_cross_pme PROPERTIES BUILD_RPATH "$ENV{CONDA_PREFIX}/lib" INSTALL_RPATH "$ENV{CONDA_PREFIX}/lib")
endif()
