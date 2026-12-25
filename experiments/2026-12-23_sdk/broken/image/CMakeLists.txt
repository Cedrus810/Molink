# demo_bonds(molink sdk new 生成)。编译:molink sdk build <本目录>
cmake_minimum_required(VERSION 3.18)
project(molink_demo_bonds CXX CUDA)
set(MOLINK_SDK_INCLUDE "" CACHE PATH "sdk/include of MOLINK")
set(MOLINK_CUDA_ARCHS "75;86;89;120" CACHE STRING "CUDA architectures")
add_library(molink_demo_bonds SHARED module.cu)
target_include_directories(molink_demo_bonds PRIVATE ${MOLINK_SDK_INCLUDE})
set_target_properties(molink_demo_bonds PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 17 CUDA_STANDARD 17
                      CUDA_ARCHITECTURES "${MOLINK_CUDA_ARCHS}" CUDA_RUNTIME_LIBRARY Shared)
if(MOLINK_RPATH)
    set_target_properties(molink_demo_bonds PROPERTIES BUILD_RPATH "${MOLINK_RPATH}")
endif()
