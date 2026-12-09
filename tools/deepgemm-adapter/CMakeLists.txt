cmake_minimum_required(VERSION 3.20)

project(ggml_deepgemm_adapter LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED DEEPGEMM_ROOT)
    set(DEEPGEMM_ROOT "/opt/DeepGEMM")
endif()

find_package(Python 3.12 EXACT REQUIRED COMPONENTS Interpreter Development)
find_package(Torch REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(ggml-deepgemm SHARED
    deepgemm-adapter.cpp
    deepgemm-adapter-kernels.cu
)

set(DEEPGEMM_EXPORT_INCLUDE
    "${DEEPGEMM_ROOT}/build/lib.linux-x86_64-cpython-312/deep_gemm/include"
)

if(NOT EXISTS "${DEEPGEMM_EXPORT_INCLUDE}/deep_gemm/common/types.cuh")
    message(FATAL_ERROR
        "DeepGEMM exported headers not found at ${DEEPGEMM_EXPORT_INCLUDE}"
    )
endif()

target_include_directories(ggml-deepgemm PRIVATE
    ${Python_INCLUDE_DIRS}
    ${DEEPGEMM_ROOT}
    ${DEEPGEMM_ROOT}/csrc
    ${DEEPGEMM_EXPORT_INCLUDE}
    ${DEEPGEMM_ROOT}/third-party/fmt/include
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}/cccl
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/ggml-cuda
)

target_link_libraries(ggml-deepgemm PRIVATE
    ${TORCH_LIBRARIES}
    Python::Python
    CUDA::cudart
    CUDA::cuda_driver
)

target_compile_definitions(ggml-deepgemm PRIVATE
    TORCH_EXTENSION_NAME=ggml_deepgemm_adapter
)

set_target_properties(ggml-deepgemm PROPERTIES
    OUTPUT_NAME "ggml-deepgemm"
    PREFIX "lib"
)
