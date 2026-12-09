llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-cparams.cpp
            llama-expert-tier.cpp
            llama-kernel-atlas.cpp
            ../common/numa-affinity.cpp
            llama-expert-stager.cpp
            llama-expert-stager-group.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-kv-cache-iswa.cpp
            llama-kv-cache-dsa.cpp
            llama-kv-cache-dsv4.cpp
            llama-memory.cpp
            llama-memory-hybrid.cpp
            llama-memory-hybrid-iswa.cpp
            llama-memory-hybrid-idx.cpp
            llama-memory-recurrent.cpp
            llama-mmap.cpp
            llama-model-loader.cpp
            llama-model-saver.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-sampler.cpp
            llama-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_include_directories(llama PRIVATE .)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)

# NUMA/CPU-affinity support is used directly by llama-expert-tier.cpp.
# Keep this dependency in libllama rather than llama-common; llama-common
# already depends on llama and linking it in the opposite direction creates
# an invalid circular dependency.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # NUMA improves host-resident expert placement, but CUDA-only nodes and
    # minimal build containers must still be able to compile this source tree.
    find_path(LLAMA_NUMA_INCLUDE_DIR numa.h)
    find_library(LLAMA_LIBNUMA numa)
    if(LLAMA_LIBNUMA AND LLAMA_NUMA_INCLUDE_DIR)
        target_include_directories(llama PRIVATE ${LLAMA_NUMA_INCLUDE_DIR})
        target_link_libraries(llama PRIVATE ${LLAMA_LIBNUMA})
        target_compile_definitions(llama PRIVATE LLAMA_HAVE_LIBNUMA=1)
        message(STATUS "llama-mixall: libnuma enabled")
    else()
        message(WARNING
            "libnuma development headers/library not found; building with NUMA memory-binding fallback. "
            "Install libnuma-dev/numactl-devel/numactl to enable mbind/set_mempolicy.")
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
