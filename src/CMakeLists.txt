llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-narmer.cpp
    llama-residual-kv.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

set(NARMER_HIP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/narmer/narmer_field.hip")
if (GGML_HIP AND EXISTS "${NARMER_HIP_SRC}")
    find_package(hip REQUIRED)
    set(NARMER_HIP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/narmer_field_hip.obj")
    if (CMAKE_HIP_ARCHITECTURES)
        list(GET CMAKE_HIP_ARCHITECTURES 0 NARMER_HIP_ARCH)
    else()
        set(NARMER_HIP_ARCH "gfx1200")
    endif()
    add_custom_command(
        OUTPUT "${NARMER_HIP_OBJ}"
        COMMAND hipcc --offload-arch=${NARMER_HIP_ARCH} -O3 -DNDEBUG -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -c "${NARMER_HIP_SRC}" -o "${NARMER_HIP_OBJ}"
        DEPENDS "${NARMER_HIP_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/narmer/narmer_common.h"
        COMMENT "Compiling narmer Tier-1 HIP kernels for ${NARMER_HIP_ARCH}"
        VERBATIM
    )
    add_custom_target(narmer_hip_obj DEPENDS "${NARMER_HIP_OBJ}")
    add_dependencies(llama narmer_hip_obj)
    target_sources(llama PRIVATE "${NARMER_HIP_OBJ}")
    target_compile_definitions(llama PRIVATE LLAMA_USE_NARMER)
    target_link_libraries(llama PRIVATE hip::host)
endif()

set(RESIDUAL_KV_HIP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/llama-residual-kv-hip.hip")
if (GGML_HIP AND EXISTS "${RESIDUAL_KV_HIP_SRC}")
    find_package(hip REQUIRED)
    set(RESIDUAL_KV_HIP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/llama-residual-kv-hip.obj")
    if (CMAKE_HIP_ARCHITECTURES)
        list(GET CMAKE_HIP_ARCHITECTURES 0 RESIDUAL_KV_HIP_ARCH)
    else()
        set(RESIDUAL_KV_HIP_ARCH "gfx1200")
    endif()
    add_custom_command(
        OUTPUT "${RESIDUAL_KV_HIP_OBJ}"
        COMMAND hipcc --offload-arch=${RESIDUAL_KV_HIP_ARCH} -O3 -DNDEBUG -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -c "${RESIDUAL_KV_HIP_SRC}" -o "${RESIDUAL_KV_HIP_OBJ}"
        DEPENDS "${RESIDUAL_KV_HIP_SRC}"
        COMMENT "Compiling ResidualKV HIP kernels for ${RESIDUAL_KV_HIP_ARCH}"
        VERBATIM
    )
    add_custom_target(residual_kv_hip_obj DEPENDS "${RESIDUAL_KV_HIP_OBJ}")
    add_dependencies(llama residual_kv_hip_obj)
    target_sources(llama PRIVATE "${RESIDUAL_KV_HIP_OBJ}")
    target_compile_definitions(llama PRIVATE LLAMA_USE_RESIDUAL_KV)
    target_link_libraries(llama PRIVATE hip::host)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
