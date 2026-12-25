include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
    ${PROJECT_SOURCE_DIR}/src/llama-narmer-orbital.cpp
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# optional narmer-ffi Tier-2 orbital memory (sibling narmer repo)
set(NARMER_FFI_INC "${PROJECT_SOURCE_DIR}/../narmer/include")
set(NARMER_FFI_LIB_DIR "${PROJECT_SOURCE_DIR}/../narmer/target/release")
if(WIN32)
    set(NARMER_FFI_LIB "${NARMER_FFI_LIB_DIR}/narmer_ffi.lib")
else()
    set(NARMER_FFI_LIB "${NARMER_FFI_LIB_DIR}/libnarmer_ffi.a")
endif()
if(EXISTS "${NARMER_FFI_INC}/narmer.h" AND EXISTS "${NARMER_FFI_LIB}")
    target_include_directories(${TARGET} PRIVATE "${NARMER_FFI_INC}")
    target_compile_definitions(${TARGET} PRIVATE LLAMA_USE_NARMER_FFI)
    target_link_libraries(${TARGET} PRIVATE "${NARMER_FFI_LIB}")
    if(WIN32)
        target_link_libraries(${TARGET} PRIVATE ws2_32 userenv ntdll bcrypt)
    endif()
    message(STATUS "Narmer Tier-2: using narmer-ffi from ${NARMER_FFI_LIB}")
else()
    message(STATUS "Narmer Tier-2: narmer-ffi not found, building without Tier-2")
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
