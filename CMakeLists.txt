cmake_minimum_required(VERSION 3.22)

project(AUREL
    VERSION 0.1.0
    DESCRIPTION "Autonomous Universal Runtime & Execution Layer"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Options
option(AUREL_BUILD_TESTS "Build AUREL C++ GoogleTest suite" ON)
option(AUREL_BUILD_PYTHON "Build pybind11 Python native bindings (_aurel_native)" ON)
option(AUREL_BUILD_CLI "Build standalone native C++ CLI (aurel_cli)" ON)
option(AUREL_BUILD_BENCHMARKS "Build native C++ benchmarks" ON)
option(AUREL_ENABLE_CUDA "Enable CUDA backend compilation (requires CUDA Toolkit / nvcc)" OFF)
option(AUREL_ENABLE_SANITIZERS "Enable ASan/UBSan on supported compilers" OFF)
option(AUREL_ENABLE_PROFILING "Enable runtime performance and memory profiling hooks" ON)

include(CTest)
include(FetchContent)

# Optional CUDA detection
set(AUREL_HAS_CUDA OFF)
if(AUREL_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(AUREL_HAS_CUDA ON)
        message(STATUS "AUREL: CUDA Toolkit found (${CMAKE_CUDA_COMPILER}); enabling CUDA kernels.")
    else()
        message(WARNING "AUREL: AUREL_ENABLE_CUDA=ON requested, but no CUDA compiler (nvcc) was found. Building with CUDA capability stub.")
    endif()
endif()

# Common compiler warnings (scoped to CXX so nvcc never rejects host-only flags)
add_library(aurel_compiler_flags INTERFACE)
if(MSVC)
    target_compile_options(aurel_compiler_flags INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/EHsc>
    )
    target_compile_definitions(aurel_compiler_flags INTERFACE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(aurel_compiler_flags INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wno-sign-conversion>
    )
    if(AUREL_ENABLE_SANITIZERS AND NOT MINGW)
        target_compile_options(aurel_compiler_flags INTERFACE
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>
        )
        target_link_options(aurel_compiler_flags INTERFACE -fsanitize=address,undefined)
    endif()
endif()

# ---------------------------------------------------------------------------
# Library 1: aurel_core (Phase 1, 6, 7a: Tensor, Memory, Operators, Backends)
# ---------------------------------------------------------------------------
set(AUREL_CORE_SOURCES
    engine/core/tensor.cpp
    engine/core/json.cpp
    engine/core/profiler.cpp
    engine/memory/mmap_file.cpp
    engine/memory/memory_pool.cpp
    engine/operators/ops.cpp
    engine/operators/attention.cpp
    engine/operators/quantization.cpp
    engine/backends/dispatch.cpp
    engine/backends/cpu/scalar_backend.cpp
    engine/backends/cpu/avx2_backend.cpp
    engine/backends/cuda/cuda_backend.cpp
)

if(AUREL_HAS_CUDA)
    list(APPEND AUREL_CORE_SOURCES engine/backends/cuda/cuda_kernels.cu)
endif()

add_library(aurel_core STATIC ${AUREL_CORE_SOURCES})
target_include_directories(aurel_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aurel_core PUBLIC aurel_compiler_flags)

if(AUREL_HAS_CUDA)
    target_compile_definitions(aurel_core PUBLIC AUREL_CUDA_ENABLED=1)
else()
    target_compile_definitions(aurel_core PUBLIC AUREL_CUDA_ENABLED=0)
endif()

if(AUREL_ENABLE_PROFILING)
    target_compile_definitions(aurel_core PUBLIC AUREL_PROFILING_ENABLED=1)
else()
    target_compile_definitions(aurel_core PUBLIC AUREL_PROFILING_ENABLED=0)
endif()

# Enable AVX2/FMA/F16C ONLY on avx2_backend.cpp so scalar_backend stays pure scalar
# and binaries remain safe to run runtime CPUID checks on non-AVX2 hosts.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(MSVC)
        set_source_files_properties(
            engine/backends/cpu/avx2_backend.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
        )
    else()
        set_source_files_properties(
            engine/backends/cpu/avx2_backend.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
        )
    endif()
    target_compile_definitions(aurel_core PRIVATE AUREL_X86_64=1)
endif()

# ---------------------------------------------------------------------------
# Library 2: aurel_loaders (Phase 2: Safetensors, GGUF, Config, TensorRegistry)
# ---------------------------------------------------------------------------
add_library(aurel_loaders STATIC
    engine/loaders/config.cpp
    engine/loaders/tensor_registry.cpp
    engine/loaders/safetensors/safetensors_loader.cpp
    engine/loaders/gguf/gguf_loader.cpp
)
target_include_directories(aurel_loaders PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aurel_loaders PUBLIC aurel_core)

# ---------------------------------------------------------------------------
# Library 3: aurel_runtime (Phase 3, 4, 5, 7b: Architectures, Tokenizer, KV, Engine)
# ---------------------------------------------------------------------------
add_library(aurel_runtime STATIC
    engine/architectures/transformer_layers.cpp
    engine/architectures/charlatan.cpp
    engine/architectures/llama.cpp
    engine/architectures/qwen.cpp
    engine/architectures/registry.cpp
    engine/runtime/tokenizer.cpp
    engine/runtime/kv_cache.cpp
    engine/runtime/sampler.cpp
    engine/runtime/inference_engine.cpp
)
target_include_directories(aurel_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aurel_runtime PUBLIC aurel_loaders aurel_core)

# ---------------------------------------------------------------------------
# Native C++ CLI (Phase 8 Interface 1 - native binary)
# ---------------------------------------------------------------------------
if(AUREL_BUILD_CLI)
    add_executable(aurel_cli cli/main.cpp)
    target_link_libraries(aurel_cli PRIVATE aurel_runtime)
endif()

# ---------------------------------------------------------------------------
# Native C++ Benchmarks (Phase 7 & 8)
# ---------------------------------------------------------------------------
if(AUREL_BUILD_BENCHMARKS)
    add_executable(aurel_bench benchmarks/bench_native.cpp)
    target_link_libraries(aurel_bench PRIVATE aurel_runtime)
endif()

# ---------------------------------------------------------------------------
# Python Native Extension via pybind11 (Phase 8 Interface 2 foundation)
# ---------------------------------------------------------------------------
if(AUREL_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
    if(Python3_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE PYBIND11_RES
        )
        if(PYBIND11_RES EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
            list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        endif()
        find_package(pybind11 CONFIG QUIET)
    endif()

    if(pybind11_FOUND)
        pybind11_add_module(_aurel_native MODULE engine/bindings/aurel_pybind.cpp)
        target_link_libraries(_aurel_native PRIVATE aurel_runtime)
        # Ensure output lands directly in python/aurel/ across both single- and multi-config generators
        set_target_properties(_aurel_native PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/python/aurel>"
            RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/python/aurel>"
        )
        if(MINGW)
            # Link against Python DLL directly and bundle GCC/C++/winpthread runtime statically
            find_file(AUREL_PYTHON_DLL NAMES "python${Python3_VERSION_MAJOR}${Python3_VERSION_MINOR}.dll"
                PATHS "${Python3_RUNTIME_LIBRARY_DIRS}" "${Python3_LIBRARY_DIRS}/.." NO_DEFAULT_PATH)
            if(AUREL_PYTHON_DLL)
                target_link_libraries(_aurel_native PRIVATE "${AUREL_PYTHON_DLL}")
            endif()
            find_library(AUREL_WINPTHREAD_STATIC NAMES libwinpthread.a)
            if(AUREL_WINPTHREAD_STATIC)
                target_link_libraries(_aurel_native PRIVATE "${AUREL_WINPTHREAD_STATIC}")
            endif()
            target_link_options(_aurel_native PRIVATE -static-libgcc -static-libstdc++)
        endif()
        message(STATUS "AUREL: pybind11 found; building _aurel_native Python extension.")
    else()
        message(WARNING "AUREL: pybind11 or Python3 Development headers not found; skipping _aurel_native.")
    endif()
endif()

# ---------------------------------------------------------------------------
# GoogleTest Unit & Compatibility Test Suite
# ---------------------------------------------------------------------------
if(AUREL_BUILD_TESTS AND BUILD_TESTING)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    include(GoogleTest)

    add_executable(aurel_test_tensor_core tests/unit/test_tensor_core.cpp)
    target_link_libraries(aurel_test_tensor_core PRIVATE aurel_core GTest::gtest_main)
    gtest_discover_tests(aurel_test_tensor_core)

    add_executable(aurel_test_backends_quant tests/unit/test_backends_quant.cpp)
    target_link_libraries(aurel_test_backends_quant PRIVATE aurel_core GTest::gtest_main)
    gtest_discover_tests(aurel_test_backends_quant)

    add_executable(aurel_test_loaders_security tests/unit/test_loaders_security.cpp)
    target_link_libraries(aurel_test_loaders_security PRIVATE aurel_loaders GTest::gtest_main)
    gtest_discover_tests(aurel_test_loaders_security)

    add_executable(aurel_test_architectures tests/compatibility/test_architectures.cpp)
    target_link_libraries(aurel_test_architectures PRIVATE aurel_runtime GTest::gtest_main)
    gtest_discover_tests(aurel_test_architectures)

    add_executable(aurel_test_tokenizer tests/unit/test_tokenizer_digits.cpp)
    target_link_libraries(aurel_test_tokenizer PRIVATE aurel_runtime GTest::gtest_main)
    gtest_discover_tests(aurel_test_tokenizer)

    add_executable(aurel_test_profiler tests/unit/test_profiler.cpp)
    target_link_libraries(aurel_test_profiler PRIVATE aurel_runtime GTest::gtest_main)
    gtest_discover_tests(aurel_test_profiler)
endif()
