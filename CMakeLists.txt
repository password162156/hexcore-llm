cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 89 90)
endif()

project(hexcore_phase22 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

add_library(hexcore_cuda STATIC
    src/cuda/quant_layout.cu
    src/cuda/paged_attention_kernel.cu
)

target_include_directories(hexcore_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

set_target_properties(hexcore_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(hexcore_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -lineinfo
        -Xptxas=-v
        -Xcompiler=-Wall,-Wextra
        $<$<CONFIG:Debug>:-G -O0>
        $<$<NOT:$<CONFIG:Debug>>:-O3>
    >
)

target_link_libraries(hexcore_cuda PUBLIC CUDA::cudart CUDA::cuda_driver)

set(HEXCORE_TEST_SRC tests/test_phase_2_2.cpp)
set_source_files_properties(${HEXCORE_TEST_SRC} PROPERTIES LANGUAGE CUDA)

add_executable(test_phase_2_2 ${HEXCORE_TEST_SRC})
target_link_libraries(test_phase_2_2 PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
set_target_properties(test_phase_2_2 PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(test_phase_2_2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
)

enable_testing()
add_test(NAME phase_2_2_correctness COMMAND test_phase_2_2)
set_tests_properties(phase_2_2_correctness PROPERTIES TIMEOUT 120)

# ---------------------------------------------------------------------
# Host-only tests (hexcore/host/*.hpp): no CUDA dependency, compiled as
# plain C++20. These exist independently of GPU availability so CI can
# run them on any machine, and so the layout math has a from-scratch
# re-derivation to be checked against (see kv_cache_config.hpp's
# top-of-file comment for why that matters).
# ---------------------------------------------------------------------
add_executable(test_layout_consistency tests/host/test_layout_consistency.cpp)
target_include_directories(test_layout_consistency PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_layout_consistency PRIVATE cxx_std_20)
add_test(NAME host_layout_consistency COMMAND test_layout_consistency)

add_executable(test_paged_kv_cache tests/host/test_paged_kv_cache.cpp)
target_include_directories(test_paged_kv_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_paged_kv_cache PRIVATE cxx_std_20)
add_test(NAME host_paged_kv_cache COMMAND test_paged_kv_cache)

add_executable(test_metrics tests/host/test_metrics.cpp)
target_include_directories(test_metrics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_metrics PRIVATE cxx_std_20)
target_link_libraries(test_metrics PRIVATE pthread)
add_test(NAME host_metrics COMMAND test_metrics)

add_executable(test_exceptions_and_metrics tests/host/test_exceptions_and_metrics.cpp)
target_include_directories(test_exceptions_and_metrics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_exceptions_and_metrics PRIVATE cxx_std_20)
add_test(NAME host_exceptions_and_metrics COMMAND test_exceptions_and_metrics)

add_executable(test_speculative_prefetch tests/host/test_speculative_prefetch.cpp)
target_include_directories(test_speculative_prefetch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_speculative_prefetch PRIVATE cxx_std_20)
target_link_libraries(test_speculative_prefetch PRIVATE pthread)
add_test(NAME host_speculative_prefetch COMMAND test_speculative_prefetch)

# Same test, built with ThreadSanitizer, as a separate CI-optional
# target -- this is what actually backs the "lock-free, race-free"
# claim for LockFreeRingBuffer. Not wired into the default `all`
# target build since TSan roughly halves throughput and isn't needed
# for every local build; run explicitly via
# `cmake --build build --target test_speculative_prefetch_tsan`.
add_executable(test_speculative_prefetch_tsan EXCLUDE_FROM_ALL tests/host/test_speculative_prefetch.cpp)
target_include_directories(test_speculative_prefetch_tsan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_speculative_prefetch_tsan PRIVATE cxx_std_20)
target_compile_options(test_speculative_prefetch_tsan PRIVATE -fsanitize=thread)
target_link_options(test_speculative_prefetch_tsan PRIVATE -fsanitize=thread)
target_link_libraries(test_speculative_prefetch_tsan PRIVATE pthread)
add_test(NAME host_speculative_prefetch_tsan COMMAND test_speculative_prefetch_tsan)

add_executable(test_fault_tolerance tests/host/test_fault_tolerance.cpp)
target_include_directories(test_fault_tolerance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_fault_tolerance PRIVATE cxx_std_20)
target_compile_options(test_fault_tolerance PRIVATE -O2)
add_test(NAME host_fault_tolerance COMMAND test_fault_tolerance)

# ---------------------------------------------------------------------
# Adversarial / regression tests from a deliberate bug-hunting pass.
# test_overflow_regression pins down a REAL signed-integer-overflow bug
# that was found and fixed (see safe_blocks_needed() in
# kv_cache_config.hpp). test_adversarial_boundaries covers several more
# boundary/edge-case findings from the same pass (some were real fixes,
# some confirm documented, expected limitations like checksum collisions).
# ---------------------------------------------------------------------
add_executable(test_overflow_regression tests/host/test_overflow_regression.cpp)
target_include_directories(test_overflow_regression PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_overflow_regression PRIVATE cxx_std_20)
add_test(NAME host_overflow_regression COMMAND test_overflow_regression)

add_executable(test_adversarial_boundaries tests/host/test_adversarial_boundaries.cpp)
target_include_directories(test_adversarial_boundaries PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_adversarial_boundaries PRIVATE cxx_std_20)
add_test(NAME host_adversarial_boundaries COMMAND test_adversarial_boundaries)

# Property-based fuzz test: 200,000 random operations by default,
# invariants checked after every single one. Pass a seed as argv[1] and
# an operation count as argv[2] to run more/less/differently.
add_executable(test_fuzz_paged_kv_cache tests/host/test_fuzz_paged_kv_cache.cpp)
target_include_directories(test_fuzz_paged_kv_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_fuzz_paged_kv_cache PRIVATE cxx_std_20)
target_compile_options(test_fuzz_paged_kv_cache PRIVATE -O2)
add_test(NAME host_fuzz_paged_kv_cache COMMAND test_fuzz_paged_kv_cache 42 50000)

# Deliberate SPSC-contract-violation test (uses LockFreeRingBuffer as
# MPMC, which it is explicitly NOT designed for) -- demonstrates the
# documented single-producer/single-consumer restriction is load-bearing.
# Informational (always exits 0); the TSan variant is what actually
# proves the point.
add_executable(test_adversarial_contract_violation EXCLUDE_FROM_ALL tests/host/test_adversarial_contract_violation.cpp)
target_include_directories(test_adversarial_contract_violation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_adversarial_contract_violation PRIVATE cxx_std_20)
target_link_libraries(test_adversarial_contract_violation PRIVATE pthread)

add_executable(test_adversarial_contract_violation_tsan EXCLUDE_FROM_ALL tests/host/test_adversarial_contract_violation.cpp)
target_include_directories(test_adversarial_contract_violation_tsan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_adversarial_contract_violation_tsan PRIVATE cxx_std_20)
target_compile_options(test_adversarial_contract_violation_tsan PRIVATE -fsanitize=thread)
target_link_options(test_adversarial_contract_violation_tsan PRIVATE -fsanitize=thread)
target_link_libraries(test_adversarial_contract_violation_tsan PRIVATE pthread)

# ---------------------------------------------------------------------
# GPU/CPU layout cross-check: THIS is the fix for the byte-layout risk
# flagged in quant_layout.cuh's header comment. Requires the CUDA
# toolkit (needs cuda_runtime.h / cuda_fp16.h), so it's built here
# alongside the other CUDA targets rather than with the host-only tests
# above. Must pass before this project is safe to point at real KV
# arenas -- see tests/cuda/test_layout_cross_check.cu for details.
# ---------------------------------------------------------------------
add_executable(test_layout_cross_check tests/cuda/test_layout_cross_check.cu)
target_include_directories(test_layout_cross_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(test_layout_cross_check PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_test(NAME cuda_host_layout_cross_check COMMAND test_layout_cross_check)
set_tests_properties(cuda_host_layout_cross_check PROPERTIES TIMEOUT 60)

# ---------------------------------------------------------------------
# Benchmarks (not run as part of `ctest` -- they print timing, not
# pass/fail). bench_paged_kv_cache is host-only and was actually run
# during development (see benchmarks/README.md for numbers).
# bench_paged_attention requires a GPU and was NOT run in the sandbox
# this project was developed in -- see benchmarks/README.md.
# ---------------------------------------------------------------------
add_executable(bench_paged_kv_cache benchmarks/host/bench_paged_kv_cache.cpp)
target_include_directories(bench_paged_kv_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(bench_paged_kv_cache PRIVATE cxx_std_20)
target_compile_options(bench_paged_kv_cache PRIVATE -O3)

add_executable(bench_paged_attention benchmarks/cuda/bench_paged_attention.cu)
target_include_directories(bench_paged_attention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bench_paged_attention PRIVATE CUDA::cudart CUDA::cuda_driver)
