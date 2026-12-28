cmake_minimum_required(VERSION 3.16)
project(ConcurrentCountersStudy VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_TSAN "Build with ThreadSanitizer (-fsanitize=thread)" OFF)
option(ENABLE_GBENCH "Build optional Google Benchmark cross-validation runner" ON)
option(FETCH_GBENCH "Automatically fetch Google Benchmark via CMake FetchContent if not found locally" OFF)

find_package(Threads REQUIRED)

# Header-only concurrent counters library
add_library(counters_headers INTERFACE)
target_include_directories(counters_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(counters_headers INTERFACE Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(counters_headers INTERFACE -Wall -Wextra -Wpedantic)
    if(ENABLE_TSAN)
        target_compile_options(counters_headers INTERFACE -fsanitize=thread -g -O2 -fno-omit-frame-pointer)
        target_link_options(counters_headers INTERFACE -fsanitize=thread)
    else()
        target_compile_options(counters_headers INTERFACE -O3 -march=native)
    endif()
elseif(MSVC)
    target_compile_options(counters_headers INTERFACE /W4 /O2)
endif()

# 1. 5-Tier Correctness & Memory-Model Verification Suite
add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE counters_headers)
if(ENABLE_TSAN)
    target_compile_definitions(test_correctness PRIVATE RUNNING_UNDER_TSAN=1)
endif()

# 2. 7-Metric Scalability & OS Scheduler Telemetry Suite
add_executable(bench_suite benchmarks/bench_suite.cpp)
target_link_libraries(bench_suite PRIVATE counters_headers)

# 3. Optional Google Benchmark Cross-Validation Suite
if(ENABLE_GBENCH AND NOT ENABLE_TSAN)
    set(LOCAL_GBENCH_CANDIDATES
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/google_benchmark"
        "${CMAKE_CURRENT_SOURCE_DIR}/../concurrent_counters_resources/repos/google_benchmark"
    )
    set(FOUND_LOCAL_GBENCH "")
    foreach(CANDIDATE IN LISTS LOCAL_GBENCH_CANDIDATES)
        if(EXISTS "${CANDIDATE}/CMakeLists.txt")
            set(FOUND_LOCAL_GBENCH "${CANDIDATE}")
            break()
        endif()
    endforeach()

    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)

    if(FOUND_LOCAL_GBENCH)
        message(STATUS "Using local Google Benchmark source: ${FOUND_LOCAL_GBENCH}")
        add_subdirectory("${FOUND_LOCAL_GBENCH}" "${CMAKE_CURRENT_BINARY_DIR}/google_benchmark_build" EXCLUDE_FROM_ALL)
    else()
        find_package(benchmark QUIET)
        if(NOT benchmark_FOUND AND FETCH_GBENCH)
            include(FetchContent)
            message(STATUS "Fetching Google Benchmark v1.9.1 via FetchContent...")
            FetchContent_Declare(
                googlebenchmark
                GIT_REPOSITORY https://github.com/google/benchmark.git
                GIT_TAG v1.9.1
            )
            FetchContent_MakeAvailable(googlebenchmark)
        endif()
    endif()

    if(TARGET benchmark::benchmark)
        add_executable(bench_google benchmarks/bench_google.cpp)
        target_link_libraries(bench_google PRIVATE counters_headers benchmark::benchmark)
    else()
        message(STATUS "Google Benchmark not found locally; skipping optional bench_google target (pass -DFETCH_GBENCH=ON to download automatically).")
    endif()
endif()
