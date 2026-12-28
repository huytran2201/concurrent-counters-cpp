cmake_minimum_required(VERSION 3.16)
project(ConcurrentCountersStudy VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(counters_headers INTERFACE)
target_include_directories(counters_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(counters_headers INTERFACE Threads::Threads)

option(ENABLE_TSAN "Build with ThreadSanitizer (-fsanitize=thread)" OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(counters_headers INTERFACE -Wall -Wextra -Wpedantic)
    if(ENABLE_TSAN)
        target_compile_options(counters_headers INTERFACE -fsanitize=thread -g -O2 -fno-omit-frame-pointer)
        target_link_options(counters_headers INTERFACE -fsanitize=thread)
    else()
        target_compile_options(counters_headers INTERFACE -O3 -march=native)
    endif()
endif()

add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE counters_headers)
if(ENABLE_TSAN)
    target_compile_definitions(test_correctness PRIVATE RUNNING_UNDER_TSAN=1)
endif()

add_executable(bench_suite benchmarks/bench_suite.cpp)
target_link_libraries(bench_suite PRIVATE counters_headers)
