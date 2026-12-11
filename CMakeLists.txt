cmake_minimum_required(VERSION 3.16)
project(ConcurrentCountersStudy VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(counters_headers INTERFACE)
target_include_directories(counters_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(counters_headers INTERFACE Threads::Threads)
