cmake_minimum_required(VERSION 3.21)
project(llama_inference_harness VERSION 1.0.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Content to be fetched:
include(FetchContent)
FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
    GIT_TAG v3.2.1
)
FetchContent_MakeAvailable(cxxopts)

add_subdirectory(llama.cpp)

add_executable(llama_harness
    src/main.cpp
    src/inference_runner.cpp
    src/benchmark.cpp
)

target_link_libraries(llama_harness PRIVATE llama)

target_include_directories(llama_harness PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
    ${cxxopts_SOURCE_DIR}/include
)

# GPU Options:
option(LLAMA_CUDA "Enable CUDA support" OFF)
option(LLAMA_METAL "Enable Metal support (macOS)" OFF)

if(LLAMA_CUDA)
    target_compile_definitions(llama_harness PRIVATE GGML_USE_CUDA)
    message(STATUS "CUDA support enabled")
endif()

if(LLAMA_METAL)
    target_compile_definitions(llama_harness PRIVATE GGML_USE_METAL)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    target_link_libraries(llama_harness PRIVATE ${METAL_FRAMEWORK})
    message(STATUS "Metal support enabled")
endif()

# Compiler optimizations:
target_compile_options(llama_harness PRIVATE -O3 -march=native)