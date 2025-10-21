cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(cuda_mlp LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)

find_package(CUDAToolkit REQUIRED)

add_executable(main
    src/main.cu
    src/mlp.cu
)

target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(main PRIVATE cublas cublasLt)

set_target_properties(main PROPERTIES CUDA_ARCHITECTURES 90)
# Link against cuBLAS
target_link_libraries(main PRIVATE CUDA::cublas)
