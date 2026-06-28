cmake_minimum_required(VERSION 3.24)
project(ztree_pca_normals CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD  17)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native")
endif()

# MSVC: treat all source files as UTF-8, define M_PI
# /utf-8 must only go to the CXX compiler, not directly to nvcc (would be
# mistaken for a second input file).  For CUDA files CMake passes -Xcompiler
# automatically when using target_compile_options, but add_compile_options
# with a bare MSVC flag leaks it into the nvcc command line unguarded.
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    # CUDA 13 / CCCL requires the conforming MSVC preprocessor.
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    add_compile_definitions(_USE_MATH_DEFINES)
endif()

# ---- Classic PCA kernel (shared by test and benchmark) ----
# Compiled separately so ComputeNormals is available as a device symbol.
add_library(pca_classic STATIC src/pca_normals.cu)
target_include_directories(pca_classic PUBLIC include src)
target_compile_options(pca_classic PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -O3 -lineinfo>
)
set_target_properties(pca_classic PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE  ON
)

# ---- Main binary ----
add_executable(pca_normals src/main.cu)
target_include_directories(pca_normals PRIVATE include src)
target_link_libraries(pca_normals PRIVATE pca_classic)
target_compile_options(pca_normals PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -O3 -lineinfo>
)
set_target_properties(pca_normals PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# ---- Test binary ----
add_executable(test_normals tests/test_normals.cu)
target_include_directories(test_normals PRIVATE include src)
target_link_libraries(test_normals PRIVATE pca_classic)
target_compile_options(test_normals PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -O2 -lineinfo>
)
set_target_properties(test_normals PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# ---- Benchmark binary ----
add_executable(benchmark benchmark/benchmark.cu)
target_include_directories(benchmark PRIVATE include src)
target_link_libraries(benchmark PRIVATE pca_classic)
target_compile_options(benchmark PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -O3 -lineinfo>
)
set_target_properties(benchmark PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# ---- CTest integration ----
enable_testing()
add_test(NAME normals COMMAND test_normals)

# ---- Install ----
install(TARGETS pca_normals RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(FILES
    src/ztree_wrapper.cuh
    src/pca_normals.cuh
    src/pca_normals_fused.cuh
    src/pca_math.cuh
    DESTINATION include/ztree_pca_normals
)
