set(
  ALL_BENCHMARKS
  gemm
  gemv
  md_copy
  md_map
  stencil_2d
  stencil_3d
  tensor_contraction
)

if(IAI_BENCH_ENABLE_OMP)
  find_package(OpenMP REQUIRED)
endif()
if(IAI_BENCH_ENABLE_BLAS)
  find_package(BLAS REQUIRED)
  find_path(
    IAI_BENCH_BLAS_INCLUDE_DIR
    cblas.h
    /usr/include
    /usr/local/include
    /usr/include/openblas
  )
endif()

foreach(bench ${ALL_BENCHMARKS})
  add_executable(layout_tiled.benchmarks.${bench})
  target_sources(layout_tiled.benchmarks.${bench} PRIVATE ${bench}.cpp)
  if(bench STREQUAL "stencil_3d")
    target_sources(
      layout_tiled.benchmarks.${bench}
      PRIVATE
        stencil_3d_asymmetric.cpp
        stencil_3d_box.cpp
        stencil_3d_nonlinear.cpp
        stencil_3d_star_r1.cpp
        stencil_3d_star_r8.cpp
    )
  endif()
  if(bench STREQUAL "gemm")
    set(IAI_BENCH_GEMM_TILE_I 64 CACHE STRING "GEMM tiled-layout extent on the I axis")
    set(IAI_BENCH_GEMM_TILE_J 32 CACHE STRING "GEMM tiled-layout extent on the J axis")
    set(IAI_BENCH_GEMM_TILE_K 64 CACHE STRING "GEMM tiled-layout extent on the K axis")
    target_compile_definitions(
      layout_tiled.benchmarks.${bench}
      PRIVATE
        IAI_BENCH_GEMM_TILE_I=${IAI_BENCH_GEMM_TILE_I}
        IAI_BENCH_GEMM_TILE_J=${IAI_BENCH_GEMM_TILE_J}
        IAI_BENCH_GEMM_TILE_K=${IAI_BENCH_GEMM_TILE_K}
    )
  endif()
  target_compile_options(
    layout_tiled.benchmarks.${bench}
    PRIVATE -Wall -Wextra -Wpedantic -pedantic -march=native -g3
  )
  target_compile_features(layout_tiled.benchmarks.${bench} PRIVATE cxx_std_26)
  set_target_properties(layout_tiled.benchmarks.${bench} PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(
    layout_tiled.benchmarks.${bench}
    PRIVATE iai::iai fmt::fmt nanobench
  )
  if(IAI_BENCH_ENABLE_OMP)
    target_compile_definitions(layout_tiled.benchmarks.${bench} PRIVATE -DIAI_BENCH_ENABLE_OMP)
    target_link_libraries(layout_tiled.benchmarks.${bench} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(IAI_BENCH_ENABLE_CHECKS)
    target_compile_definitions(layout_tiled.benchmarks.${bench} PRIVATE -DIAI_BENCH_ENABLE_CHECKS)
  endif()
  if((${bench} STREQUAL "gemm" OR ${bench} STREQUAL "gemv") AND IAI_BENCH_ENABLE_BLAS)
    message("Enabling BLAS for ${bench} benchmark")
    target_compile_definitions(layout_tiled.benchmarks.${bench} PRIVATE -DIAI_BENCH_ENABLE_BLAS)
    target_include_directories(
      layout_tiled.benchmarks.${bench}
      PRIVATE ${IAI_BENCH_BLAS_INCLUDE_DIR}
    )
    target_link_libraries(layout_tiled.benchmarks.${bench} PRIVATE BLAS::BLAS)
    if(BLAS_LIBRARIES MATCHES "openblas" OR BLAS_openblas_LIBRARY)
      target_compile_definitions(layout_tiled.benchmarks.${bench} PRIVATE -DIAI_BENCH_OPENBLAS)
    endif()
  endif()
endforeach()
