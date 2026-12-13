cmake_minimum_required(VERSION 4.5)

project(layout-tiled VERSION 0.1.0 LANGUAGES CXX DESCRIPTION "Tiled layouts for `std::mdspan`")

# --- PROJECT OPTIONS --- #
option(IAI_BUILD_TESTS "Enable building tests. Default: OFF. Values: { ON, OFF }." OFF)
option(IAI_BUILD_BENCHMARKS "Enable building benchmarks. Default: OFF. Values: { ON, OFF }." OFF)
option(IAI_ENABLE_KOKKOS_MDSPAN "Build with Kokkos reference mdspan implementation. Default: ON. Values: { ON, OFF }." ON)
option(IAI_ENABLE_DEVICE_OFFLOAD "Enable device offload. Default: OFF. Values: { ON, OFF }." OFF)

# Benchmark options
option(IAI_BENCH_ENABLE_CHECKS "Enable checking benchmarks results. Default: OFF. Values: { ON, OFF }." OFF)
option(IAI_BENCH_ENABLE_OMP "Enable building benchmarks with OpenMP. Default: OFF. Values: { ON, OFF }." OFF)
option(IAI_BENCH_ENABLE_BLAS "Enable building GEMM/GEMV benchmarks with BLAS. Default: OFF. Values: { ON, OFF }." OFF)

# Resolve device offload
if(IAI_ENABLE_DEVICE_OFFLOAD)
  if(NOT IAI_ENABLE_KOKKOS_MDSPAN)
    message(FATAL_ERROR
      "IAI_ENABLE_DEVICE_OFFLOAD requires Kokkos mdspan because standard library <mdspan> "
      "does not provide host/device annotations. Set -DIAI_ENABLE_KOKKOS_MDSPAN=ON "
      "or disable IAI_ENABLE_DEVICE_OFFLOAD."
    )
  endif()
  message(STATUS "Enabling support for device offload:")
  include(CheckLanguage)
  check_language(CUDA)
  check_language(HIP)
  if(CMAKE_CUDA_COMPILER)
    message(STATUS "Using ${CMAKE_CXX_STANDARD} as CMAKE_CUDA_STANDARD")
    set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
  elseif(CMAKE_HIP_COMPILER)
    message(STATUS "Using ${CMAKE_CXX_STANDARD} as CMAKE_HIP_STANDARD")
    set(CMAKE_HIP_STANDARD ${CMAKE_CXX_STANDARD})
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    enable_language(HIP)
  else()
    message(FATAL_ERROR "Requested device offload support, but no CUDA or HIP compilers available.")
  endif()
endif()

# --- PROJECT DEPENDENCIES --- #
include(GNUInstallDirs)
include(FetchContent)
if(IAI_ENABLE_KOKKOS_MDSPAN)
  FetchContent_Declare(
    mdspan
    EXCLUDE_FROM_ALL
    GIT_REPOSITORY https://github.com/kokkos/mdspan.git
    GIT_TAG e632e5d1b5c312f2c2e4cb222591db6a4f75dc57 # 5.3.0
  )
  FetchContent_MakeAvailable(mdspan)
else()
  include(CheckCXXSourceCompiles)
  set(layout_tiled_saved_cxx_standard "${CMAKE_CXX_STANDARD}")
  set(layout_tiled_saved_cxx_standard_required "${CMAKE_CXX_STANDARD_REQUIRED}")
  set(layout_tiled_saved_cxx_extensions "${CMAKE_CXX_EXTENSIONS}")
  set(CMAKE_CXX_STANDARD 26)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  check_cxx_source_compiles("
#include <mdspan>
int main() {
  std::dextents<size_t, 2> e{4, 5};
  return static_cast<int>(e.extent(0) - 4);
}
" IAI_HAVE_STD_MDSPAN)
  if(NOT IAI_HAVE_STD_MDSPAN)
    message(FATAL_ERROR
      "Standard library does not provide C++26 <mdspan>. "
      "Set -DIAI_ENABLE_KOKKOS_MDSPAN=ON "
      "or use a C++26 compiler with <mdspan> support."
    )
  endif()

  check_cxx_source_compiles("
#include <mdspan>
#include <version>
#if !defined(__cpp_lib_submdspan) || __cpp_lib_submdspan < 202603L
#error \"C++26 submdspan feature-test macro missing or older than 202603L\"
#endif
int main() {
  using ext_t = std::dextents<size_t, 2>;
  ext_t e{4, 5};
  auto canon = std::canonical_slices(e, std::extent_slice<size_t, size_t, size_t>{0, 2, 1}, std::full_extent);
  auto sub_exts = std::subextents(e, std::extent_slice<size_t, size_t, size_t>{0, 2, 1}, std::full_extent);
  using result_t = std::submdspan_mapping_result<std::layout_right::mapping<decltype(sub_exts)>>;
  result_t r{};
  (void)canon;
  (void)r;
  return 0;
}
" IAI_HAVE_STD_SUBMDSPAN)

  if(layout_tiled_saved_cxx_standard)
    set(CMAKE_CXX_STANDARD "${layout_tiled_saved_cxx_standard}")
  else()
    unset(CMAKE_CXX_STANDARD)
  endif()
  if(DEFINED layout_tiled_saved_cxx_standard_required AND NOT "${layout_tiled_saved_cxx_standard_required}" STREQUAL "")
    set(CMAKE_CXX_STANDARD_REQUIRED "${layout_tiled_saved_cxx_standard_required}")
  else()
    unset(CMAKE_CXX_STANDARD_REQUIRED)
  endif()
  if(DEFINED layout_tiled_saved_cxx_extensions AND NOT "${layout_tiled_saved_cxx_extensions}" STREQUAL "")
    set(CMAKE_CXX_EXTENSIONS "${layout_tiled_saved_cxx_extensions}")
  else()
    unset(CMAKE_CXX_EXTENSIONS)
  endif()

  if(IAI_HAVE_STD_SUBMDSPAN)
    message(STATUS "submdspan support enabled (provided by standard library <mdspan>)")
  else()
    message(STATUS "submdspan support unavailable in standard library <mdspan>; submdspan_mapping disabled")
  endif()
endif()

if(IAI_ENABLE_KOKKOS_MDSPAN)
  message(STATUS "submdspan support enabled (provided by Kokkos mdspan)")
endif()

# --- PROJECT TARGETS --- #
add_subdirectory(include/layout_tiled)
add_subdirectory(include/iai)

if(IAI_ENABLE_KOKKOS_MDSPAN)
  # Install the bundled headers without upstream's CMake package scripts.
  install(DIRECTORY "${mdspan_SOURCE_DIR}/include/mdspan" "${mdspan_SOURCE_DIR}/include/experimental"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
  get_directory_property(mdspan_version DIRECTORY "${mdspan_SOURCE_DIR}" DEFINITION PROJECT_VERSION)
  install(PACKAGE_INFO mdspan EXPORT mdspanTargets VERSION ${mdspan_version})
endif()
install(PACKAGE_INFO layout_tiled EXPORT layout-tiled-targets VERSION ${PROJECT_VERSION})
install(PACKAGE_INFO iai EXPORT iai-targets VERSION ${PROJECT_VERSION})

if(IAI_BENCH_ENABLE_OMP AND (IAI_BUILD_TESTS OR IAI_BUILD_BENCHMARKS))
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

if(IAI_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.16.0)
  # Prevent GTest from getting installed along with the library
  set(INSTALL_GTEST OFF)
  FetchContent_MakeAvailable(googletest)
  add_subdirectory(tests/layout_tiled)
endif()

if(IAI_BUILD_BENCHMARKS)
  # Fork adding support for tracking L1I/L1D/LLC events
  FetchContent_Declare(
    nanobench
    GIT_REPOSITORY https://github.com/dssgabriel/nanobench.git
    GIT_TAG origin/feature/cache-perf-events
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(nanobench)
  add_subdirectory(benchmarks)
endif()
