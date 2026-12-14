add_library(iai INTERFACE)
add_library(iai::iai ALIAS iai)
target_sources(
  iai
  INTERFACE
    FILE_SET iai_public_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES bindings.hpp md_copy.hpp md_map.hpp md_reduce.hpp neighborhood.hpp stencil.hpp tuning.hpp tuning/storage.hpp
    FILE_SET iai_detail_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES
      detail/access_transform.hpp
      detail/axis.hpp
      detail/projected_view.hpp
      detail/md_copy.hpp
      detail/md_map.hpp
      detail/md_reduce.hpp
      detail/layout_tiled_mapping.hpp
      detail/native_tiled_blocked_fragment_reduce.hpp
      detail/native_tiled_cache_block.hpp
      detail/native_tiled_fragment_reduce.hpp
      detail/native_tiled_reduce.hpp
      detail/native_tiled_reduce_policy.hpp
      detail/native_tiled_execution_policy.hpp
      detail/native_tiled_staged_fragment_reduce.hpp
      detail/native_tiled_view.hpp
      detail/stencil.hpp
      detail/stencil_microtile.hpp
      detail/strided_tiled_reduce.hpp
      detail/tuning_native_reduce.hpp
)
target_link_libraries(iai INTERFACE iai::layouts)

if(IAI_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_compile_definitions(iai INTERFACE IAI_ENABLE_OPENMP)
  target_link_libraries(iai INTERFACE "$<BUILD_INTERFACE:OpenMP::OpenMP_CXX>")

  # CPS cannot invoke FindOpenMP. Let the consuming GCC or Clang driver select its runtime.
  target_compile_options(iai INTERFACE "$<INSTALL_INTERFACE:-fopenmp>")
  target_link_options(iai INTERFACE "$<INSTALL_INTERFACE:-fopenmp>")
endif()

install(
  TARGETS iai
  EXPORT iai-targets
  FILE_SET iai_public_headers
  FILE_SET iai_detail_headers
)
