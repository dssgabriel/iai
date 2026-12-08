add_library(iai_tuning INTERFACE)
add_library(iai::tuning ALIAS iai_tuning)
set_target_properties(iai_tuning PROPERTIES EXPORT_NAME tuning)
target_compile_features(iai_tuning INTERFACE cxx_std_23)
target_sources(
  iai_tuning
  INTERFACE
    FILE_SET tuning_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES detail/axis.hpp tuning/storage.hpp
)

add_library(iai INTERFACE)
add_library(iai::iai ALIAS iai)
target_sources(
  iai
  INTERFACE
    FILE_SET iai_public_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES bindings.hpp md_copy.hpp md_map.hpp md_reduce.hpp neighborhood.hpp stencil.hpp tuning.hpp
    FILE_SET iai_detail_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES
      detail/access_transform.hpp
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
target_link_libraries(iai INTERFACE layout_tiled::layout_tiled iai::tuning)

include(GNUInstallDirs)

install(
  EXPORT iai-targets
  FILE iai-targets.cmake
  NAMESPACE iai::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/layout-tiled
)
install(
  TARGETS iai_tuning
  EXPORT iai-targets
  FILE_SET tuning_headers
)

install(
  TARGETS iai
  EXPORT iai-targets
  FILE_SET iai_public_headers
  FILE_SET iai_detail_headers
)
