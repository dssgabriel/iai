add_library(layout_tiled INTERFACE)
add_library(iai::layouts ALIAS layout_tiled)
set_target_properties(layout_tiled PROPERTIES EXPORT_NAME layouts)
target_compile_features(layout_tiled INTERFACE cxx_std_26)
target_sources(
  layout_tiled
  INTERFACE
    FILE_SET layout_tiled_public_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES layout_rtr.hpp layout_rtl.hpp layout_ltr.hpp layout_ltl.hpp layout_tiled_strided.hpp
    FILE_SET layout_tiled_detail_headers
    TYPE HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/include
    FILES detail/basic_tiled_mapping.hpp detail/common.hpp detail/macros.hpp
)
if(IAI_ENABLE_DEVICE_OFFLOAD)
  target_compile_definitions(layout_tiled INTERFACE IAI_ENABLE_DEVICE_OFFLOAD)
endif()
if(IAI_ENABLE_KOKKOS_MDSPAN)
  target_compile_definitions(layout_tiled INTERFACE LAYOUT_TILED_KOKKOS_MDSPAN)
  target_link_libraries(layout_tiled INTERFACE mdspan::mdspan)
endif()

install(
  TARGETS layout_tiled
  EXPORT iai-targets
  FILE_SET layout_tiled_public_headers
  FILE_SET layout_tiled_detail_headers
)
