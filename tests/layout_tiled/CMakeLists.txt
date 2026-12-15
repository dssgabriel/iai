include(Catch)

set(static_invariant_include_dirs "${PROJECT_SOURCE_DIR}/include")
set(static_invariant_compile_definitions)
if(IAI_ENABLE_KOKKOS_MDSPAN)
  list(APPEND static_invariant_include_dirs "${mdspan_SOURCE_DIR}/include")
  list(APPEND static_invariant_compile_definitions -DLAYOUT_TILED_KOKKOS_MDSPAN)
endif()
if(IAI_ENABLE_DEVICE_OFFLOAD)
  list(APPEND static_invariant_compile_definitions -DIAI_ENABLE_DEVICE_OFFLOAD)
endif()

function(expect_static_invariant_failure layout invariant diagnostic)
  try_compile(
    compile_succeeded
    SOURCE_FROM_FILE
      "static_invariant_${layout}_${invariant}.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/compile_fail/static_invariant.cpp"
    COMPILE_DEFINITIONS
      "-DLAYOUT_TILED_TEST_LAYOUT=${layout}"
      "-DLAYOUT_TILED_TEST_INVARIANT=${invariant}"
      ${static_invariant_compile_definitions}
    CMAKE_FLAGS
      "-DINCLUDE_DIRECTORIES:STRING=${static_invariant_include_dirs}"
    CXX_STANDARD
      26
    CXX_STANDARD_REQUIRED
      ON
    CXX_EXTENSIONS
      OFF
    NO_CACHE
    OUTPUT_VARIABLE
      compiler_output
  )
  if(compile_succeeded)
    message(FATAL_ERROR "Static invariant test ${layout}/${invariant} unexpectedly compiled")
  endif()
  if(NOT compiler_output MATCHES "${diagnostic}")
    message(FATAL_ERROR
      "Static invariant test ${layout}/${invariant} failed for an unexpected reason:\n${compiler_output}"
    )
  endif()
endfunction()

foreach(layout RANGE 0 3)
  expect_static_invariant_failure(${layout} 0 "all static extents must be multiples")
  expect_static_invariant_failure(${layout} 1 "product of static extents must be representable")
  expect_static_invariant_failure(${layout} 2 "tile size must be representable")
  expect_static_invariant_failure(${layout} 4 "all static extents must be multiples")
endforeach()

if(IAI_ENABLE_KOKKOS_MDSPAN OR IAI_HAVE_STD_SUBMDSPAN)
  expect_static_invariant_failure(4 1 "product of static extents must be representable")
  expect_static_invariant_failure(4 2 "tile size must be representable")
  expect_static_invariant_failure(4 3 "product of static extents must be representable")
endif()

set(
  ALL_TESTS
  common
  doc_examples
  layouts
  submdspan
  iai
  iai_md_copy
  iai_md_map
  iai_reduce
  iai_stencil
  iai_stencil_microtile
  iai_stencil_plan
  iai_tiled_strided
  iai_tuning
)

foreach(test ${ALL_TESTS})
  string(REPLACE "_" "-" name "${test}")
  set(target layout_tiled.tests.${name})
  add_executable(${target})
  target_sources(${target} PRIVATE ${test}.test.cpp)
  target_compile_options(
    ${target}
    PRIVATE
      -Wall
      -Wextra
      -Wshadow
      -Wpedantic
      -Wcast-align
      -Wconversion
      -Wmissing-include-dirs
      -Wformat=2
  )
  # Use line numbers for Catch2's generated names under -Wpedantic.
  target_compile_definitions(${target} PRIVATE CATCH_CONFIG_NO_COUNTER)
  target_compile_features(${target} PRIVATE cxx_std_26)
  set_target_properties(
    ${target}
    PROPERTIES
      CXX_EXTENSIONS
        OFF
  )
  if(test MATCHES "^iai" OR test STREQUAL "doc_examples")
    target_link_libraries(${target} PRIVATE iai::iai)
  else()
    target_link_libraries(${target} PRIVATE iai::layouts)
  endif()
  target_link_libraries(${target} PRIVATE Catch2::Catch2WithMain)

  catch_discover_tests(${target})
endforeach()
