// tests/layout_tiled/submdspan.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include <catch2/catch_test_macros.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <layout_tiled/layout_tiled_strided.hpp>

#include "test_common.hpp"

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN) || (defined(__cpp_lib_submdspan) && __cpp_lib_submdspan >= 202603L)
#if !defined(LAYOUT_TILED_HAS_SUBMDSPAN)
#error "LAYOUT_TILED_HAS_SUBMDSPAN must be defined when C++26 submdspan is supported"
#endif
#endif

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
namespace {

struct FullExtentConvertible {
  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,google-explicit-constructor,hicpp-explicit-conversions,misc-explicit-constructor)
  constexpr operator std::full_extent_t() const noexcept {
    return std::full_extent;
  }
};

template <class Mapping, class... Slices>
concept submdspan_mapping_invocable
  = requires(const Mapping& m, Slices... slices) { submdspan_mapping(m, slices...); };

template <class IndexType, IndexType Value>
constexpr auto canonical_const() noexcept -> auto {
  return layout_tiled::detail::canonical_constant_t<IndexType, Value>{};
}

constexpr auto ext_slice(size_t offset, size_t extent, size_t stride = 1) noexcept -> auto {
  return std::extent_slice<size_t, size_t, size_t>{offset, extent, stride};
}

constexpr auto rng_slice(size_t first, size_t last, size_t stride = 1) noexcept -> auto {
  return std::range_slice<size_t, size_t, size_t>{first, last, stride};
}

template <class Fn>
auto for_each_layout(const Fn& fn) -> void {
  fn.template operator()<layout_tiled::layout_ltl>();
  fn.template operator()<layout_tiled::layout_ltr>();
  fn.template operator()<layout_tiled::layout_rtl>();
  fn.template operator()<layout_tiled::layout_rtr>();
}

template <template <size_t...> class Layout>
constexpr auto is_ltr_v = std::same_as<Layout<2, 3>, layout_tiled::layout_ltr<2, 3>>;

template <template <size_t...> class Layout>
constexpr auto is_rtl_v = std::same_as<Layout<2, 3>, layout_tiled::layout_rtl<2, 3>>;

template <template <size_t...> class Layout>
constexpr auto dynamic_submdspan_is_constexpr() -> bool {
  using extents_t = std::dextents<int, 2>;
  using layout_t  = Layout<2, 3>;
  using mapping_t = typename layout_t::template mapping<extents_t>;

  std::array<int, 24> storage{};
  for (size_t i = 0; i < storage.size(); ++i) {
    storage[i] = static_cast<int>(i);
  }
  const mapping_t mapping(extents_t(4, 6));
  const std::mdspan<int, extents_t, layout_t> src(storage.data(), mapping);
  const auto sub = std::submdspan(src, std::pair<int, int>{1, 3}, std::full_extent);
  const auto res = submdspan_mapping(mapping, std::extent_slice<int, int, int>{1, 2, 1}, std::full_extent);
  return res.offset == static_cast<size_t>(mapping(1, 0)) && res.mapping.extents().extent(0) == 2
         && res.mapping.extents().extent(1) == 6 && res.mapping(1, 5) == mapping(2, 5) - static_cast<int>(res.offset)
         && (&sub[1, 5] == &src[2, 5]);
}

template <template <size_t...> class Layout>
consteval auto large_empty_submdspan_has_no_overflow() -> bool {
  using ext_t = std::dextents<int, 3>;
  const typename Layout<1, 1, 1>::template mapping<ext_t> m1(ext_t(50'000, 50'000, 0));
  const typename Layout<1, 1, 1>::template mapping<ext_t> m2(ext_t(0, 50'000, 50'000));
  const auto r1
    = submdspan_mapping(m1, std::extent_slice<int, int, int>{0, 10, 1}, std::full_extent, std::full_extent);
  const auto r2
    = submdspan_mapping(m2, std::full_extent, std::extent_slice<int, int, int>{0, 10, 1}, std::full_extent);
  return r1.offset == 0 && r1.mapping.required_span_size() == 0 && r2.offset == 0
         && r2.mapping.required_span_size() == 0;
}

template <template <size_t...> class Layout>
auto check_constraints() -> void {
  using extents_t     = std::dextents<size_t, 2>;
  using mapping_t     = typename Layout<2, 3>::template mapping<extents_t>;
  using sub_mapping_t = layout_tiled::layout_tiled_strided<2, 3>::mapping<extents_t>;
  using int_mapping_t = typename Layout<2, 3>::template mapping<std::dextents<int, 2>>;
  using cw_zero_t     = decltype(canonical_const<size_t, 0>());
  using cw_one_t      = decltype(canonical_const<size_t, 1>());
  using cw_two_t      = decltype(canonical_const<size_t, 2>());

  // Valid canonical slices accepted on both base and sub-mapping.
  static_assert(submdspan_mapping_invocable<mapping_t, std::full_extent_t, std::full_extent_t>);
  static_assert(submdspan_mapping_invocable<mapping_t, size_t, std::full_extent_t>);
  static_assert(submdspan_mapping_invocable<mapping_t, cw_one_t, std::full_extent_t>);
  static_assert(submdspan_mapping_invocable<mapping_t, std::extent_slice<size_t, size_t, size_t>, std::full_extent_t>);
  static_assert(
    submdspan_mapping_invocable<mapping_t, std::extent_slice<size_t, cw_zero_t, cw_zero_t>, std::full_extent_t>
  );
  static_assert(submdspan_mapping_invocable<sub_mapping_t, std::full_extent_t, std::full_extent_t>);
  static_assert(submdspan_mapping_invocable<sub_mapping_t, size_t, std::extent_slice<size_t, size_t, size_t>>);
  static_assert(submdspan_mapping_invocable<sub_mapping_t, cw_one_t, cw_one_t>);

  // Non-canonical and invalid slices rejected ([mdspan.sub.map.sliceable]).
  static_assert(!submdspan_mapping_invocable<mapping_t, std::pair<size_t, size_t>, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, std::tuple<size_t, size_t>, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, std::complex<size_t>, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, std::range_slice<size_t, size_t, size_t>, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, FullExtentConvertible, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, int, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, double, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, bool, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, const char*, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, std::extent_slice<int, int, int>, std::full_extent_t>);
  static_assert(
    !submdspan_mapping_invocable<mapping_t, std::extent_slice<size_t, cw_two_t, cw_zero_t>, std::full_extent_t>
  );
  static_assert(!submdspan_mapping_invocable<mapping_t, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<mapping_t, std::full_extent_t, std::full_extent_t, std::full_extent_t>);

  static_assert(!submdspan_mapping_invocable<sub_mapping_t, std::pair<size_t, size_t>, std::full_extent_t>);
  static_assert(
    !submdspan_mapping_invocable<sub_mapping_t, std::range_slice<size_t, size_t, size_t>, std::full_extent_t>
  );
  static_assert(!submdspan_mapping_invocable<sub_mapping_t, FullExtentConvertible, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<sub_mapping_t, double, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<sub_mapping_t, const char*, std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<sub_mapping_t, std::full_extent_t>);

  static_assert(submdspan_mapping_invocable<int_mapping_t, decltype(canonical_const<int, 1>()), std::full_extent_t>);
  static_assert(!submdspan_mapping_invocable<int_mapping_t, std::integral_constant<int, -1>, std::full_extent_t>);
  if constexpr (!std::same_as<cw_one_t, std::integral_constant<size_t, 1>>) {
    static_assert(!submdspan_mapping_invocable<mapping_t, std::integral_constant<size_t, 1>, std::full_extent_t>);
    static_assert(!submdspan_mapping_invocable<sub_mapping_t, std::integral_constant<size_t, 1>, std::full_extent_t>);
  }
#if defined(__cpp_lib_constant_wrapper)
  if constexpr (std::same_as<decltype(canonical_const<int, 1>()), decltype(std::cw<1>)>) {
    static_assert(!submdspan_mapping_invocable<int_mapping_t, decltype(std::cw<-1>), std::full_extent_t>);
    static_assert(submdspan_mapping_invocable<int_mapping_t, decltype(std::cw<1>), std::full_extent_t>);
    static_assert(!submdspan_mapping_invocable<mapping_t, decltype(std::cw<true>), std::full_extent_t>);
    static_assert(!submdspan_mapping_invocable<mapping_t, decltype(std::cw<'a'>), std::full_extent_t>);
    static_assert(!submdspan_mapping_invocable<mapping_t, decltype(std::cw<1.5>), std::full_extent_t>);
  }
#endif

  // LayoutMapping requirements & operator() constraints.
  static_assert(std::copyable<sub_mapping_t>);
  static_assert(std::equality_comparable<sub_mapping_t>);
  static_assert(std::is_nothrow_move_constructible_v<sub_mapping_t>);
  static_assert(std::is_nothrow_move_assignable_v<sub_mapping_t>);
  static_assert(std::is_nothrow_swappable_v<sub_mapping_t>);
  static_assert(std::same_as<typename sub_mapping_t::layout_type::template mapping<extents_t>, sub_mapping_t>);
  static_assert(operator_constraints<sub_mapping_t, size_t, size_t>);
  static_assert(operator_constraints<sub_mapping_t, IntType, IntType>);
  static_assert(operator_constraints<sub_mapping_t, IntTypeNC, IntTypeNC>);
  static_assert(operator_constraints<sub_mapping_t, MoveOnlyIdx, MoveOnlyIdx>);
  static_assert(operator_constraints<sub_mapping_t, RvalueOnlyIdx, RvalueOnlyIdx>);
  static_assert(operator_constraints<mapping_t, MoveOnlyIdx, MoveOnlyIdx>);
  static_assert(operator_constraints<mapping_t, RvalueOnlyIdx, RvalueOnlyIdx>);
  static_assert(!operator_constraints<sub_mapping_t, ThrowingInt, size_t>);
  static_assert(!operator_constraints<sub_mapping_t, size_t>);
  static_assert(!operator_constraints<mapping_t, ThrowingInt, size_t>);

  // Base -> layout_tiled_strided convertibility & static empty/unit properties.
  static_assert(std::convertible_to<mapping_t, sub_mapping_t>);
  static_assert(!std::constructible_from<layout_tiled::layout_tiled_strided<4, 3>::mapping<extents_t>, mapping_t>);
  using static_empty_t
    = layout_tiled::layout_tiled_strided<2, 3>::mapping<std::extents<size_t, 0, std::dynamic_extent>>;
  using static_unit_t = layout_tiled::layout_tiled_strided<2, 3>::mapping<std::extents<size_t, 1, 1>>;
  using unit_tile_t   = layout_tiled::layout_tiled_strided<1, 1>::mapping<extents_t>;
  static_assert(static_empty_t::is_always_exhaustive() && static_empty_t::is_always_strided());
  static_assert(static_unit_t::is_always_exhaustive() && static_unit_t::is_always_strided());
  static_assert(unit_tile_t::is_always_strided());

  static_assert(dynamic_submdspan_is_constexpr<Layout>());
  static_assert(large_empty_submdspan_has_no_overflow<Layout>());
}

} // namespace

TEST_CASE("submdspan.constraints-and-constexpr", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() { check_constraints<Layout>(); });

  // Large static empty default construction must not overflow.
  constexpr layout_tiled::layout_tiled_strided<1, 1, 1>::mapping<std::extents<int, 0, 50'000, 50'000>> empty_static{};
  static_assert(empty_static.required_span_size() == 0);
  static_assert(empty_static.is_always_exhaustive() && empty_static.is_always_strided());
  CHECK(empty_static.is_strided());
  CHECK(empty_static.stride(0) == 0);
  CHECK(empty_static.stride(1) == 0);
}

TEST_CASE("submdspan.fast-paths", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() {
    using extents_t = std::dextents<size_t, 2>;
    using layout_t  = Layout<2, 3>;
    using mapping_t = typename layout_t::template mapping<extents_t>;

    std::array<int, 24> storage{};
    for (size_t i = 0; i < storage.size(); ++i) {
      storage[i] = static_cast<int>(i);
    }
    const mapping_t m(extents_t(4, 6));
    const std::mdspan<int, extents_t, layout_t> src(storage.data(), m);

    // Fast path 1: all full_extent returns original tiled mapping directly.
    const auto full = std::submdspan(src, std::full_extent, std::full_extent);
    static_assert(std::same_as<typename decltype(full)::layout_type, layout_t>);
    CHECK(full.mapping() == m);
    CHECK((&full[3, 5]) == (&src[3, 5]));

    const auto converted_full = std::submdspan(src, FullExtentConvertible{}, std::full_extent);
    static_assert(std::same_as<typename decltype(converted_full)::layout_type, layout_t>);
    CHECK((&converted_full[3, 5]) == (&src[3, 5]));

    // Fast path 2a: rank-0 scalar -> std::layout_right, plus nested rank-0 slicing.
    const auto scalar = std::submdspan(src, size_t{2}, size_t{4});
    static_assert(decltype(scalar)::rank() == 0);
    static_assert(std::same_as<typename decltype(scalar)::layout_type, std::layout_right>);
    static_assert(std::remove_cvref_t<decltype(scalar.mapping())>::is_always_exhaustive());
    static_assert(std::remove_cvref_t<decltype(scalar.mapping())>::is_always_strided());
    CHECK((&scalar[]) == (&src[2, 4]));
    CHECK(scalar.mapping().required_span_size() == size_t{1});

    const auto nested_scalar_map = submdspan_mapping(scalar.mapping());
    CHECK(nested_scalar_map.offset == size_t{0});
    CHECK(nested_scalar_map.mapping.required_span_size() == size_t{1});
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN) || !defined(__GLIBCXX__) || defined(__clang__)
    const auto nested_scalar = std::submdspan(scalar);
    CHECK((&nested_scalar[]) == (&src[2, 4]));
#endif

    // Fast path 2b: statically empty -> std::layout_right.
    const auto static_empty = std::submdspan(
      src,
      std::extent_slice{size_t{0}, canonical_const<size_t, 0>(), canonical_const<size_t, 0>()},
      std::full_extent
    );
    static_assert(std::same_as<typename decltype(static_empty)::layout_type, std::layout_right>);
    CHECK(static_empty.mapping().required_span_size() == size_t{0});

    // Fast path 3a: compile-time tile-multiple strides -> std::layout_stride.
    const auto step_sub = submdspan_mapping(
      m,
      std::extent_slice{size_t{1}, size_t{2}, canonical_const<size_t, 2>()},
      std::extent_slice{size_t{2}, size_t{2}, canonical_const<size_t, 3>()}
    );
    static_assert(std::same_as<typename decltype(step_sub.mapping)::layout_type, std::layout_stride>);
    CHECK(step_sub.offset == m(1, 2));
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        CHECK(step_sub.mapping(i, j) == m(1 + 2 * i, 2 + 3 * j) - step_sub.offset);
      }
    }

    // Fast path 3b: collapsed row (rtl -> layout_stride) and column (ltr -> layout_stride).
    const auto row = submdspan_mapping(m, size_t{1}, std::full_extent);
    using row_layout_t
      = std::conditional_t<is_rtl_v<Layout>, std::layout_stride, layout_tiled::layout_tiled_strided<3>>;
    static_assert(std::same_as<typename decltype(row.mapping)::layout_type, row_layout_t>);
    CHECK(row.offset == m(1, 0));
    CHECK(row.mapping.required_span_size() == m(1, 5) - m(1, 0) + 1);
    CHECK(row.mapping.is_strided() == is_rtl_v<Layout>);
    for (size_t j = 0; j < 6; ++j) {
      CHECK(row.mapping(j) == m(1, j) - row.offset);
      if constexpr (is_rtl_v<Layout>) {
        CHECK(row.mapping(j) == j * row.mapping.stride(0));
      }
    }

    const auto col = submdspan_mapping(m, std::full_extent, size_t{2});
    using col_layout_t
      = std::conditional_t<is_ltr_v<Layout>, std::layout_stride, layout_tiled::layout_tiled_strided<2>>;
    static_assert(std::same_as<typename decltype(col.mapping)::layout_type, col_layout_t>);
    CHECK(col.offset == m(0, 2));
    CHECK(col.mapping.required_span_size() == m(3, 2) - m(0, 2) + 1);
    CHECK(col.mapping.is_strided() == is_ltr_v<Layout>);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(col.mapping(i) == m(i, 2) - col.offset);
      if constexpr (is_ltr_v<Layout>) {
        CHECK(col.mapping(i) == i * col.mapping.stride(0));
      }
    }

    // Fast path 3c: 1D base tiled layout -> std::layout_stride.
    std::array<int, 12> buf1d{};
    const typename Layout<4>::template mapping<std::dextents<size_t, 1>> m1d(std::dextents<size_t, 1>(12));
    const std::mdspan<int, std::dextents<size_t, 1>, Layout<4>> s1d(buf1d.data(), m1d);
    const auto sub1d = std::submdspan(s1d, rng_slice(1, 10, 2));
    static_assert(std::same_as<typename decltype(sub1d)::layout_type, std::layout_stride>);
    CHECK(sub1d.extent(0) == size_t{5});
    for (size_t i = 0; i < 5; ++i) {
      CHECK((&sub1d[i]) == (&s1d[1 + 2 * i]));
    }
  });
}

TEST_CASE("submdspan.stridedness-canonicalization-and-equality", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() {
    using extents_t = std::dextents<size_t, 2>;
    using mapping_t = typename Layout<2, 3>::template mapping<extents_t>;
    const mapping_t m(extents_t(4, 6));

    // Cross-tile 3x3 slice: non-exhaustive and non-strided on all 4 layouts.
    const auto cross = submdspan_mapping(m, ext_slice(1, 3), ext_slice(2, 3));
    static_assert(
      std::same_as<typename decltype(cross.mapping)::layout_type, layout_tiled::layout_tiled_strided<2, 3>>
    );
    CHECK(cross.offset == m(1, 2));
    CHECK(cross.mapping.required_span_size() == m(3, 4) - m(1, 2) + 1);
    CHECK_FALSE(cross.mapping.is_exhaustive());
    CHECK_FALSE(cross.mapping.is_strided());
    CHECK(cross.mapping.is_unique());
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(cross.mapping(i, j) == m(1 + i, 2 + j) - cross.offset);
      }
    }

    // Extent-2 dim 0 + cross-tile dim 1: strided iff rtl.
    const auto ext2 = submdspan_mapping(m, ext_slice(1, 2), ext_slice(2, 3));
    CHECK(ext2.mapping.is_strided() == is_rtl_v<Layout>);
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(ext2.mapping(i, j) == m(1 + i, 2 + j) - ext2.offset);
        if constexpr (is_rtl_v<Layout>) {
          CHECK(ext2.mapping(i, j) == i * ext2.mapping.stride(0) + j * ext2.mapping.stride(1));
        }
      }
    }

    // Single-tile aligned slice: exhaustive AND strided.
    const auto tile11 = submdspan_mapping(m, ext_slice(2, 2), ext_slice(3, 3));
    CHECK(tile11.mapping.required_span_size() == size_t{6});
    CHECK(tile11.mapping.is_exhaustive());
    CHECK(tile11.mapping.is_strided());
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(tile11.mapping(i, j) == m(2 + i, 3 + j) - tile11.offset);
        CHECK(tile11.mapping(i, j) == i * tile11.mapping.stride(0) + j * tile11.mapping.stride(1));
      }
    }

    // Tile-stride multiple slice (runtime step == tile extent): strided across tiles.
    const auto tstride_b = submdspan_mapping(m, ext_slice(1, 2, 2), ext_slice(2, 2, 3));
    CHECK_FALSE(tstride_b.mapping.is_exhaustive());
    CHECK(tstride_b.mapping.is_strided());
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        CHECK(tstride_b.mapping(i, j) == i * tstride_b.mapping.stride(0) + j * tstride_b.mapping.stride(1));
      }
    }

    // Semantic operator== across canonicalization cases.
    const auto left  = submdspan_mapping(m, ext_slice(0, 3), std::full_extent);
    const auto right = submdspan_mapping(m, ext_slice(1, 3), std::full_extent);
    CHECK((left.mapping == right.mapping) == is_ltr_v<Layout>);
    CHECK(
      submdspan_mapping(m, ext_slice(0, 3), ext_slice(0, 4)).mapping
      != submdspan_mapping(m, ext_slice(1, 3), ext_slice(1, 4)).mapping
    );
    const auto tile00 = submdspan_mapping(m, ext_slice(0, 2), ext_slice(0, 3));
    CHECK(tile00.mapping == tile11.mapping);
    CHECK(
      submdspan_mapping(m, ext_slice(0, 2), ext_slice(0, 2)).mapping
      == submdspan_mapping(m, ext_slice(0, 2), ext_slice(1, 2)).mapping
    );
    CHECK(tile00.mapping == submdspan_mapping(mapping_t(extents_t(8, 12)), ext_slice(0, 2), ext_slice(0, 3)).mapping);
    CHECK(submdspan_mapping(m, ext_slice(0, 2, 2), ext_slice(0, 2, 3)).mapping == tstride_b.mapping);

    // Extent-1 arbitrary stride & huge-stride reslice must not overflow.
    constexpr auto max_sz = (std::numeric_limits<size_t>::max)();
    const auto unit_a     = submdspan_mapping(m, ext_slice(1, 1, 1), ext_slice(2, 1, 0));
    const auto unit_b     = submdspan_mapping(m, ext_slice(1, 1, max_sz), ext_slice(2, 1, max_sz));
    CHECK(unit_a.mapping == unit_b.mapping);
    CHECK((unit_b.mapping.is_exhaustive() && unit_b.mapping.is_strided()));
    CHECK(unit_b.mapping.stride(0) == size_t{0});
    CHECK(unit_b.mapping.stride(1) == size_t{0});
    const auto resliced = submdspan_mapping(unit_b.mapping, ext_slice(0, 1, max_sz), std::full_extent);
    CHECK(resliced.offset == size_t{0});
    CHECK(resliced.mapping(0, 0) == size_t{0});

    // Wraps-on-every-step (r=2, s=3, T=4, ext=3 vs ext=4) & large stride > T nested modulo wraparound.
    const typename Layout<4, 4>::template mapping<extents_t> big(extents_t(16, 16));
    const auto every_wrap = submdspan_mapping(big, ext_slice(2, 3, 3), ext_slice(0, 2, 1));
    CHECK(every_wrap.mapping.is_strided());
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        CHECK(every_wrap.mapping(i, j) == big(2 + 3 * i, j) - every_wrap.offset);
        CHECK(every_wrap.mapping(i, j) == i * every_wrap.mapping.stride(0) + j * every_wrap.mapping.stride(1));
      }
    }
    const auto not_every_wrap = submdspan_mapping(big, ext_slice(2, 4, 3), ext_slice(0, 2, 1));
    CHECK(not_every_wrap.mapping.is_strided() == is_ltr_v<Layout>);
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        CHECK(not_every_wrap.mapping(i, j) == big(2 + 3 * i, j) - not_every_wrap.offset);
      }
    }
    const auto big_stride  = submdspan_mapping(big, ext_slice(1, 3, 5), ext_slice(3, 4, 3));
    const auto nested_wrap = submdspan_mapping(big_stride.mapping, ext_slice(1, 2, 1), ext_slice(1, 3, 1));
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(
          nested_wrap.mapping(i, j) + big_stride.offset + nested_wrap.offset == big(1 + 5 * (1 + i), 3 + 3 * (1 + j))
        );
      }
    }
  });
}

TEST_CASE("submdspan.conversions-defaults-and-custom-indices", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() {
    using extents_t = std::dextents<size_t, 2>;
    const typename Layout<2, 3>::template mapping<extents_t> m(extents_t(4, 6));

    // Move-only & rvalue-only index types on both base and layout_tiled_strided mappings.
    CHECK(m(MoveOnlyIdx(1), MoveOnlyIdx(2)) == m(size_t{1}, size_t{2}));
    CHECK(m(RvalueOnlyIdx(3), RvalueOnlyIdx(5)) == m(size_t{3}, size_t{5}));

    // Base tiled mapping -> layout_tiled_strided converting constructor + full_extent fast path.
    const layout_tiled::layout_tiled_strided<2, 3>::mapping<extents_t> strided(m);
    CHECK(strided.extents() == m.extents());
    CHECK(strided.required_span_size() == m.required_span_size());
    CHECK(strided.is_exhaustive());
    CHECK_FALSE(strided.is_strided());
    CHECK(strided(MoveOnlyIdx(1), MoveOnlyIdx(2)) == m(1, 2));
    CHECK(strided(RvalueOnlyIdx(2), RvalueOnlyIdx(4)) == m(2, 4));
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 6; ++j) {
        CHECK(strided(i, j) == m(i, j));
      }
    }
    const auto full_sub = submdspan_mapping(strided, std::full_extent, std::full_extent);
    static_assert(
      std::same_as<decltype(full_sub.mapping), layout_tiled::layout_tiled_strided<2, 3>::mapping<extents_t>>
    );
    CHECK(full_sub.offset == size_t{0});
    CHECK(full_sub.mapping == strided);

    // Static -> dynamic and cross-index_type converting constructors on layout_tiled_strided.
    const auto static_sub = submdspan_mapping(
      m,
      std::extent_slice{size_t{1}, canonical_const<size_t, 2>(), canonical_const<size_t, 1>()},
      std::extent_slice{size_t{2}, canonical_const<size_t, 3>(), canonical_const<size_t, 1>()}
    );
    using dyn_sub_t = layout_tiled::layout_tiled_strided<2, 3>::mapping<extents_t>;
    using int_sub_t = layout_tiled::layout_tiled_strided<2, 3>::mapping<std::dextents<int, 2>>;
    static_assert(std::convertible_to<decltype(static_sub.mapping), dyn_sub_t>);
    static_assert(std::constructible_from<int_sub_t, dyn_sub_t> && !std::convertible_to<dyn_sub_t, int_sub_t>);
    const dyn_sub_t dyn_sub(static_sub.mapping);
    const int_sub_t int_sub(dyn_sub);
    CHECK(dyn_sub == static_sub.mapping);
    CHECK(int_sub == dyn_sub);
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK(dyn_sub(i, j) == static_sub.mapping(i, j));
        CHECK(static_cast<size_t>(int_sub(static_cast<int>(i), static_cast<int>(j))) == dyn_sub(i, j));
      }
    }
  });

  // Default construction (dynamic empty & valid static).
  const layout_tiled::layout_tiled_strided<2, 3>::mapping<std::dextents<size_t, 2>> dyn_default{};
  CHECK(dyn_default.required_span_size() == size_t{0});
  CHECK((dyn_default.is_exhaustive() && dyn_default.is_strided()));
  CHECK(dyn_default.stride(0) == size_t{0});

  const layout_tiled::layout_tiled_strided<2, 3>::mapping<std::extents<size_t, 4, 6>> static_default{};
  CHECK(static_default.required_span_size() == size_t{24});
  CHECK(static_default.is_exhaustive());
  CHECK_FALSE(static_default.is_strided());
}

TEST_CASE("submdspan.nested-3d-and-4d", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() {
    // Flat repeated slicing (depth 1 -> 2 -> 3 -> 1D) without type nesting.
    std::array<int, 24> buf2d{};
    using ext2d_t = std::dextents<size_t, 2>;
    const typename Layout<2, 3>::template mapping<ext2d_t> m2d(ext2d_t(4, 6));
    const std::mdspan<int, ext2d_t, Layout<2, 3>> s2d(buf2d.data(), m2d);

    const auto outer = std::submdspan(s2d, std::pair<size_t, size_t>{0, 4}, std::pair<size_t, size_t>{1, 6});
    static_assert(std::same_as<typename decltype(outer)::layout_type, layout_tiled::layout_tiled_strided<2, 3>>);
    const auto nested2d = std::submdspan(outer, std::pair<size_t, size_t>{1, 3}, std::pair<size_t, size_t>{1, 4});
    static_assert(std::same_as<typename decltype(nested2d)::layout_type, typename decltype(outer)::layout_type>);
    CHECK(nested2d.mapping().required_span_size() == m2d(2, 4) - m2d(1, 2) + 1);
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK((&nested2d[i, j]) == (&s2d[1 + i, 2 + j]));
      }
    }
    const auto depth3 = std::submdspan(nested2d, std::pair<size_t, size_t>{0, 2}, std::pair<size_t, size_t>{1, 3});
    static_assert(std::same_as<typename decltype(depth3)::layout_type, typename decltype(outer)::layout_type>);
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        CHECK((&depth3[i, j]) == (&s2d[1 + i, 3 + j]));
      }
    }
    const auto nested1d = std::submdspan(outer, rng_slice(0, 4, 2), std::integral_constant<size_t, 2>{});
    static_assert(std::same_as<typename decltype(nested1d)::layout_type, layout_tiled::layout_tiled_strided<2>>);
    CHECK((&nested1d[0]) == (&s2d[0, 3]));
    CHECK((&nested1d[1]) == (&s2d[2, 3]));

    // 3D middle-dimension collapse + nested 1D.
    std::array<int, 96> buf3d{};
    using ext3d_t = std::dextents<size_t, 3>;
    const typename Layout<2, 3, 2>::template mapping<ext3d_t> m3d(ext3d_t(4, 6, 4));
    const std::mdspan<int, ext3d_t, Layout<2, 3, 2>> s3d(buf3d.data(), m3d);
    const auto slice2d
      = std::submdspan(s3d, std::pair<size_t, size_t>{1, 4}, size_t{2}, std::pair<size_t, size_t>{1, 4});
    static_assert(std::same_as<typename decltype(slice2d)::layout_type, layout_tiled::layout_tiled_strided<2, 2>>);
    CHECK(slice2d.mapping().required_span_size() == m3d(3, 2, 3) - m3d(1, 2, 1) + 1);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t k = 0; k < 3; ++k) {
        CHECK((&slice2d[i, k]) == (&s3d[1 + i, 2, 1 + k]));
      }
    }
    const auto slice1d = std::submdspan(slice2d, rng_slice(0, 3, 2), size_t{1});
    static_assert(std::same_as<typename decltype(slice1d)::layout_type, layout_tiled::layout_tiled_strided<2>>);
    CHECK(slice1d.mapping().is_strided());
    CHECK((&slice1d[0]) == (&s3d[1, 2, 2]));
    CHECK((&slice1d[1]) == (&s3d[3, 2, 2]));

    // 4D non-adjacent collapse (dims 0 and 2 collapsed, dims 1 and 3 kept).
    std::array<int, 256> buf4d{};
    using ext4d_t = std::dextents<size_t, 4>;
    const typename Layout<2, 2, 2, 2>::template mapping<ext4d_t> m4d(ext4d_t(4, 4, 4, 4));
    const std::mdspan<int, ext4d_t, Layout<2, 2, 2, 2>> s4d(buf4d.data(), m4d);
    const auto sub4d
      = std::submdspan(s4d, size_t{1}, std::pair<size_t, size_t>{1, 4}, size_t{2}, std::pair<size_t, size_t>{1, 4});
    static_assert(std::same_as<typename decltype(sub4d)::layout_type, layout_tiled::layout_tiled_strided<2, 2>>);
    for (size_t j = 0; j < 3; ++j) {
      for (size_t l = 0; l < 3; ++l) {
        CHECK((&sub4d[j, l]) == (&s4d[1, 1 + j, 2, 1 + l]));
      }
    }
  });
}

TEST_CASE("submdspan.end-to-end-slice-kinds-empty-and-signed", "[submdspan]") {
  for_each_layout([]<template <size_t...> class Layout>() {
    std::array<int, 24> storage{};
    for (size_t i = 0; i < storage.size(); ++i) {
      storage[i] = static_cast<int>(i);
    }
    using ext_t = std::dextents<size_t, 2>;
    const typename Layout<2, 3>::template mapping<ext_t> m(ext_t(4, 6));
    const std::mdspan<int, ext_t, Layout<2, 3>> src(storage.data(), m);

#if !defined(LAYOUT_TILED_KOKKOS_MDSPAN) || __cpp_lib_tuple_like >= 202311L
    const auto complex_range = std::submdspan(src, std::complex<size_t>{1, 3}, std::full_extent);
    CHECK(complex_range.extent(0) == size_t{2});
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 6; ++j) {
        CHECK((&complex_range[i, j]) == (&src[1 + i, j]));
      }
    }
#endif

    const auto indexed = std::submdspan(src, std::integral_constant<size_t, 1>{}, std::full_extent);
    static_assert(decltype(indexed)::rank() == 1);
    for (size_t j = 0; j < 6; ++j) {
      CHECK((&indexed[j]) == (&src[1, j]));
    }

    const auto strided = std::submdspan(src, rng_slice(0, 4, 2), rng_slice(1, 6, 2));
    CHECK(strided.extent(0) == size_t{2});
    CHECK(strided.extent(1) == size_t{3});
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        CHECK((&strided[i, j]) == (&src[2 * i, 1 + 2 * j]));
      }
    }

    // Dynamic empty, LWG 4060 past-the-end, and nested empty slices.
    const auto empty = std::submdspan(src, std::pair<size_t, size_t>{1, 1}, std::full_extent);
    CHECK(empty.mapping().required_span_size() == size_t{0});
    CHECK((empty.mapping().is_exhaustive() && empty.mapping().is_strided()));
    CHECK(empty.mapping().stride(0) == size_t{0});
    CHECK(empty.mapping().stride(1) == size_t{0});

    const auto end_empty = std::submdspan(src, std::pair<size_t, size_t>{4, 4}, std::full_extent);
    CHECK(end_empty.mapping().required_span_size() == size_t{0});
    CHECK(end_empty.data_handle() == storage.data() + m.required_span_size());

    const auto nested_empty = std::submdspan(empty, std::full_extent, std::pair<size_t, size_t>{2, 5});
    CHECK(nested_empty.extent(0) == size_t{0});
    CHECK(nested_empty.extent(1) == size_t{3});
    CHECK(nested_empty.mapping().required_span_size() == size_t{0});

    // Signed index_type end-to-end.
    using int_ext_t = std::dextents<int, 2>;
    using int_map_t = typename Layout<2, 3>::template mapping<int_ext_t>;
    const int_map_t int_m(int_ext_t(4, 6));
    const std::mdspan<int, int_ext_t, Layout<2, 3>> int_src(storage.data(), int_m);
    CHECK(int_map_t::textents() == (std::array<int, 2>{2, 3}));
    CHECK(int_map_t::tile_size() == 6);
    const auto int_indexed = std::submdspan(int_src, int{1}, std::full_extent);
    for (int j = 0; j < 6; ++j) {
      CHECK((&int_indexed[j]) == (&int_src[1, j]));
    }
    CHECK(int_indexed.mapping()(IntType(5)) == int_indexed.mapping()(5));
  });
}

TEST_CASE("submdspan.inspection-accessors", "[submdspan]") {
  // Compile-time constexpr verification on a 3D layout_rtr<4, 4, 4> fixed-i plane
  constexpr auto check_constexpr = []() consteval {
    using map3 = layout_tiled::layout_rtr<4, 4, 4>::mapping<std::extents<size_t, 8, 12, 16>>;
    const map3 src{};
    const auto sub = submdspan_mapping(src, size_t{2}, std::full_extent, std::full_extent);
    const auto& m  = sub.mapping;
    if (!m.is_tile_aligned() || !m.is_contiguous_tiled() || m.is_strided()) {
      return false;
    }
    if (m.tile_offset(0) != 0 || m.tile_offset(1) != 0 || m.slice_stride(0) != 1 || m.slice_stride(1) != 1) {
      return false;
    }
    if (m.elem_step(0) != 4 || m.elem_step(1) != 1) {
      return false;
    }
    if (m.tile_stride(0) != 256 || m.tile_stride(1) != 64) {
      return false;
    }
    if (m.tile_grid_strides() != std::array<size_t, 2>{256, 64}) {
      return false;
    }
    if (m.tile_jump(0) != 240 || m.tile_jump(1) != 60) {
      return false;
    }
    return !m.is_dim_strided(0) && !m.is_dim_strided(1) && m.is_dim_tile_aligned(0) && m.is_dim_tile_aligned(1)
           && m.is_dim_contiguous_tiled(0) && m.is_dim_contiguous_tiled(1);
  };
  static_assert(check_constexpr());

  // Runtime checks across fixed-i, fixed-k, aligned subdomain, unaligned, single-tile strided, strided-step, empty
  using ext3 = std::dextents<size_t, 3>;
  using map3 = layout_tiled::layout_rtr<4, 4, 4>::mapping<ext3>;
  const map3 src_map(ext3(16, 16, 16));
  std::vector<int> buf(src_map.required_span_size(), 0);
  const std::mdspan<int, ext3, layout_tiled::layout_rtr<4, 4, 4>> src(buf.data(), src_map);

  // Fixed-k plane: non-unit inner elem_step (16, 4), still tile-aligned!
  const auto fixed_k = std::submdspan(src, std::full_extent, std::full_extent, size_t{3});
  CHECK(fixed_k.mapping().is_tile_aligned());
  CHECK(fixed_k.mapping().is_contiguous_tiled());
  CHECK_FALSE(fixed_k.mapping().is_strided());
  CHECK(fixed_k.mapping().elem_step(0) == size_t{16});
  CHECK(fixed_k.mapping().elem_step(1) == size_t{4});
  CHECK(fixed_k.mapping().tile_stride(0) == size_t{1024});
  CHECK(fixed_k.mapping().tile_stride(1) == size_t{256});
  CHECK(fixed_k.mapping().tile_grid_strides() == (std::array<size_t, 2>{1024, 256}));

  // Aligned subdomain: {4, 12} x {4, 12}
  const auto aligned_sub = std::submdspan(fixed_k, std::pair<size_t, size_t>{4, 12}, std::pair<size_t, size_t>{4, 12});
  CHECK(aligned_sub.mapping().is_tile_aligned());
  CHECK(aligned_sub.mapping().is_contiguous_tiled());
  CHECK(aligned_sub.mapping().tile_offset(0) == size_t{0});
  CHECK(aligned_sub.mapping().tile_offset(1) == size_t{0});

  // Unaligned contiguous slice: {1, 15} x {2, 13}
  const auto unaligned = std::submdspan(fixed_k, std::pair<size_t, size_t>{1, 15}, std::pair<size_t, size_t>{2, 13});
  CHECK_FALSE(unaligned.mapping().is_tile_aligned());
  CHECK(unaligned.mapping().is_contiguous_tiled());
  CHECK(unaligned.mapping().tile_offset(0) == size_t{1});
  CHECK(unaligned.mapping().tile_offset(1) == size_t{2});
  CHECK(unaligned.mapping().slice_stride(0) == size_t{1});
  CHECK(unaligned.mapping().slice_stride(1) == size_t{1});

  // Single-tile strided slice: {0, 4} x {0, 4}
  const auto single_tile = std::submdspan(fixed_k, std::pair<size_t, size_t>{0, 4}, std::pair<size_t, size_t>{0, 4});
  CHECK(single_tile.mapping().is_strided());
  CHECK(single_tile.mapping().is_dim_strided(0));
  CHECK(single_tile.mapping().is_dim_strided(1));
  CHECK(single_tile.mapping().is_tile_aligned());
  CHECK(single_tile.mapping().tile_jump(0) == size_t{0});
  CHECK(single_tile.mapping().tile_jump(1) == size_t{0});
  CHECK(single_tile.mapping().elem_step(0) == single_tile.mapping().stride(0));
  CHECK(single_tile.mapping().elem_step(1) == single_tile.mapping().stride(1));

  // Non-unit strided slice: step 2 along dim 0
  const auto stepped = std::submdspan(fixed_k, rng_slice(0, 16, 2), std::full_extent);
  CHECK_FALSE(stepped.mapping().is_strided());
  CHECK_FALSE(stepped.mapping().is_contiguous_tiled());
  CHECK_FALSE(stepped.mapping().is_tile_aligned());
  CHECK_FALSE(stepped.mapping().is_dim_contiguous_tiled(0));
  CHECK(stepped.mapping().is_dim_contiguous_tiled(1));
  CHECK(stepped.mapping().slice_stride(0) == size_t{2});

  // Empty slice
  const auto empty = std::submdspan(fixed_k, std::pair<size_t, size_t>{4, 4}, std::full_extent);
  CHECK(empty.mapping().is_strided());
  CHECK(empty.mapping().is_tile_aligned());
  CHECK(empty.mapping().is_contiguous_tiled());
  CHECK(empty.mapping().tile_stride(0) == size_t{0});
  CHECK(empty.mapping().tile_stride(1) == size_t{0});
}
#endif // LAYOUT_TILED_HAS_SUBMDSPAN
