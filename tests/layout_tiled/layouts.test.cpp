// tests/layout_tiled/layouts.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_template_test_macros.hpp>

#include "test_common.hpp"

namespace {
template <template <size_t...> class Policy>
struct family {
  template <size_t... Tiles>
  using layout = Policy<Tiles...>;
};
} // namespace

TEMPLATE_TEST_CASE(
  "tiled mapping",
  "[layouts]",
  family<layout_tiled::layout_ltl>,
  family<layout_tiled::layout_ltr>,
  family<layout_tiled::layout_rtl>,
  family<layout_tiled::layout_rtr>
) {
  using layout_t            = typename TestType::template layout<2, 3>;
  using extents_t           = std::dextents<size_t, 2>;
  using mapping_t           = typename layout_t::template mapping<extents_t>;
  using static_mapping_t    = typename layout_t::template mapping<std::extents<size_t, 4, 6>>;
  constexpr bool inner_left = inner_left_v<TestType::template layout>;
  constexpr size_t stride0  = inner_left ? 1 : 3;
  constexpr size_t stride1  = inner_left ? 2 : 1;

  SECTION("static-requirements") {
    STATIC_REQUIRE(base_mapping_is_constexpr<layout_t>());
    STATIC_REQUIRE(std::is_constructible_v<mapping_t, static_mapping_t>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<mapping_t, std::layout_left::mapping<extents_t>>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<mapping_t, std::layout_right::mapping<extents_t>>);
    STATIC_REQUIRE_FALSE(std::is_constructible_v<mapping_t, std::layout_stride::mapping<extents_t>>);
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::extents_type, extents_t>));
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::index_type, extents_t::index_type>));
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::size_type, extents_t::size_type>));
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::rank_type, extents_t::rank_type>));
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::layout_type, layout_t>));
    STATIC_REQUIRE((std::is_same_v<typename mapping_t::layout_type::template mapping<extents_t>, mapping_t>));

    STATIC_REQUIRE(std::is_copy_constructible_v<mapping_t>);
    STATIC_REQUIRE(std::is_nothrow_move_constructible_v<mapping_t>);
    STATIC_REQUIRE(std::is_nothrow_move_assignable_v<mapping_t>);
    STATIC_REQUIRE(std::is_nothrow_swappable_v<mapping_t>);

    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().extents()), const extents_t&>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().required_span_size()), size_t>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().is_unique()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().is_exhaustive()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().is_strided()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>().stride(0)), size_t>));
    STATIC_REQUIRE((std::is_same_v<decltype(mapping_t::is_always_unique()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(mapping_t::is_always_exhaustive()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(mapping_t::is_always_strided()), bool>));
    STATIC_REQUIRE((std::is_same_v<decltype(std::declval<const mapping_t&>()(size_t(0), size_t(0))), size_t>));

    STATIC_REQUIRE(noexcept(std::declval<const mapping_t&>().required_span_size()));
    STATIC_REQUIRE(noexcept(std::declval<const mapping_t&>().is_unique()));
    STATIC_REQUIRE(noexcept(std::declval<const mapping_t&>().is_exhaustive()));
    STATIC_REQUIRE(noexcept(std::declval<const mapping_t&>().is_strided()));
    STATIC_REQUIRE(noexcept(std::declval<const mapping_t&>().stride(0)));
    STATIC_REQUIRE(noexcept(mapping_t::is_always_unique()));
    STATIC_REQUIRE(noexcept(mapping_t::is_always_exhaustive()));
    STATIC_REQUIRE(noexcept(mapping_t::is_always_strided()));
  }

  SECTION("default-construction") {
    mapping_t m;
    CHECK(m.extents() == extents_t());
    CHECK(m.required_span_size() == 0);
  }

  SECTION("construction-from-extents") {
    auto exts = extents_t(4, 6);
    mapping_t m(exts);
    CHECK(m.extents() == exts);
    CHECK(m.required_span_size() == 24);
  }

  SECTION("mdspan-end-to-end") {
    check_mdspan_end_to_end<layout_t>();
  }

  SECTION("properties") {
    CHECK(mapping_t::is_always_unique());
    CHECK(mapping_t::is_always_exhaustive());
    CHECK_FALSE(mapping_t::is_always_strided());

    mapping_t m(extents_t(4, 6));
    CHECK(m.is_unique());
    CHECK(m.is_exhaustive());
    CHECK_FALSE(m.is_strided());
  }

  SECTION("equality") {
    mapping_t a(extents_t(4, 6));
    mapping_t b(extents_t(4, 6));
    mapping_t c(extents_t(8, 6));

    CHECK(a == b);
    CHECK(a != c);
  }

  SECTION("index-operator-2d") {
    constexpr size_t ROWS = 4, COLS = 6;
    auto exts = extents_t(ROWS, COLS);
    mapping_t m(exts);

    for (size_t i = 0; i < ROWS; ++i) {
      for (size_t j = 0; j < COLS; ++j) {
        auto expected = tiled_offset<TestType::template layout, 2, 3>({.extents = {ROWS, COLS}, .indices = {i, j}});
        CHECK(m(i, j) == expected);
      }
    }
  }

  SECTION("index-operator-3d") {
    using extents3d_t = std::dextents<size_t, 3>;
    using mapping3d_t = typename TestType::template layout<2, 3, 4>::template mapping<extents3d_t>;

    auto exts = extents3d_t(4, 6, 8);
    mapping3d_t m(exts);

    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 6; ++j) {
        for (size_t k = 0; k < 8; ++k) {
          auto expected
            = tiled_offset<TestType::template layout, 2, 3, 4>({.extents = {4, 6, 8}, .indices = {i, j, k}});
          CHECK(m(i, j, k) == expected);
        }
      }
    }
  }

  SECTION("index-operator-1d") {
    using extents1d_t = std::dextents<size_t, 1>;
    using mapping1d_t = typename TestType::template layout<4>::template mapping<extents1d_t>;

    auto exts = extents1d_t(12);
    mapping1d_t m(exts);

    for (size_t i = 0; i < 12; ++i) {
      auto expected = tiled_offset<TestType::template layout, 4>({.extents = {12}, .indices = {i}});
      CHECK(m(i) == expected);
    }
  }

  SECTION("index-operator-constraints") {
    mapping_t m(extents_t(4, 6));

    CHECK(check_operator_constraints(m, size_t(0), size_t(0)));
    CHECK_FALSE(check_operator_constraints(m, size_t(0)));
    CHECK_FALSE(check_operator_constraints(m, size_t(0), size_t(0), size_t(0)));
    CHECK(check_operator_constraints(m, IntType(0), IntType(0)));
    CHECK(m(IntType(1), IntType(2)) == m(size_t(1), size_t(2)));
    CHECK(m(IntTypeNC(1), IntTypeNC(2)) == m(size_t(1), size_t(2)));
  }

  SECTION("stride") {
    const mapping_t non_strided(extents_t(4, 6));
    CHECK_FALSE(non_strided.is_strided());
    CHECK(non_strided.tstride(0) == stride0);
    CHECK(non_strided.tstride(1) == stride1);

    const mapping_t single_tile(extents_t(2, 3));
    CHECK(single_tile.is_strided());
    CHECK(single_tile.stride(0) == stride0);
    CHECK(single_tile.stride(1) == stride1);

    const mapping_t strip(inner_left ? extents_t(2, 6) : extents_t(4, 3));
    CHECK(strip.is_strided());
    CHECK(strip.stride(0) == stride0);
    CHECK(strip.stride(1) == stride1);
    for (size_t i = 0; i < strip.extents().extent(0); ++i) {
      for (size_t j = 0; j < strip.extents().extent(1); ++j) {
        CHECK(strip(i, j) == i * strip.stride(0) + j * strip.stride(1));
      }
    }

    const mapping_t empty(extents_t(0, 6));
    CHECK(empty.is_strided());
    CHECK(empty.stride(0) == 0);
    CHECK(empty.stride(1) == 0);
  }

  SECTION("helpers") {
    CHECK((mapping_t::textents()) == (std::array<size_t, 2>{2, 3}));
    CHECK(mapping_t::textent(0) == 2);
    CHECK(mapping_t::textent(1) == 3);
    CHECK(mapping_t::tstride(0) == stride0);
    CHECK(mapping_t::tstride(1) == stride1);
    CHECK(mapping_t::tile_size() == 6);

    mapping_t m(extents_t(4, 6));
    CHECK(m.ntiles_in_extent(0) == 2);
    CHECK(m.ntiles_in_extent(1) == 2);
  }

  SECTION("converting-constructor") {
    static_mapping_t src;
    mapping_t dst(src);
    CHECK(dst.extents() == extents_t(4, 6));
    CHECK(dst.required_span_size() == 24);

    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 6; ++j) {
        CHECK(dst(i, j) == src(i, j));
      }
    }
  }

  SECTION("converting-constructor-constraints") {
    check_mapping_conversions<layout_t>();
  }
}
