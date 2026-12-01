// tests/layout_tiled/common.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include <gtest/gtest.h>
#include <layout_tiled/detail/common.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>

#include "test_common.hpp"

namespace {

template <class Mapping, class... Idxs>
concept tile_offset_outer_constraints = requires(const Mapping& m, Idxs&&... idxs) {
  { m.tile_offset_outer(std::forward<Idxs>(idxs)...) } -> std::same_as<typename Mapping::index_type>;
};

template <class Mapping, class... Idxs>
concept tile_offset_inner_constraints = requires(const Mapping& m, Idxs&&... idxs) {
  { m.tile_offset_inner(std::forward<Idxs>(idxs)...) } -> std::same_as<typename Mapping::index_type>;
};

template <template <size_t...> class Layout>
constexpr auto uint16_empty_span_size_is_zero() -> bool {
  using extents_type = std::extents<std::uint16_t, 46342, 46342, 0>;
  using mapping_type = typename Layout<1, 1, 1>::template mapping<extents_type>;
  return mapping_type{}.required_span_size() == std::uint16_t{0};
}

static_assert(uint16_empty_span_size_is_zero<layout_tiled::layout_ltl>());
static_assert(uint16_empty_span_size_is_zero<layout_tiled::layout_ltr>());
static_assert(uint16_empty_span_size_is_zero<layout_tiled::layout_rtl>());
static_assert(uint16_empty_span_size_is_zero<layout_tiled::layout_rtr>());

template <template <size_t...> class Layout>
constexpr auto bool_and_char_indices_work() -> bool {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout<2, 2>::template mapping<extents_type>;
  const mapping_type mapping(extents_type(4, 4));
  return mapping(false, true) == mapping(0, 1) && mapping(true, false) == mapping(1, 0)
         && mapping(char{0}, char{1}) == mapping(0, 1) && mapping(char{2}, char{3}) == mapping(2, 3);
}

static_assert(bool_and_char_indices_work<layout_tiled::layout_ltl>());
static_assert(bool_and_char_indices_work<layout_tiled::layout_ltr>());
static_assert(bool_and_char_indices_work<layout_tiled::layout_rtl>());
static_assert(bool_and_char_indices_work<layout_tiled::layout_rtr>());

template <template <size_t...> class Layout>
constexpr auto tile_offset_split_constraints_hold() -> bool {
  using mapping_type = typename Layout<2, 2>::template mapping<std::dextents<int, 2>>;
  return tile_offset_outer_constraints<mapping_type, int, int> && tile_offset_inner_constraints<mapping_type, int, int>
         && tile_offset_outer_constraints<mapping_type, MoveOnlyIdx, RvalueOnlyIdx>
         && tile_offset_inner_constraints<mapping_type, MoveOnlyIdx, RvalueOnlyIdx>
         && tile_offset_outer_constraints<mapping_type, IntTypeNC, IntTypeNC>
         && tile_offset_inner_constraints<mapping_type, IntTypeNC, IntTypeNC>
         && !tile_offset_outer_constraints<mapping_type, ThrowingInt, int>
         && !tile_offset_inner_constraints<mapping_type, int, ThrowingInt>;
}

static_assert(tile_offset_split_constraints_hold<layout_tiled::layout_ltl>());
static_assert(tile_offset_split_constraints_hold<layout_tiled::layout_ltr>());
static_assert(tile_offset_split_constraints_hold<layout_tiled::layout_rtl>());
static_assert(tile_offset_split_constraints_hold<layout_tiled::layout_rtr>());

template <template <size_t...> class Layout, bool OuterLeft, bool InnerLeft, class IndexType, size_t... TileExtents>
constexpr auto verify_mapping_matches_reference(std::array<IndexType, sizeof...(TileExtents)> dims) -> bool {
  constexpr size_t rank = sizeof...(TileExtents);
  using extents_type    = std::dextents<IndexType, rank>;
  using mapping_type    = typename Layout<TileExtents...>::template mapping<extents_type>;

  const mapping_type mapping(extents_type{dims});
  std::array<size_t, rank> ref_extents{};
  for (size_t r = 0; r < rank; ++r) {
    ref_extents[r] = static_cast<size_t>(static_cast<std::make_unsigned_t<IndexType>>(dims[r]));
  }

  auto check_all = [&]<size_t... Is>(std::index_sequence<Is...>) -> bool {
    std::array<size_t, rank> coords{};
    while (true) {
      const size_t expected = tiled_offset<OuterLeft, InnerLeft, TileExtents...>({ref_extents, coords});
      const auto actual     = mapping(static_cast<IndexType>(coords[Is])...);
      const auto outer      = mapping.tile_offset_outer(static_cast<IndexType>(coords[Is])...);
      const auto inner      = mapping.tile_offset_inner(static_cast<IndexType>(coords[Is])...);
      if (static_cast<size_t>(actual) != expected) {
        return false;
      }
      if (static_cast<size_t>(outer) + static_cast<size_t>(inner) != expected) {
        return false;
      }

      size_t dim = rank;
      while (dim > 0) {
        --dim;
        ++coords[dim];
        if (coords[dim] < ref_extents[dim]) {
          break;
        }
        coords[dim] = 0;
        if (dim == 0) {
          return true;
        }
      }
    }
  };
  return check_all(std::make_index_sequence<rank>{});
}

template <template <size_t...> class Layout, bool OuterLeft, bool InnerLeft>
constexpr auto verify_degenerate_tile_cases() -> bool {
  return verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 1>({7})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 1, 7>({3, 14})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 7, 1>({14, 3})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 1, 1, 7>({2, 3, 14})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 7, 1, 1>({14, 3, 2})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 1, 2, 1>({3, 4, 5})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, int, 2, 1, 3>({4, 3, 6});
}

template <template <size_t...> class Layout, bool OuterLeft, bool InnerLeft>
constexpr auto verify_int8_boundary_cases() -> bool {
  return verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, std::int8_t, 1, 1>({127, 1})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, std::int8_t, 3, 2>({63, 2})
         && verify_mapping_matches_reference<Layout, OuterLeft, InnerLeft, std::int8_t, 2, 2, 5>({6, 4, 5});
}

static_assert(verify_degenerate_tile_cases<layout_tiled::layout_ltl, true, true>());
static_assert(verify_degenerate_tile_cases<layout_tiled::layout_ltr, true, false>());
static_assert(verify_degenerate_tile_cases<layout_tiled::layout_rtl, false, true>());
static_assert(verify_degenerate_tile_cases<layout_tiled::layout_rtr, false, false>());

static_assert(verify_int8_boundary_cases<layout_tiled::layout_ltl, true, true>());
static_assert(verify_int8_boundary_cases<layout_tiled::layout_ltr, true, false>());
static_assert(verify_int8_boundary_cases<layout_tiled::layout_rtl, false, true>());
static_assert(verify_int8_boundary_cases<layout_tiled::layout_rtr, false, false>());

static_assert(verify_mapping_matches_reference<layout_tiled::layout_ltl, true, true, std::uint8_t, 3, 1>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_ltr, true, false, std::uint8_t, 3, 1>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_rtl, false, true, std::uint8_t, 3, 1>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_rtr, false, false, std::uint8_t, 3, 1>({15, 17}));

static_assert(verify_mapping_matches_reference<layout_tiled::layout_ltl, true, true, std::uint8_t, 1, 17>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_ltr, true, false, std::uint8_t, 1, 17>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_rtl, false, true, std::uint8_t, 1, 17>({15, 17}));
static_assert(verify_mapping_matches_reference<layout_tiled::layout_rtr, false, false, std::uint8_t, 1, 17>({15, 17}));

static_assert(
  verify_mapping_matches_reference<layout_tiled::layout_ltl, true, true, std::uint8_t, 1, 5, 3>({17, 5, 3})
);
static_assert(
  verify_mapping_matches_reference<layout_tiled::layout_ltr, true, false, std::uint8_t, 1, 5, 3>({17, 5, 3})
);
static_assert(
  verify_mapping_matches_reference<layout_tiled::layout_rtl, false, true, std::uint8_t, 1, 5, 3>({17, 5, 3})
);
static_assert(
  verify_mapping_matches_reference<layout_tiled::layout_rtr, false, false, std::uint8_t, 1, 5, 3>({17, 5, 3})
);

template <template <size_t...> class Layout>
auto required_span_size_of_large_empty_mapping() -> int {
  using extents_type = std::dextents<int, 3>;
  using mapping_type = typename Layout<1, 1, 1>::template mapping<extents_type>;
  return mapping_type(extents_type(50'000, 50'000, 0)).required_span_size();
}

template <class Layout, int Rows, int Cols>
constexpr auto mapping_is_a_2d_permutation() -> bool {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout::template mapping<extents_type>;

  const mapping_type mapping(extents_type(Rows, Cols));
  std::array<bool, static_cast<size_t>(Rows * Cols)> seen{};
  for (int i = 0; i < Rows; ++i) {
    for (int j = 0; j < Cols; ++j) {
      const int offset = mapping(i, j);
      if (offset < 0 || offset >= Rows * Cols || seen.at(static_cast<size_t>(offset))) {
        return false;
      }
      seen.at(static_cast<size_t>(offset)) = true;
    }
  }
  return mapping.required_span_size() == Rows * Cols;
}

template <template <size_t...> class Layout>
constexpr auto rank_four_mapping_is_a_permutation() -> bool {
  using extents_type = std::dextents<int, 4>;
  using mapping_type = typename Layout<1, 2, 3, 4>::template mapping<extents_type>;

  const mapping_type mapping(extents_type(2, 4, 6, 8));
  std::array<bool, 384> seen{};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 6; ++k) {
        for (int l = 0; l < 8; ++l) {
          const int offset = mapping(i, j, k, l);
          if (offset < 0 || offset >= 384 || seen.at(static_cast<size_t>(offset))) {
            return false;
          }
          seen.at(static_cast<size_t>(offset)) = true;
        }
      }
    }
  }
  return mapping.required_span_size() == 384;
}

template <template <size_t...> class Layout>
constexpr auto broadened_indexing_cases_are_permutations() -> bool {
  return mapping_is_a_2d_permutation<Layout<1, 1>, 3, 5>() && mapping_is_a_2d_permutation<Layout<3, 5>, 3, 5>()
         && rank_four_mapping_is_a_permutation<Layout>();
}

static_assert(broadened_indexing_cases_are_permutations<layout_tiled::layout_ltl>());
static_assert(broadened_indexing_cases_are_permutations<layout_tiled::layout_ltr>());
static_assert(broadened_indexing_cases_are_permutations<layout_tiled::layout_rtl>());
static_assert(broadened_indexing_cases_are_permutations<layout_tiled::layout_rtr>());

#if !defined(NDEBUG)
template <template <size_t...> class Layout>
auto convert_to_unrepresentable_span_size() -> void {
  using source_extents_type = std::dextents<std::int64_t, 2>;
  using source_mapping_type = typename Layout<1, 1>::template mapping<source_extents_type>;
  using dest_extents_type   = std::dextents<int, 2>;
  using dest_mapping_type   = typename Layout<1, 1>::template mapping<dest_extents_type>;

  source_mapping_type source(source_extents_type(50'000, 50'000));
  static_cast<void>(dest_mapping_type(source));
}

template <template <size_t...> class Layout>
auto construct_unrepresentable_span_size() -> void {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout<1, 1>::template mapping<extents_type>;
  static_cast<void>(mapping_type(extents_type(50'000, 50'000)));
}

template <template <size_t...> class Layout>
auto construct_nondivisible_extents() -> void {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout<2, 3>::template mapping<extents_type>;
  static_cast<void>(mapping_type(extents_type(5, 6)));
}

template <template <size_t...> class Layout>
auto construct_zero_and_negative_extents() -> void {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout<1, 1>::template mapping<extents_type>;
  static_cast<void>(mapping_type(extents_type(0, -1)));
}

template <template <size_t...> class Layout>
auto construct_negative_and_positive_extents() -> void {
  using extents_type = std::dextents<int, 2>;
  using mapping_type = typename Layout<2, 2>::template mapping<extents_type>;
  static_cast<void>(mapping_type(extents_type(-2, 4)));
}

template <template <size_t...> class Layout>
auto convert_with_truncating_extent() -> void {
  using source_extents_type = std::dextents<std::int64_t, 2>;
  using source_mapping_type = typename Layout<2, 2>::template mapping<source_extents_type>;
  using dest_extents_type   = std::dextents<std::uint8_t, 2>;
  using dest_mapping_type   = typename Layout<2, 2>::template mapping<dest_extents_type>;

  source_mapping_type source(source_extents_type(256, 2));
  static_cast<void>(dest_mapping_type(source));
}
#endif

} // namespace

TEST(common, zero_extent_prevents_span_size_overflow) {
  EXPECT_EQ(required_span_size_of_large_empty_mapping<layout_tiled::layout_ltl>(), 0);
  EXPECT_EQ(required_span_size_of_large_empty_mapping<layout_tiled::layout_ltr>(), 0);
  EXPECT_EQ(required_span_size_of_large_empty_mapping<layout_tiled::layout_rtl>(), 0);
  EXPECT_EQ(required_span_size_of_large_empty_mapping<layout_tiled::layout_rtr>(), 0);
}

#if !defined(NDEBUG)
TEST(common, converting_constructor_rejects_unrepresentable_span_size) {
  EXPECT_DEATH(
    convert_to_unrepresentable_span_size<layout_tiled::layout_ltl>(),
    "required_span_size_is_representable"
  );
  EXPECT_DEATH(
    convert_to_unrepresentable_span_size<layout_tiled::layout_ltr>(),
    "required_span_size_is_representable"
  );
  EXPECT_DEATH(
    convert_to_unrepresentable_span_size<layout_tiled::layout_rtl>(),
    "required_span_size_is_representable"
  );
  EXPECT_DEATH(
    convert_to_unrepresentable_span_size<layout_tiled::layout_rtr>(),
    "required_span_size_is_representable"
  );
}

TEST(common, direct_constructor_rejects_unrepresentable_span_size) {
  EXPECT_DEATH(construct_unrepresentable_span_size<layout_tiled::layout_ltl>(), "required_span_size_is_representable");
  EXPECT_DEATH(construct_unrepresentable_span_size<layout_tiled::layout_ltr>(), "required_span_size_is_representable");
  EXPECT_DEATH(construct_unrepresentable_span_size<layout_tiled::layout_rtl>(), "required_span_size_is_representable");
  EXPECT_DEATH(construct_unrepresentable_span_size<layout_tiled::layout_rtr>(), "required_span_size_is_representable");
}

TEST(common, direct_constructor_rejects_nondivisible_extents) {
  EXPECT_DEATH(construct_nondivisible_extents<layout_tiled::layout_ltl>(), "tile_extents_are_multiples_of_extents");
  EXPECT_DEATH(construct_nondivisible_extents<layout_tiled::layout_ltr>(), "tile_extents_are_multiples_of_extents");
  EXPECT_DEATH(construct_nondivisible_extents<layout_tiled::layout_rtl>(), "tile_extents_are_multiples_of_extents");
  EXPECT_DEATH(construct_nondivisible_extents<layout_tiled::layout_rtr>(), "tile_extents_are_multiples_of_extents");
}

TEST(common, out_of_bounds_truncating_and_negative_indices_rejected) {
  using u8_extents_t = std::dextents<std::uint8_t, 2>;
  using u8_mapping_t = layout_tiled::layout_rtr<2, 3>::mapping<u8_extents_t>;
  const u8_mapping_t m_u8(u8_extents_t(4, 6));
  EXPECT_DEATH(static_cast<void>(m_u8(256, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_u8.tile_offset_outer(256, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_u8.tile_offset_inner(256, 0)), "out of bounds");

  using sz_extents_t = std::dextents<size_t, 2>;
  using sz_mapping_t = layout_tiled::layout_ltl<2, 3>::mapping<sz_extents_t>;
  const sz_mapping_t m_sz(sz_extents_t(4, 6));
  EXPECT_DEATH(static_cast<void>(m_sz(-1, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_sz.tile_offset_outer(-1, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_sz.tile_offset_inner(-1, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_sz.tile_offset_outer(4, 0)), "out of bounds");
  EXPECT_DEATH(static_cast<void>(m_sz.tile_offset_inner(0, 6)), "out of bounds");
}

TEST(common, negative_dynamic_extents_and_narrowing_conversion_rejected) {
  EXPECT_DEATH(construct_zero_and_negative_extents<layout_tiled::layout_ltl>(), "");
  EXPECT_DEATH(construct_zero_and_negative_extents<layout_tiled::layout_ltr>(), "");
  EXPECT_DEATH(construct_zero_and_negative_extents<layout_tiled::layout_rtl>(), "");
  EXPECT_DEATH(construct_zero_and_negative_extents<layout_tiled::layout_rtr>(), "");

  EXPECT_DEATH(construct_negative_and_positive_extents<layout_tiled::layout_ltl>(), "");
  EXPECT_DEATH(construct_negative_and_positive_extents<layout_tiled::layout_ltr>(), "");
  EXPECT_DEATH(construct_negative_and_positive_extents<layout_tiled::layout_rtl>(), "");
  EXPECT_DEATH(construct_negative_and_positive_extents<layout_tiled::layout_rtr>(), "");

  EXPECT_DEATH(
    convert_with_truncating_extent<layout_tiled::layout_ltl>(),
    "other_extents_in_range|extent_is_representable"
  );
  EXPECT_DEATH(
    convert_with_truncating_extent<layout_tiled::layout_ltr>(),
    "other_extents_in_range|extent_is_representable"
  );
  EXPECT_DEATH(
    convert_with_truncating_extent<layout_tiled::layout_rtl>(),
    "other_extents_in_range|extent_is_representable"
  );
  EXPECT_DEATH(
    convert_with_truncating_extent<layout_tiled::layout_rtr>(),
    "other_extents_in_range|extent_is_representable"
  );
}
#endif

TEST(common, narrow_and_signed_index_types) {
  auto check_narrow = []<template <size_t...> class Layout>() -> void {
    using i8_ext_t  = std::dextents<std::int8_t, 2>;
    using u8_ext_t  = std::dextents<std::uint8_t, 2>;
    using int_ext_t = std::dextents<int, 2>;

    const typename Layout<2, 3>::template mapping<i8_ext_t> m_i8(i8_ext_t(4, 6));
    const typename Layout<2, 3>::template mapping<u8_ext_t> m_u8(u8_ext_t(4, 6));
    const typename Layout<2, 3>::template mapping<int_ext_t> m_int(int_ext_t(4, 6));

    EXPECT_GT(m_int.stride(0), 0);
    EXPECT_GT(m_int.stride(1), 0);
    EXPECT_GT(m_i8.stride(0), std::int8_t{0});
    EXPECT_GT(m_u8.stride(1), std::uint8_t{0});

    for (std::int8_t i = 0; i < 4; ++i) {
      for (std::int8_t j = 0; j < 6; ++j) {
        EXPECT_EQ(static_cast<int>(m_i8(i, j)), m_int(i, j));
        EXPECT_EQ(static_cast<int>(m_u8(static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(j))), m_int(i, j));
      }
    }
  };
  check_narrow.template operator()<layout_tiled::layout_ltl>();
  check_narrow.template operator()<layout_tiled::layout_ltr>();
  check_narrow.template operator()<layout_tiled::layout_rtl>();
  check_narrow.template operator()<layout_tiled::layout_rtr>();
}

TEST(common, reference_equivalence_non_pow2_and_split_offsets) {
  EXPECT_TRUE((verify_mapping_matches_reference<layout_tiled::layout_ltl, true, true, int, 3, 5, 7>({6, 10, 14})));
  EXPECT_TRUE((verify_mapping_matches_reference<layout_tiled::layout_ltr, true, false, int, 3, 5, 7>({6, 10, 14})));
  EXPECT_TRUE((verify_mapping_matches_reference<layout_tiled::layout_rtl, false, true, int, 3, 5, 7>({6, 10, 14})));
  EXPECT_TRUE((verify_mapping_matches_reference<layout_tiled::layout_rtr, false, false, int, 3, 5, 7>({6, 10, 14})));

  EXPECT_TRUE((verify_mapping_matches_reference<layout_tiled::layout_ltl, true, true, int, 2, 3, 2, 3>({4, 6, 4, 6})));
  EXPECT_TRUE(
    (verify_mapping_matches_reference<layout_tiled::layout_ltr, true, false, int, 2, 3, 2, 3>({4, 6, 4, 6}))
  );
  EXPECT_TRUE(
    (verify_mapping_matches_reference<layout_tiled::layout_rtl, false, true, int, 2, 3, 2, 3>({4, 6, 4, 6}))
  );
  EXPECT_TRUE(
    (verify_mapping_matches_reference<layout_tiled::layout_rtr, false, false, int, 2, 3, 2, 3>({4, 6, 4, 6}))
  );
}

TEST(common, tile_offset_split_custom_and_bool_char_indices) {
  auto check_layout = []<template <size_t...> class Layout>() -> void {
    using extents_t = std::dextents<int, 2>;
    const typename Layout<2, 3>::template mapping<extents_t> mapping(extents_t(4, 6));

    const int expected = mapping(3, 5);
    EXPECT_EQ(
      mapping.tile_offset_outer(MoveOnlyIdx(3), RvalueOnlyIdx(5))
        + mapping.tile_offset_inner(MoveOnlyIdx(3), RvalueOnlyIdx(5)),
      expected
    );
    IntTypeNC row(3);
    IntTypeNC col(5);
    EXPECT_EQ(mapping.tile_offset_outer(row, col) + mapping.tile_offset_inner(row, col), expected);

    EXPECT_EQ(mapping(false, true), mapping(0, 1));
    EXPECT_EQ(mapping(true, false), mapping(1, 0));
    EXPECT_EQ(mapping(char{2}, char{4}), mapping(2, 4));
  };
  check_layout.template operator()<layout_tiled::layout_ltl>();
  check_layout.template operator()<layout_tiled::layout_ltr>();
  check_layout.template operator()<layout_tiled::layout_rtl>();
  check_layout.template operator()<layout_tiled::layout_rtr>();
}
