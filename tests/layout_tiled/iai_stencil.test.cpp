// tests/layout_tiled/iai_stencil.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <iai/stencil.hpp>

namespace iai::detail {
template <>
struct stencil_microtile_policy<1> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 1> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
template <>
struct stencil_microtile_policy<2> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 2> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
template <>
struct stencil_microtile_policy<3> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 3> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
} // namespace iai::detail

namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

constexpr auto cross = iai::neighborhood<I, J>(
  iai::offsets<iai::offset<-1, 0>, iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>, iai::offset<1, 0>>
);

constexpr auto compact_cross = iai::neighborhood<I, J>({-1, 0}, {0, -1}, {0, 0}, {0, 1}, {1, 0});
static_assert(compact_cross.points == cross.points);
static_assert(!compact_cross.is_static && iai::detail::constant_neighborhood<compact_cross>::is_static);
static_assert(iai::detail::constant_neighborhood<compact_cross>::points == cross.points);

template <class... Points>
concept can_make_points = requires(const Points&... points) { iai::neighborhood<I, J>(points...); };

template <std::size_t... NamedAxes>
concept can_name_braces = requires { iai::neighborhood<NamedAxes...>({0, 0}, {1, 0}); };

template <class Coordinate>
concept can_brace_coordinate = requires(Coordinate value) { iai::neighborhood<I, J>({value, 0}); };

static_assert(can_name_braces<I, J> && can_name_braces<J, I>);
static_assert(!can_name_braces<I, I> && !can_name_braces<I, K> && !can_name_braces<I> && !can_name_braces<>);
static_assert(can_brace_coordinate<int> && !can_brace_coordinate<double> && !can_brace_coordinate<std::uint64_t>);
static_assert(can_make_points<std::tuple<int, std::int16_t>, std::array<int, 2>, std::pair<int, int>>);
static_assert(!can_make_points<> && !can_make_points<int> && !can_make_points<std::array<int, 1>>);
static_assert(!can_make_points<std::array<int, 3>> && !can_make_points<std::tuple<int, double>>);
static_assert(!can_make_points<std::tuple<int, std::uint64_t>>);

constexpr auto tuple_points = iai::neighborhood<I, J>(std::tuple{-1, 0}, std::array{0, 0}, std::pair{1, 0});
static_assert(tuple_points.size == 3 && tuple_points[0][0] == -1 && tuple_points[2][0] == 1);
static_assert(iai::neighborhood<J, I>({-1, 0}, {0, 1}).size == 2);

template <std::size_t Rank, std::size_t Order>
concept has_cross = requires { iai::cross<Rank, Order>; };
template <std::size_t Rank, std::size_t Order>
concept has_star = requires { iai::star<Rank, Order>; };
template <std::size_t Rank, std::size_t Order>
concept has_box = requires { iai::box<Rank, Order>; };

static_assert(!has_cross<0, 1> && !has_star<0, 1> && !has_box<0, 1>);
static_assert(!has_cross<2, std::numeric_limits<std::size_t>::max()>);
static_assert(!has_star<2, std::numeric_limits<std::size_t>::max()>);
static_assert(!has_box<2, std::numeric_limits<std::size_t>::max()>);
static_assert(!has_cross<std::numeric_limits<std::size_t>::max(), 0>);
static_assert(!has_star<std::numeric_limits<std::size_t>::digits, 1>);
static_assert(!has_box<std::numeric_limits<std::size_t>::digits, 1>);
static_assert(iai::cross<2>.points == cross.points);
static_assert(iai::star<2>.points == iai::box<2>.points);
static_assert(iai::cross<1, 3>.points == iai::star<1, 3>.points);
static_assert(iai::star<1, 3>.points == iai::box<1, 3>.points);
static_assert(iai::cross<64, 0>.size == 1 && iai::star<64, 0>.size == 1 && iai::box<64, 0>.size == 1);
static_assert(iai::cross<3, 8>.size == 49 && iai::star<3, 8>.size == 209 && iai::box<3, 8>.size == 4913);
static_assert(iai::cross<2>.is_static && iai::star<2>.is_static && iai::box<2>.is_static);
static_assert(std::same_as<typename decltype(iai::box<3>)::axes_type, iai::detail::axis_list<I, J, K>>);

TEST(iai_stencil, pattern_shortcuts_match_diagrams_and_order) {
  const auto check = [](auto points, const std::array<std::string_view, 5>& rows) -> auto {
    std::size_t next = 0;
    for (std::size_t i = 0; i < 5; ++i) {
      for (std::size_t j = 0; j < 5; ++j) {
        if (rows[i][j] != 'X') {
          continue;
        }
        ASSERT_LT(next, points.size);
        const std::array<std::ptrdiff_t, 2> expected{
          static_cast<std::ptrdiff_t>(i) - 2,
          static_cast<std::ptrdiff_t>(j) - 2
        };
        EXPECT_EQ(points[next++], expected);
      }
    }
    EXPECT_EQ(next, points.size);
  };
  check(iai::cross<2, 2>, {"..X..", "..X..", "XXXXX", "..X..", "..X.."});
  check(iai::star<2, 2>, {"X.X.X", ".XXX.", "XXXXX", ".XXX.", "X.X.X"});
  check(iai::box<2, 2>, {"XXXXX", "XXXXX", "XXXXX", "XXXXX", "XXXXX"});
}

TEST(iai_stencil, pattern_shortcuts_match_independent_coordinate_sets) {
  const auto check = [](auto points, std::size_t radius, auto selected) -> auto {
    constexpr auto rank = decltype(points)::rank;
    const auto width    = 2 * radius + 1;
    std::size_t volume = 1, next = 0;
    for (std::size_t d = 0; d < rank; ++d) {
      volume *= width;
    }
    for (std::size_t index = 0; index < volume; ++index) {
      auto remainder = index;
      std::array<std::ptrdiff_t, rank> coordinate{};
      for (std::size_t d = rank; d-- > 0;) {
        coordinate[d] = static_cast<std::ptrdiff_t>(remainder % width) - static_cast<std::ptrdiff_t>(radius);
        remainder /= width;
      }
      if (!selected(coordinate)) {
        continue;
      }
      ASSERT_LT(next, points.size);
      EXPECT_EQ(points[next++], coordinate);
    }
    EXPECT_EQ(next, points.size);
  };
  const auto axial = [](auto coordinate) -> auto {
    std::size_t nonzero = 0;
    for (auto value : coordinate) {
      nonzero += value != 0;
    }
    return nonzero <= 1;
  };
  const auto rays = [](auto coordinate) -> auto {
    std::ptrdiff_t magnitude = 0;
    for (auto value : coordinate) {
      if (value == 0) {
        continue;
      }
      const auto absolute = value < 0 ? -value : value;
      if (magnitude != 0 && magnitude != absolute) {
        return false;
      }
      magnitude = absolute;
    }
    return true;
  };
  const auto all = [](auto) -> auto {
    return true;
  };
  check(iai::cross<3, 8>, 8, axial);
  check(iai::star<3, 8>, 8, rays);
  check(iai::box<3, 8>, 8, all);
  check(iai::cross<8, 0>, 0, axial);
  check(iai::star<8, 0>, 0, rays);
  check(iai::box<8, 0>, 0, all);
}

constexpr auto directional = [](auto values) -> double {
  double acc = 0.0;
  for (std::size_t p = 0; p < values.size(); ++p) {
    acc += static_cast<double>(2 * p + 1) * values[p];
  }
  return acc;
};

constexpr auto two_argument_updater = [](double current, auto values) -> double {
  return current + directional(values);
};

constexpr auto void_updater = [](double& dst, auto values) -> void {
  dst = directional(values);
};
constexpr auto discard_result = [](auto) -> void {
};

template <class... Arguments>
concept can_stencil = requires(Arguments... arguments) { iai::stencil(arguments...); };

template <auto Points, class... Arguments>
concept can_stencil_constant = requires(Arguments... arguments) { iai::stencil<Points>(arguments...); };

template <class... Arguments>
concept can_stencil_with_axes = requires(Arguments... arguments) { iai::stencil<I, J>(arguments...); };

template <class Offset>
concept can_make_2d = requires { iai::neighborhood<I, J>(iai::offsets<Offset>); };

template <std::size_t... NamedAxes>
concept can_name_2d = requires { iai::neighborhood<NamedAxes...>(iai::offsets<iai::offset<0, 0>>); };

static_assert(!can_name_2d<I, I>);
static_assert(!can_name_2d<I, K>);
static_assert(can_name_2d<J, I>);

using extents2 = std::dextents<std::size_t, 2>;
template <class Layout, class Element = double>
using view2 = std::mdspan<Element, extents2, Layout>;

template <class View>
using out2 = decltype(iai::out<I, J>(std::declval<View>()));
template <class View>
using out2_id = decltype(iai::out<I, J>(std::declval<View>(), 0.0));
template <class View>
using inout2 = decltype(iai::inout<I, J>(std::declval<View>()));
template <class View>
using in2 = decltype(iai::in<I, J>(std::declval<View>()));

static_assert(
  can_stencil<out2<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(directional)>
);
static_assert(!can_stencil<
              inout2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(cross),
              decltype(two_argument_updater)>);
// Reject raw mdspan views, explicit axis packs, 2-arg out(view, identity), and void/mismatched callables.
static_assert(!can_stencil<view2<std::layout_right>, view2<std::layout_left>, decltype(cross), decltype(directional)>);
static_assert(
  !can_stencil_with_axes<view2<std::layout_right>, view2<std::layout_left>, decltype(cross), decltype(directional)>
);
static_assert(!can_stencil_with_axes<
              out2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(cross),
              decltype(directional)>);
static_assert(
  !can_stencil<out2_id<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(directional)>
);
static_assert(
  !can_stencil<out2<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(void_updater)>
);
static_assert(
  !can_stencil<out2<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(discard_result)>
);
static_assert(
  !can_stencil<inout2<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(void_updater)>
);
static_assert(!can_stencil<
              out2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(cross),
              decltype(two_argument_updater)>);
static_assert(
  !can_stencil<inout2<view2<std::layout_right>>, in2<view2<std::layout_left>>, decltype(cross), decltype(directional)>
);
static_assert(!can_make_2d<iai::offset<1>>);
static_assert(!can_stencil<
              out2<view2<layout_tiled::layout_rtr<2, 3>>>,
              in2<view2<layout_tiled::layout_rtr<2, 2>>>,
              decltype(cross),
              decltype(directional)>);
static_assert(!can_stencil<
              out2<std::mdspan<double, std::extents<std::size_t, 4, 4>>>,
              in2<std::mdspan<double, std::extents<std::size_t, 4, 5>>>,
              decltype(cross),
              decltype(directional)>);
static_assert(!can_stencil<out2<view2<std::layout_right>>, in2<view2<std::layout_right>>, decltype(cross), int>);
static_assert(can_stencil_constant<
              compact_cross,
              out2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(directional)>);
static_assert(!can_stencil_constant<
              compact_cross,
              inout2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(directional)>);
static_assert(!can_stencil_constant<
              compact_cross,
              out2<view2<std::layout_right>>,
              in2<view2<std::layout_left>>,
              decltype(two_argument_updater)>);
static_assert(
  !can_stencil_constant<compact_cross, view2<std::layout_right>, view2<std::layout_left>, decltype(directional)>
);
static_assert(
  !can_stencil_constant<42, out2<view2<std::layout_right>>, in2<view2<std::layout_right>>, decltype(directional)>
);
static_assert(
  !can_stencil_constant<compact_cross, out2<view2<std::layout_right>>, in2<view2<std::layout_right>>, int>
);

struct custom_layout {
  template <class Extents>
  struct mapping : std::layout_right::mapping<Extents> {
    using layout_type = custom_layout;
    using std::layout_right::mapping<Extents>::mapping;
  };
};
static_assert(
  !can_stencil<out2<view2<custom_layout>>, in2<view2<std::layout_right>>, decltype(cross), decltype(directional)>
);

template <class Layout>
auto make_mapping(std::size_t m, std::size_t n) {
  using mapping = typename Layout::template mapping<extents2>;
  if constexpr (std::is_same_v<Layout, std::layout_stride>) {
    return mapping(extents2(m, n), std::array<std::size_t, 2>{2 * n + 3, 2});
  } else {
    return mapping(extents2(m, n));
  }
}

template <class InputLayout, class OutputLayout, auto ConstantPoints = nullptr, class Points>
void check_2d(const Points& points, std::size_t m = 12, std::size_t n = 15) {
  const auto in_mapping  = make_mapping<InputLayout>(m, n);
  const auto out_mapping = make_mapping<OutputLayout>(m, n);
  std::vector<double> in_storage(static_cast<std::size_t>(in_mapping.required_span_size()), -1234.0);
  std::vector<double> out_storage(static_cast<std::size_t>(out_mapping.required_span_size()), -9876.0);
  std::vector<double> ref_storage(out_storage);
  auto input     = view2<InputLayout>(in_storage.data(), in_mapping);
  auto output    = view2<OutputLayout>(out_storage.data(), out_mapping);
  auto reference = view2<OutputLayout>(ref_storage.data(), out_mapping);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      input[i, j] = static_cast<double>(static_cast<int>((17 * i + 11 * j) % 37) - 18) / 8.0;
    }
  }
  constexpr auto A0 = Points::axes_type::values[0];
  constexpr auto A1 = Points::axes_type::values[1];
  if constexpr (std::is_same_v<decltype(ConstantPoints), std::nullptr_t>) {
    iai::stencil(iai::out<A0, A1>(output), iai::in<A0, A1>(input), points, directional);
  } else {
    iai::stencil<ConstantPoints>(iai::out<A0, A1>(output), iai::in<A0, A1>(input), directional);
  }
  auto updater = directional;
  iai::detail::dispatch_stencil<true>(reference, input, points, updater);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      bool interior   = true;
      double expected = 0;
      for (std::size_t p = 0; p < Points::size; ++p) {
        const auto x = static_cast<std::ptrdiff_t>(i) + points[p][0];
        const auto y = static_cast<std::ptrdiff_t>(j) + points[p][1];
        if (x < 0 || y < 0 || x >= static_cast<std::ptrdiff_t>(m) || y >= static_cast<std::ptrdiff_t>(n)) {
          interior = false;
          break;
        }
        expected += static_cast<double>(2 * p + 1) * input[static_cast<std::size_t>(x), static_cast<std::size_t>(y)];
      }
      EXPECT_DOUBLE_EQ((output[i, j]), interior ? expected : -9876.0) << i << ',' << j;
      EXPECT_DOUBLE_EQ((reference[i, j]), (output[i, j])) << i << ',' << j;
    }
  }
  // Padding in a strided output is never modified either.
  EXPECT_EQ(out_storage, ref_storage);
}

TEST(iai_stencil, standard_static_runtime_and_stride) {
  check_2d<std::layout_right, std::layout_right>(cross, 37, 139);
  check_2d<std::layout_left, std::layout_left>(cross, 139, 37);
  check_2d<std::layout_left, std::layout_right>(cross);
  check_2d<std::layout_stride, std::layout_stride>(cross);
  constexpr auto runtime = iai::neighborhood<I, J>({{-1, 0}, {0, -1}, {0, 0}, {0, 1}, {1, 0}});
  static_assert(runtime.size == 5 && runtime[0][0] == -1);
  check_2d<std::layout_right, std::layout_left>(runtime);
}

TEST(iai_stencil, compact_descriptors_preserve_values_and_static_execution) {
  check_2d<std::layout_right, std::layout_left>(compact_cross);
  check_2d<std::layout_stride, layout_tiled::layout_ltr<3, 5>, compact_cross>(compact_cross);
  check_2d<layout_tiled::layout_rtr<3, 5>, layout_tiled::layout_rtr<3, 5>, compact_cross>(compact_cross);
  check_2d<layout_tiled::layout_ltl<3, 5>, layout_tiled::layout_rtl<3, 5>, iai::cross<2>>(iai::cross<2>);
  constexpr auto duplicate = iai::neighborhood<I, J>({-2, 1}, {0, 0}, {0, 0}, {1, -3});
  static_assert(duplicate[1] == duplicate[2]);
  check_2d<std::layout_right, std::layout_right, duplicate>(duplicate);
  check_2d<layout_tiled::layout_rtr<3, 5>, std::layout_left, tuple_points>(tuple_points);
  constexpr auto permuted = iai::neighborhood<J, I>({-2, 1}, {1, 0});
  check_2d<std::layout_right, std::layout_right, permuted>(permuted);
  std::ptrdiff_t delta = 2;
  const auto runtime   = iai::neighborhood<I, J>({-delta, 0}, {0, delta});
  check_2d<std::layout_stride, std::layout_right>(runtime);
}

TEST(iai_stencil, constant_entry_points_infer_rank_and_keep_boundaries) {
  constexpr auto line = iai::neighborhood<I>({-1}, {0}, {1});
  std::array<int, 5> input{1, 2, 3, 4, 5}, output{-9, -9, -9, -9, -9};
  iai::stencil<line>(
    iai::out<I>(std::mdspan(output.data(), 5)),
    iai::in<I>(std::mdspan(input.data(), 5)),
    [](auto values) -> int { return values[0] * values[0] + values[1] - values[2]; }
  );
  EXPECT_EQ(output, (std::array<int, 5>{-9, 0, 3, 8, -9}));
  constexpr auto center = iai::neighborhood<I, J, K>({0, 0, 0});
  using volume          = std::mdspan<int, std::extents<std::size_t, 1, 1, 5>>;
  iai::stencil<center>(
    iai::out<I, J, K>(volume(output.data())),
    iai::in<I, J, K>(volume(input.data())),
    [](auto values) -> int { return 2 * values[0]; }
  );
  EXPECT_EQ(output, (std::array<int, 5>{2, 4, 6, 8, 10}));
}

TEST(iai_stencil, pattern_shortcuts_execute_on_affine_native_and_mixed_storage) {
  const auto check = [](auto points) -> auto {
    check_2d<std::layout_right, std::layout_left>(points, 13, 17);
    check_2d<layout_tiled::layout_rtr<3, 5>, layout_tiled::layout_rtr<3, 5>>(points);
    check_2d<layout_tiled::layout_ltl<3, 5>, layout_tiled::layout_rtl<3, 5>>(points);
    check_2d<std::layout_stride, layout_tiled::layout_ltr<3, 5>>(points);
  };
  check(iai::cross<2, 2>);
  check(iai::star<2, 2>);
  check(iai::box<2, 2>);
}

template <class InputSpan, bool CountStores = false, class Points>
void check_3d(std::size_t n, std::size_t radius, const Points& points, double sentinel = -9876.0);

TEST(iai_stencil, pattern_shortcuts_execute_in_three_dimensions) {
  const auto layouts = [](auto points, std::size_t radius) -> auto {
    using extents = std::extents<std::size_t, 6, 6, 6>;
    check_3d<std::mdspan<double, extents>>(6, radius, points, -999.0);
    check_3d<std::mdspan<double, extents, layout_tiled::layout_ltl<2, 3, 2>>>(6, radius, points, -999.0);
  };
  layouts(iai::cross<3>, 1);
  layouts(iai::star<3>, 1);
  layouts(iai::box<3, 2>, 2);
}

TEST(iai_stencil, every_native_inner_and_outer_order) {
  check_2d<layout_tiled::layout_rtr<3, 5>, layout_tiled::layout_rtr<3, 5>>(cross);
  check_2d<layout_tiled::layout_ltr<3, 5>, layout_tiled::layout_ltr<3, 5>>(cross);
  check_2d<layout_tiled::layout_rtl<3, 5>, layout_tiled::layout_rtl<3, 5>>(cross);
  check_2d<layout_tiled::layout_ltl<3, 5>, layout_tiled::layout_ltl<3, 5>>(cross);
  check_2d<layout_tiled::layout_rtr<3, 5>, layout_tiled::layout_ltl<3, 5>>(cross);
}

TEST(iai_stencil, mixed_standard_native_layouts) {
  check_2d<std::layout_right, layout_tiled::layout_rtr<3, 5>>(cross);
  check_2d<layout_tiled::layout_rtr<3, 5>, std::layout_right>(cross);
  check_2d<std::layout_stride, layout_tiled::layout_ltl<3, 5>>(cross);
  check_2d<layout_tiled::layout_ltr<3, 5>, std::layout_stride>(cross);
}

TEST(iai_stencil, nine_points_and_multitile_asymmetric_halos) {
  constexpr auto nine = iai::neighborhood<I, J>(iai::offsets<
                                                iai::offset<-1, -1>,
                                                iai::offset<-1, 0>,
                                                iai::offset<-1, 1>,
                                                iai::offset<0, -1>,
                                                iai::offset<0, 0>,
                                                iai::offset<0, 1>,
                                                iai::offset<1, -1>,
                                                iai::offset<1, 0>,
                                                iai::offset<1, 1>>);
  check_2d<layout_tiled::layout_ltl<3, 5>, layout_tiled::layout_ltr<3, 5>>(nine);
  constexpr auto far = iai::neighborhood<I, J>(
    iai::offsets<iai::offset<-7, -6>, iai::offset<0, -4>, iai::offset<0, 0>, iai::offset<2, 7>, iai::offset<2, 7>>
  );
  check_2d<layout_tiled::layout_rtr<2, 3>, layout_tiled::layout_rtr<2, 3>>(far, 16, 24);
  const auto runtime = iai::neighborhood<I, J>({{-7, -6}, {0, -4}, {0, 0}, {2, 7}, {2, 7}});
  check_2d<layout_tiled::layout_rtl<1, 1>, layout_tiled::layout_ltl<1, 1>>(runtime, 16, 24);
  constexpr auto negative = iai::neighborhood<I, J>(iai::offsets<iai::offset<-5, -4>, iai::offset<-2, -1>>);
  check_2d<layout_tiled::layout_ltr<2, 3>, layout_tiled::layout_rtr<2, 3>>(negative, 16, 24);
}

TEST(iai_stencil, rank_one_and_static_extents) {
  using layout = layout_tiled::layout_ltl<1>;
  std::array<double, 24> in{}, out{};
  for (std::size_t i = 0; i < in.size(); ++i) {
    in[i]  = static_cast<double>(i) - 12;
    out[i] = -999;
  }
  auto input            = std::mdspan<const double, std::extents<std::size_t, 24>, layout>(in.data());
  auto output           = std::mdspan<double, std::extents<std::size_t, 24>, layout>(out.data());
  constexpr auto points = iai::neighborhood<I>(iai::offsets<iai::offset<-6>, iai::offset<0>, iai::offset<5>>);
  iai::stencil(iai::out<I>(output), iai::in<I>(input), points, [](auto values) -> double {
    auto [west, center, east] = values;
    return west + 2 * center + 3 * east;
  });
  for (std::size_t i = 0; i < in.size(); ++i) {
    EXPECT_DOUBLE_EQ(out[i], i >= 6 && i < 19 ? in[i - 6] + 2 * in[i] + 3 * in[i + 5] : -999);
  }
}

TEST(iai_stencil, rank_three_seven_points_and_residual_partition) {
  using extents = std::extents<std::size_t, 8, 9, 10>;
  using layout  = layout_tiled::layout_ltl<2, 3, 2>;
  using span    = std::mdspan<double, extents, layout>;
  std::array<double, 720> in{}, out{}, ref{};
  auto input     = span(in.data());
  auto output    = span(out.data());
  auto reference = span(ref.data());
  for (std::size_t p = 0; p < in.size(); ++p) {
    in[p]  = static_cast<double>(static_cast<int>(p % 37) - 18);
    out[p] = ref[p] = -999;
  }
  constexpr auto seven = iai::neighborhood<I, J, K>(iai::offsets<
                                                    iai::offset<-1, 0, 0>,
                                                    iai::offset<0, -1, 0>,
                                                    iai::offset<0, 0, -1>,
                                                    iai::offset<0, 0, 0>,
                                                    iai::offset<0, 0, 1>,
                                                    iai::offset<0, 1, 0>,
                                                    iai::offset<1, 0, 0>>);
  iai::stencil(iai::out<I, J, K>(output), iai::in<I, J, K>(input), seven, directional);
  auto updater = directional;
  iai::detail::dispatch_stencil<true>(reference, input, seven, updater);
  EXPECT_EQ(out, ref);
  // 5 cuts on every axis produce 125 regions, forcing the bounded residual.
  constexpr auto many = iai::neighborhood<I, J, K>(
    iai::offsets<iai::offset<-2, -2, -2>, iai::offset<-1, -1, -1>, iai::offset<1, 1, 1>, iai::offset<2, 2, 2>>
  );
  using wide = std::mdspan<double, std::extents<std::size_t, 10, 10, 10>, layout_tiled::layout_rtr<5, 5, 5>>;
  std::array<double, 1000> in2{}, out2{}, ref2{};
  for (std::size_t p = 0; p < in2.size(); ++p) {
    in2[p] = static_cast<double>(p % 19);
  }
  auto a = wide(in2.data());
  auto b = wide(out2.data());
  auto c = wide(ref2.data());
  static_assert(
    iai::detail::stencil_row_cuts<false, wide, decltype(many)>(iai::detail::make_stencil_native_plan<wide>(many))
      .second
    == 6
  );
  iai::stencil(iai::out<I, J, K>(b), iai::in<I, J, K>(a), many, directional);
  iai::detail::dispatch_stencil<true>(c, a, many, updater);
  EXPECT_EQ(out2, ref2);
}

TEST(iai_stencil, heterogeneous_input_and_center_only) {
  std::array<int, 30> in{};
  std::array<double, 30> out{};
  for (std::size_t p = 0; p < in.size(); ++p) {
    in[p] = static_cast<int>(p) - 11;
  }
  auto input            = std::mdspan<const int, std::extents<std::size_t, 5, 6>>(in.data());
  auto output           = std::mdspan<double, std::extents<std::size_t, 5, 6>>(out.data());
  constexpr auto center = iai::neighborhood<I, J>(iai::offsets<iai::offset<0, 0>>);
  iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), center, [](auto points) -> double {
    return points[0] / 2.0;
  });
  for (std::size_t p = 0; p < in.size(); ++p) {
    EXPECT_DOUBLE_EQ(out[p], in[p] / 2.0);
  }

  const auto runtime_center = iai::neighborhood<I, J>({0, 0});
  const auto update         = [](std::array<int, 1> values) -> double {
    return values[0] / 2.0;
  };
  const auto check_mapping = [&](auto destination) -> void {
    out.fill(-99);
    iai::stencil(iai::out<I, J>(destination), iai::in<I, J>(input), runtime_center, update);
    for (std::size_t i = 0; i < 5; ++i) {
      for (std::size_t j = 0; j < 6; ++j) {
        EXPECT_DOUBLE_EQ((destination[i, j]), (input[i, j] / 2.0));
      }
    }
  };
  check_mapping(output);
  check_mapping(std::mdspan<double, std::extents<std::size_t, 5, 6>, std::layout_left>(out.data()));

  using stride_span = view2<std::layout_stride>;
  const stride_span::mapping_type mapping(extents2(5, 6), std::array<std::size_t, 2>{8, 1});
  std::vector<double> padded(static_cast<std::size_t>(mapping.required_span_size()), -99);
  std::vector<int> padded_input(padded.size(), -77);
  const auto source      = view2<std::layout_stride, int>(padded_input.data(), mapping);
  const auto destination = stride_span(padded.data(), mapping);
  for (std::size_t i = 0; i < 5; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      source[i, j] = input[i, j];
    }
  }
  iai::stencil(iai::out<I, J>(destination), iai::in<I, J>(source), runtime_center, update);
  for (std::size_t i = 0; i < padded.size(); ++i) {
    EXPECT_DOUBLE_EQ(padded[i], i % 8 < 6 ? padded_input[i] / 2.0 : -99);
  }
}

TEST(iai_stencil, affine_middle_axis_contiguous) {
  using extents = std::extents<std::size_t, 5, 37, 7>;
  using view    = std::mdspan<double, extents, std::layout_stride>;
  const view::mapping_type middle(extents{}, std::array<std::size_t, 3>{37, 1, 185});
  const view::mapping_type right(extents{}, std::array<std::size_t, 3>{259, 7, 1});
  constexpr auto points
    = iai::neighborhood<0, 1, 2>(iai::offsets<iai::offset<1, -2, 0>, iai::offset<0, 0, 0>, iai::offset<0, 3, -1>>);
  std::array<double, 5UL * 37UL * 7UL> source{}, actual{}, expected{};
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<double>(i);
  }
  const view input(source.data(), middle);
  auto updater = [](std::array<double, 3> values) -> double {
    return values[0] + 2 * values[1] - values[2];
  };
  for (const auto& mapping : {middle, right}) {
    actual.fill(-99);
    expected.fill(-99);
    const view output(actual.data(), mapping);
    const view reference(expected.data(), mapping);
    const auto interior = iai::detail::stencil_interior(output, input, points);
    const auto plan     = iai::detail::inspect_stencil_work_plan<false>(output, input, points, interior, 1);
    EXPECT_EQ(plan.inner, mapping == middle ? 1UL : 2UL);
    iai::stencil(iai::out<0, 1, 2>(output), iai::in<0, 1, 2>(input), points, updater);
    iai::detail::dispatch_stencil<true>(reference, input, points, updater);
    EXPECT_EQ(actual, expected);
  }
}

TEST(iai_stencil, empty_and_unrepresentable_halos_do_not_access_storage) {
  double sentinel = 123;
  auto empty      = view2<std::layout_right>(&sentinel, 0, 4);
  iai::stencil(iai::out<I, J>(empty), iai::in<I, J>(empty), cross, directional);
  auto small      = view2<std::layout_right>(&sentinel, 1, 1);
  const auto huge = iai::neighborhood<I, J>(
    {{std::numeric_limits<std::ptrdiff_t>::min(), 0}, {0, std::numeric_limits<std::ptrdiff_t>::max()}}
  );
  iai::stencil(iai::out<I, J>(small), iai::in<I, J>(small), huge, directional);
  EXPECT_DOUBLE_EQ(sentinel, 123);
  check_2d<std::layout_right, std::layout_right>(cross, 1, 1);
}

struct opaque_handle {
  double* pointer;
};

struct counting_proxy {
  double* pointer;          // NOLINT(misc-non-private-member-variables-in-classes)
  std::atomic<int>* writes; // NOLINT(misc-non-private-member-variables-in-classes)
  auto operator=(double value) -> counting_proxy& {
    *pointer = value;
    writes->fetch_add(1, std::memory_order_relaxed);
    return *this;
  }
};

struct proxy_accessor {
  using offset_policy    = proxy_accessor;
  using element_type     = double;
  using reference        = counting_proxy;
  using data_handle_type = opaque_handle;
  std::atomic<int>* writes; // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] auto access(data_handle_type handle, std::size_t offset) const -> reference {
    return {handle.pointer + offset, writes + offset};
  }
  [[nodiscard]] auto offset(data_handle_type handle, std::size_t offset) const -> data_handle_type {
    return {handle.pointer + offset};
  }
};

struct scaled_input_accessor {
  // Deliberately different handle types for access and offset. The stencil
  // binds an origin index without converting through offset_policy.
  using offset_policy    = std::default_accessor<double>;
  using element_type     = double;
  using reference        = double;
  using data_handle_type = opaque_handle;
  double scale; // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] auto access(data_handle_type handle, std::size_t offset) const -> reference {
    return scale * handle.pointer[offset];
  }
  [[nodiscard]] auto offset(data_handle_type handle, std::size_t offset) const -> double* {
    return handle.pointer + offset;
  }
};

struct redirected_accessor {
  using offset_policy    = std::default_accessor<double>;
  using element_type     = double;
  using reference        = double&;
  using data_handle_type = double*;
  double* storage; // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] auto access(data_handle_type, std::size_t index) const -> reference {
    return storage[index];
  }
  [[nodiscard]] auto offset(data_handle_type, std::size_t index) const -> double* {
    return storage + index;
  }
};

TEST(iai_stencil, custom_pointer_handles_do_not_imply_storage_overlap) {
  using extents = std::extents<std::size_t, 4, 5>;
  using span    = std::mdspan<double, extents, std::layout_right, redirected_accessor>;
  double address_token{};
  std::array<double, 20> in{}, out{};
  for (std::size_t i = 0; i < in.size(); ++i) {
    in[i] = static_cast<double>(i);
  }
  // Identical pointer handles, disjoint actual storage through accessor state.
  auto input  = span(&address_token, span::mapping_type{}, redirected_accessor{in.data()});
  auto output = span(&address_token, span::mapping_type{}, redirected_accessor{out.data()});
  iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), cross, directional);
  for (std::size_t i = 1; i < 3; ++i) {
    for (std::size_t j = 1; j < 4; ++j) {
      EXPECT_DOUBLE_EQ(
        (output[i, j]),
        (input[i - 1, j] + 3 * input[i, j - 1] + 5 * input[i, j] + 7 * input[i, j + 1] + 9 * input[i + 1, j])
      );
    }
  }
}

TEST(iai_stencil, custom_input_accessor_preserves_state_and_handle) {
  using layout     = layout_tiled::layout_ltr<2, 3>;
  using extents    = std::extents<std::size_t, 8, 9>;
  using input_span = std::mdspan<double, extents, layout, scaled_input_accessor>;
  std::array<double, 72> in{}, out{};
  for (std::size_t p = 0; p < in.size(); ++p) {
    in[p] = static_cast<double>(p);
  }
  auto input  = input_span(opaque_handle{in.data()}, typename input_span::mapping_type{}, scaled_input_accessor{2});
  auto output = std::mdspan<double, extents>(out.data());
  iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), cross, directional);
  for (std::size_t i = 1; i < 7; ++i) {
    for (std::size_t j = 1; j < 8; ++j) {
      EXPECT_DOUBLE_EQ(
        (output[i, j]),
        (input[i - 1, j] + 3 * input[i, j - 1] + 5 * input[i, j] + 7 * input[i, j + 1] + 9 * input[i + 1, j])
      );
    }
  }
}

TEST(iai_stencil, custom_opaque_handle_proxy_output_stores_once) {
  using layout      = layout_tiled::layout_rtr<2, 3>;
  using output_span = std::mdspan<double, std::extents<std::size_t, 8, 9>, layout, proxy_accessor>;
  using input_span  = std::mdspan<const double, std::extents<std::size_t, 8, 9>, layout>;
  std::array<double, 72> in{}, out{};
  std::array<std::atomic<int>, 72> writes{};
  auto input = input_span(in.data());
  auto output
    = output_span(opaque_handle{out.data()}, typename output_span::mapping_type{}, proxy_accessor{writes.data()});
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      input_span::mapping_type mapping;
      in[static_cast<std::size_t>(mapping(i, j))] = static_cast<double>(3 * i + j);
    }
  }
  iai::stencil<compact_cross>(iai::out<I, J>(output), iai::in<I, J>(input), directional);
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      const auto p = static_cast<std::size_t>(output.mapping()(i, j));
      EXPECT_EQ(writes[p].load(), i > 0 && i < 7 && j > 0 && j < 8 ? 1 : 0);
      if (i > 0 && i < 7 && j > 0 && j < 8) {
        EXPECT_DOUBLE_EQ(
          out[p],
          (input[i - 1, j] + 3 * input[i, j - 1] + 5 * input[i, j] + 7 * input[i, j + 1] + 9 * input[i + 1, j])
        );
      }
    }
  }
}

consteval auto wide_star_offset(std::size_t point) {
  std::array<std::ptrdiff_t, 3> result{};
  if (point != 0) {
    const auto direction  = (point - 1) % 6;
    const auto radius     = static_cast<std::ptrdiff_t>((point - 1) / 6 + 1);
    result[direction / 2] = direction % 2 == 0 ? -radius : radius;
  }
  return result;
}

template <std::size_t... P>
constexpr auto make_wide_star(std::index_sequence<P...>) {
  return iai::neighborhood<I, J, K>(
    iai::offsets<iai::offset<wide_star_offset(P)[0], wide_star_offset(P)[1], wide_star_offset(P)[2]>...>
  );
}

constexpr auto wide_star = make_wide_star(std::make_index_sequence<49>{});

template <class InputSpan, bool CountStores, class Points>
void check_3d(std::size_t n, std::size_t radius, const Points& points, double sentinel) {
  using output_span = std::mdspan<
    double,
    typename InputSpan::extents_type,
    typename InputSpan::layout_type,
    std::conditional_t<CountStores, proxy_accessor, std::default_accessor<double>>>;
  const auto volume = n * n * n;
  std::vector<double> in(volume), out(volume, sentinel), logical(volume);
  std::vector<std::atomic<int>> writes(CountStores ? volume : 0);
  auto input  = InputSpan(in.data(), n, n, n);
  auto output = [&] -> output_span {
    if constexpr (CountStores) {
      return output_span(opaque_handle{out.data()}, input.mapping(), proxy_accessor{writes.data()});
    } else {
      return output_span(out.data(), input.mapping());
    }
  }();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t k = 0; k < n; ++k) {
        const auto value = static_cast<double>(static_cast<int>((17 * i + 11 * j + 7 * k) % 37) - 18) / 8.0;
        logical[(i * n + j) * n + k]                           = value;
        in[static_cast<std::size_t>(input.mapping()(i, j, k))] = value;
      }
    }
  }
  iai::stencil(iai::out<I, J, K>(output), iai::in<I, J, K>(input), points, directional);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t k = 0; k < n; ++k) {
        const auto index = static_cast<std::size_t>(output.mapping()(i, j, k));
        const bool interior
          = i >= radius && i < n - radius && j >= radius && j < n - radius && k >= radius && k < n - radius;
        if constexpr (CountStores) {
          EXPECT_EQ(writes[index].load(std::memory_order_relaxed), interior ? 1 : 0);
        }
        double expected = sentinel;
        if (interior) {
          expected = 0;
          for (std::size_t p = 0; p < points.size; ++p) {
            const auto x = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + points[p][0]);
            const auto y = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(j) + points[p][1]);
            const auto z = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(k) + points[p][2]);
            expected += static_cast<double>(2 * p + 1) * logical[(x * n + y) * n + z];
          }
        }
        EXPECT_DOUBLE_EQ(out[index], expected) << i << ',' << j << ',' << k;
      }
    }
  }
}

template <std::size_t Tile, class Points = decltype(wide_star)>
void check_wide_star(std::size_t n, const Points& points = wide_star) {
  using input_span
    = std::mdspan<const double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<Tile, Tile, Tile>>;
  check_3d<input_span, true>(n, 8, points);
}

TEST(iai_stencil, wide_axial_star_streams_rows_and_stores_once) {
  check_wide_star<8>(32);                  // full and globally clipped tiles, radius == tile
  check_wide_star<32>(64);                 // split physical tiles
  check_wide_star<64>(64);                 // one large physical tile, independent worker pieces
  std::ptrdiff_t runtime_offsets[49][3]{}; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  for (std::size_t p = 0; p < 49; ++p) {
    for (std::size_t d = 0; d < 3; ++d) {
      runtime_offsets[p][d] = wide_star[p][d];
    }
  }
  const auto runtime_star = iai::neighborhood<I, J, K>(runtime_offsets);
  check_wide_star<8>(24, runtime_star);
}

TEST(iai_stencil, wide_packets_match_independent_values_on_full_and_clipped_tiles) {
  using extents = std::dextents<std::size_t, 3>;
  check_3d<std::mdspan<const double, extents, layout_tiled::layout_rtr<8, 8, 8>>>(32, 8, wide_star);
  check_3d<std::mdspan<const double, extents, layout_tiled::layout_rtr<32, 32, 32>>>(96, 8, wide_star);
}

TEST(iai_stencil, packet_recipes_distinguish_contiguous_and_split_intervals) {
  constexpr auto points = iai::neighborhood<I, J>({0, 1}, {0, 9}, {0, -7}, {0, 3}, {0, 0}, {0, -1});
  using description     = iai::detail::constant_neighborhood<points>;
  using span            = view2<layout_tiled::layout_rtr<4, 8>>;
  static_assert(!iai::detail::stencil_raw_packet_access<span, view2<std::layout_right, volatile double>>);
  static_assert(!iai::detail::stencil_raw_packet_access<view2<std::layout_right, volatile double>, span>);
  using proxy_span = std::mdspan<double, extents2, std::layout_right, proxy_accessor>;
  static_assert(!iai::detail::stencil_raw_packet_access<proxy_span, span>);
  using iai::detail::stencil_packet_split;
  // Equal residues share a split, including offsets reaching other tiles.
  static_assert(stencil_packet_split<4, 4, 0, 1, span, description>() == 3);
  static_assert(stencil_packet_split<4, 4, 1, 1, span, description>() == 3);
  static_assert(stencil_packet_split<4, 4, 2, 1, span, description>() == 3);
  static_assert(stencil_packet_split<4, 4, 3, 1, span, description>() == 1);
  static_assert(stencil_packet_split<4, 4, 4, 1, span, description>() == 4);
  static_assert(stencil_packet_split<4, 4, 5, 1, span, description>() == 4);
  // Cuts at either endpoint do not split the values admitted by the packet.
  static_assert(stencil_packet_split<3, 4, 0, 1, span, description>() == 4);
  static_assert(stencil_packet_split<7, 1, 0, 1, span, description>() == 1);
}

TEST(iai_stencil, packet_updater_can_read_disjoint_runtime_coefficients) {
  constexpr auto points = iai::neighborhood<0, 1>({0, 0}, {0, -3}, {0, -2}, {0, -1}, {0, 1}, {0, 2}, {0, 3});
  using span            = std::mdspan<double, std::extents<std::size_t, 4, 32>, layout_tiled::layout_rtr<2, 8>>;
  using descriptor      = iai::detail::constant_neighborhood<points>;
  static_assert(
    iai::detail::stencil_packet_width<span, span>() <= 1
    || iai::detail::stencil_raw_packet_rows<false, span, span, descriptor>()
  );
  std::array<double, 4UL * 32UL> input{}, output{};
  std::array<double, 32> coefficients{};
  const span src(input.data()), dst(output.data());
  output.fill(-77);
  for (std::size_t j = 0; j < coefficients.size(); ++j) {
    coefficients[j] = static_cast<double>(j) + 0.5;
    for (std::size_t i = 0; i < 4; ++i) {
      src[i, j] = static_cast<double>(j);
    }
  }
  iai::stencil<points>(
    iai::out<0, 1>(dst),
    iai::in<0, 1>(src),
    [weights = std::as_const(coefficients).data()](auto values) noexcept -> double {
      return values[1] + weights[static_cast<std::size_t>(values[0])];
    }
  );
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < coefficients.size(); ++j) {
      EXPECT_EQ((dst[i, j]), j >= 3 && j < 29 ? 2 * static_cast<double>(j) - 2.5 : -77);
    }
  }
}

TEST(iai_stencil, source_tile_union_binds_unique_valid_origins) {
  using span          = std::mdspan<double, std::extents<std::size_t, 24, 24, 24>, layout_tiled::layout_rtr<8, 8, 8>>;
  constexpr auto plan = iai::detail::make_stencil_native_plan<span>(wide_star);
  static_assert(plan.cacheable && plan.source_count == 7);
  constexpr auto cuts = iai::detail::stencil_row_cuts<false, span, decltype(wide_star)>(plan);
  static_assert(cuts.second == 9); // 8 unit segments, no 8^3 region product
  std::array<double, 24UL * 24UL * 24UL> storage{};
  auto view          = span(storage.data());
  const auto strides = iai::detail::stencil_outer_strides(view);
  const auto full    = iai::detail::bind_stencil_source_tiles<true>(
    plan,
    std::array<std::size_t, 3>{1, 1, 1},
    std::array<std::size_t, 3>{3, 3, 3},
    strides
  );
  const auto clipped = iai::detail::bind_stencil_source_tiles<false>(
    plan,
    std::array<std::size_t, 3>{0, 0, 0},
    std::array<std::size_t, 3>{3, 3, 3},
    strides
  );
  std::size_t full_count = 0, clipped_count = 0;
  for (std::size_t source = 0; source < plan.source_count; ++source) {
    full_count += full.valid[source];
    clipped_count += clipped.valid[source];
    if (clipped.valid[source]) {
      EXPECT_LT(clipped.origins[source], storage.size());
    }
    for (std::size_t previous = 0; previous < source; ++previous) {
      EXPECT_NE(full.origins[source], full.origins[previous]);
    }
  }
  EXPECT_EQ(full_count, 7);
  EXPECT_EQ(clipped_count, 4);
}

TEST(iai_stencil, execution_partitions_split_group_and_follow_stride_orientation) {
  using large               = view2<layout_tiled::layout_rtr<256, 256>>;
  using small               = view2<layout_tiled::layout_rtr<8, 8>>;
  double token              = 0.0;
  auto a                    = large(&token, 256, 256);
  auto b                    = small(&token, 256, 256);
  const auto large_interior = iai::detail::stencil_interior(a, a, cross);
  const auto small_interior = iai::detail::stencil_interior(b, b, cross);
  const auto split          = iai::detail::stencil_execution_shape<false>(a, a, cross, large_interior, 4);
  const auto grouped        = iai::detail::stencil_execution_shape<false>(b, b, cross, small_interior, 4);
  EXPECT_LT(split[0], 256);
  EXPECT_GE(iai::detail::stencil_work_count(split, large_interior), 4);
  EXPECT_GT(grouped[0] * grouped[1], 8 * 8);
  EXPECT_EQ(grouped[0] % 8, 0);
  EXPECT_EQ(grouped[1] % 8, 0);
  constexpr auto left_shape
    = iai::detail::stencil_block_shape<view2<std::layout_stride>, view2<std::layout_stride>, true>();
  static_assert(left_shape[0] == 1024 && left_shape[1] == 16);

  // Mixed storage must group in the output's actual affine order, even when
  // layout_stride only reveals its contiguous axis at runtime.
  using affine               = view2<std::layout_stride>;
  const auto affine_mapping  = affine::mapping_type(extents2(512, 512), std::array<std::size_t, 2>{1, 512});
  const auto affine_output   = affine(&token, affine_mapping);
  const auto tiled_input     = view2<layout_tiled::layout_rtl<8, 8>>(&token, 512, 512);
  const auto affine_interior = iai::detail::stencil_interior(affine_output, tiled_input, cross);
  const auto affine_grouped
    = iai::detail::stencil_execution_shape<true>(affine_output, tiled_input, cross, affine_interior, 4);
  EXPECT_GT(affine_grouped[0], affine_grouped[1]);

  using stride_span = std::mdspan<double, std::extents<std::size_t, 37, 43>, std::layout_stride>;
  typename stride_span::mapping_type mapping({}, std::array<std::size_t, 2>{1, 41});
  std::vector<double> input_storage(static_cast<std::size_t>(mapping.required_span_size()));
  std::vector<double> output_storage(input_storage.size(), -999);
  auto input  = stride_span(input_storage.data(), mapping);
  auto output = stride_span(output_storage.data(), mapping);
  for (std::size_t i = 0; i < 37; ++i) {
    for (std::size_t j = 0; j < 43; ++j) {
      input[i, j] = static_cast<double>(2 * i + j);
    }
  }
  iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), cross, directional);
  for (std::size_t i = 0; i < 37; ++i) {
    for (std::size_t j = 0; j < 43; ++j) {
      const bool inside = i > 0 && i < 36 && j > 0 && j < 42;
      const double expected
        = inside ? input[i - 1, j] + 3 * input[i, j - 1] + 5 * input[i, j] + 7 * input[i, j + 1] + 9 * input[i + 1, j]
                 : -999;
      EXPECT_DOUBLE_EQ((output[i, j]), expected);
    }
  }
}

TEST(iai_stencil, descriptor_capacity_falls_back_to_row_origins) {
  std::ptrdiff_t offsets[169][2]{}; // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  for (std::size_t p = 0; p < 169; ++p) {
    offsets[p][0] = (static_cast<std::ptrdiff_t>(p / 13) - 6) * 2;
    offsets[p][1] = (static_cast<std::ptrdiff_t>(p % 13) - 6) * 2;
  }
  const auto points = iai::neighborhood<I, J>(offsets);
  using span        = view2<layout_tiled::layout_rtr<2, 2>>;
  const auto plan   = iai::detail::make_stencil_native_plan<span>(points);
  EXPECT_FALSE(plan.cacheable);
  check_2d<layout_tiled::layout_rtr<2, 2>, layout_tiled::layout_rtr<2, 2>>(points, 32, 32);
}

#ifndef NDEBUG
TEST(iai_stencil, debug_contracts) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  std::array<double, 100> storage{};
  auto a        = view2<std::layout_right>(storage.data(), 5, 5);
  auto overlap  = view2<std::layout_right>(storage.data() + 1, 5, 5);
  auto mismatch = view2<std::layout_right>(storage.data() + 30, 4, 5);
  EXPECT_DEATH((iai::stencil(iai::out<I, J>(a), iai::in<I, J>(overlap), cross, directional)), "output overlaps input");
  EXPECT_DEATH(
    (iai::stencil(iai::out<I, J>(a), iai::in<I, J>(mismatch), cross, directional)),
    "incompatible logical extents"
  );
}
#endif

} // namespace

TEST(iai_stencil, sparse_events_group_duplicates_and_restore_only_owned_crossings) {
  constexpr auto points = iai::neighborhood<I, J>(iai::offsets<
                                                  iai::offset<0, 1>,
                                                  iai::offset<0, 9>,
                                                  iai::offset<0, -7>,
                                                  iai::offset<0, 3>,
                                                  iai::offset<0, 0>,
                                                  iai::offset<0, -1>>);
  using span            = view2<layout_tiled::layout_rtr<4, 8>>;
  constexpr auto plan   = iai::detail::make_stencil_native_plan<span>(points);
  constexpr auto events = iai::detail::stencil_axis_cuts<1, span, decltype(points)>(plan);
  static_assert(events.second == 5);
  static_assert(events.first[1] == 1 && events.first[2] == 5 && events.first[3] == 7);
  static_assert(events.ranges[4] == 5);
  static_assert(events.points[2] == 0 && events.points[3] == 1 && events.points[4] == 2);
  double token = 0.0;
  auto bound   = iai::detail::stencil_affine_access<span, 6>{{}, &token, {100, 100, 100, 100, 100, 100}, {8, 1}};
  // Piece [1,7) owns only the event at 5: neither entry nor exit is applied.
  iai::detail::stencil_apply_event<false>(bound, events, 2, 40);
  EXPECT_EQ(bound.origins, (std::array<std::size_t, 6>{100, 100, 100, 140, 100, 100}));
  iai::detail::stencil_apply_event<true>(bound, events, 2, 40);
  EXPECT_EQ(bound.origins, (std::array<std::size_t, 6>{100, 100, 100, 100, 100, 100}));
  check_2d<layout_tiled::layout_rtr<4, 8>, std::layout_right>(points, 20, 40);
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  const std::ptrdiff_t offsets[6][2]{{0, 1}, {0, 9}, {0, -7}, {0, 3}, {0, 0}, {0, -1}};
  check_2d<layout_tiled::layout_ltl<4, 8>, layout_tiled::layout_ltl<4, 8>>(iai::neighborhood<I, J>(offsets), 20, 40);
}

TEST(iai_stencil, affine_candidates_bound_footprint_and_retain_parallel_work) {
  using span          = std::mdspan<double, std::dextents<std::size_t, 3>>;
  double token        = 0.0;
  auto view           = span(&token, 256, 256, 256);
  const auto interior = iai::detail::stencil_interior(view, view, wide_star);
  const auto shape    = iai::detail::stencil_execution_shape<false>(view, view, wide_star, interior, 8);
  EXPECT_LE(
    (iai::detail::stencil_partition_bytes<span, span>(shape, iai::detail::stencil_halo_shape(wide_star))),
    iai::detail::stencil_default_cache_budget
  );
  EXPECT_GE(iai::detail::stencil_work_count<false>(shape, interior), 8);
  EXPECT_GT(shape[0] * shape[1] * shape[2], 1024);
  for (const auto extent : shape) {
    EXPECT_GT(extent, 0);
  }
  auto thin                = span(&token, 19, 20, 1024);
  const auto thin_interior = iai::detail::stencil_interior(thin, thin, wide_star);
  const auto thin_shape    = iai::detail::stencil_execution_shape<false>(thin, thin, wide_star, thin_interior, 8);
  EXPECT_GE(iai::detail::stencil_work_count<false>(thin_shape, thin_interior), 8);
  EXPECT_GT(thin_shape[2], thin_shape[0]);
  for (std::size_t d = 0; d < 3; ++d) {
    EXPECT_GT(thin_shape[d], 0);
    EXPECT_LE(thin_shape[d], thin_interior.end[d] - thin_interior.begin[d]);
  }

  const auto slab_shape = iai::detail::stencil_execution_shape<false>(view, view, wide_star, interior, 8, 2, true);
  EXPECT_EQ(slab_shape[2], interior.end[2] - interior.begin[2]);
  EXPECT_LE(
    (iai::detail::stencil_partition_bytes<span, span>(slab_shape, iai::detail::stencil_halo_shape(wide_star))),
    iai::detail::stencil_default_cache_budget
  );

  const auto box_interior = iai::detail::stencil_interior(view, view, iai::box<3>);
  const auto box_shape
    = iai::detail::stencil_execution_shape<false>(view, view, iai::box<3>, box_interior, 8, 2, true);
  EXPECT_LT(box_shape[2], box_interior.end[2] - box_interior.begin[2]);
  EXPECT_LE(
    (iai::detail::stencil_partition_bytes<span, span>(box_shape, iai::detail::stencil_halo_shape(iai::box<3>))),
    iai::detail::stencil_default_cache_budget
  );
}

TEST(iai_stencil, ordinary_packets_cover_clustered_cuts_and_clipped_rows) {
  constexpr auto points = iai::neighborhood<I, J>(iai::offsets<
                                                  iai::offset<-3, -3>,
                                                  iai::offset<-2, -2>,
                                                  iai::offset<-1, -1>,
                                                  iai::offset<0, 0>,
                                                  iai::offset<1, 1>,
                                                  iai::offset<2, 2>,
                                                  iai::offset<3, 3>,
                                                  iai::offset<1, 1>>);
  // Ordinary accessors enable packets; these shapes cover full rows, clipped
  // entries/exits and physical tiles below/equal/above backend packet widths.
  check_2d<layout_tiled::layout_rtr<8, 8>, layout_tiled::layout_rtr<8, 8>>(points, 24, 24);
  check_2d<layout_tiled::layout_ltl<8, 8>, layout_tiled::layout_ltl<8, 8>>(points, 24, 24);
  check_2d<layout_tiled::layout_ltr<8, 8>, layout_tiled::layout_ltr<8, 8>>(points, 24, 24);
  check_2d<layout_tiled::layout_rtl<8, 8>, layout_tiled::layout_rtl<8, 8>>(points, 24, 24);
  check_2d<layout_tiled::layout_rtr<4, 4>, std::layout_right>(points, 20, 20);
  check_2d<layout_tiled::layout_ltl<2, 2>, std::layout_left>(points, 18, 18);
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  const std::ptrdiff_t offsets[8][2]{{-3, -3}, {-2, -2}, {-1, -1}, {0, 0}, {1, 1}, {2, 2}, {3, 3}, {1, 1}};
  check_2d<layout_tiled::layout_rtr<8, 8>, std::layout_right>(iai::neighborhood<I, J>(offsets), 24, 24);
}

TEST(iai_stencil, packet_integer_and_float_nonlinear_order) {
  constexpr auto points = iai::neighborhood<0>(iai::offsets<
                                               iai::offset<-9>,
                                               iai::offset<-2>,
                                               iai::offset<-1>,
                                               iai::offset<0>,
                                               iai::offset<1>,
                                               iai::offset<2>,
                                               iai::offset<2>>);
  const auto check      = [&]<class Value, class Result = Value>() -> auto {
    using input_span  = std::mdspan<Value, std::extents<std::size_t, 32>, layout_tiled::layout_rtr<8>>;
    using output_span = std::mdspan<Result, std::extents<std::size_t, 32>, layout_tiled::layout_rtr<8>>;
    std::array<Value, 32> input_storage{};
    std::array<Result, 32> output_storage{};
    output_storage.fill(Result{-99});
    auto input  = input_span(input_storage.data());
    auto output = output_span(output_storage.data());
    for (std::size_t i = 0; i < 32; ++i) {
      input[i] = static_cast<Value>(static_cast<int>(i % 7) - 3);
    }
    const auto nonlinear = [](auto values) -> Result {
      Result result{};
      for (const auto value : values) {
        result = static_cast<Result>((result + value * value) / 2);
      }
      return result;
    };
    iai::stencil(iai::out<0>(output), iai::in<0>(input), points, nonlinear);
    for (std::size_t i = 0; i < 32; ++i) {
      auto expected = Result{-99};
      if (i >= 9 && i < 30) {
        expected = 0;
        for (const auto delta : {-9, -2, -1, 0, 1, 2, 2}) {
          const auto value = input[static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + delta)];
          expected         = static_cast<Result>((expected + value * value) / 2);
        }
      }
      EXPECT_EQ(output[i], expected);
    }
  };
  check.template operator()<int>();
  check.template operator()<float>();
  check.template operator()<float, double>();
  check.template operator()<double, float>();
  check.template operator()<int, double>();
}

TEST(iai_stencil, high_rank_source_fallback_restores_each_axis) {
  constexpr auto points = iai::neighborhood<0, 1, 2, 3, 4, 5, 6, 7>(iai::offsets<iai::offset<1, 1, 1, 1, 1, 1, 1, 1>>);
  using span            = std::
    mdspan<int, std::extents<std::size_t, 4, 4, 4, 4, 4, 4, 4, 4>, layout_tiled::layout_rtr<2, 2, 2, 2, 2, 2, 2, 2>>;
  constexpr auto plan = iai::detail::make_stencil_native_plan<span>(points);
  static_assert(!plan.cacheable);
  std::vector<int> input_storage(65536), output_storage(65536, -999);
  for (std::size_t i = 0; i < input_storage.size(); ++i) {
    input_storage[i] = static_cast<int>(i % 97);
  }
  auto input  = span(input_storage.data());
  auto output = span(output_storage.data());
  iai::stencil(
    iai::out<0, 1, 2, 3, 4, 5, 6, 7>(output),
    iai::in<0, 1, 2, 3, 4, 5, 6, 7>(input),
    points,
    [](auto values) -> int { return values[0] + 5; }
  );
  for (std::size_t flat = 0; flat < 65536; ++flat) {
    auto residue = flat;
    std::array<std::size_t, 8> coordinate{}, shifted{};
    bool inside = true;
    for (std::size_t d = 0; d < 8; ++d) {
      coordinate[d] = residue % 4;
      residue /= 4;
      inside     = inside && coordinate[d] < 3;
      shifted[d] = coordinate[d] + 1;
    }
    [&]<std::size_t... D>(std::index_sequence<D...>) -> auto {
      const auto expected = inside ? input[shifted[D]...] + 5 : -999;
      EXPECT_EQ((output[coordinate[D]...]), expected);
    }(std::make_index_sequence<8>{});
  }
}

TEST(iai_stencil, affine_work_grid_counts_admitted_spans_and_tails) {
  const iai::detail::stencil_box<2> box{{3, 11}, {13, 25}};
  EXPECT_EQ(iai::detail::stencil_work_count<false>((std::array<std::size_t, 2>{10, 14}), box), 1);
  EXPECT_EQ(iai::detail::stencil_work_count<true>((std::array<std::size_t, 2>{10, 14}), box), 4);
  EXPECT_EQ(iai::detail::stencil_work_count<false>((std::array<std::size_t, 2>{6, 8}), box), 4);
  // Overflow-safe ceil division remains valid close to the unsigned limit.
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  static_assert(iai::detail::stencil_axis_work_count<false>(7, limit - 20, limit) == 3);
  static_assert(iai::detail::stencil_axis_work_count<false>(limit, 0, limit) == 1);

  constexpr auto points
    = iai::neighborhood<I, J>(iai::offsets<iai::offset<-3, -5>, iai::offset<0, 0>, iai::offset<2, 1>>);
  const auto check = [&]<class Layout>(std::size_t m, std::size_t n) -> auto {
    using input_span  = view2<Layout>;
    using output_span = std::mdspan<double, extents2, Layout, proxy_accessor>;
    auto mapping      = make_mapping<Layout>(m, n);
    const auto size   = static_cast<std::size_t>(mapping.required_span_size());
    std::vector<double> in(size), out(size, -999);
    std::vector<std::atomic<int>> writes(size);
    auto input  = input_span(in.data(), mapping);
    auto output = output_span(opaque_handle{out.data()}, mapping, proxy_accessor{writes.data()});
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        input[i, j] = static_cast<double>(2 * i + j);
      }
    }
    const auto interior = iai::detail::stencil_interior(output, input, points);
    const auto shape    = iai::detail::stencil_execution_shape<iai::detail::stencil_inner_left<input_span>()>(
      output,
      input,
      points,
      interior,
      1
    );
    if (m == 21 && n == 35) {
      EXPECT_EQ(iai::detail::stencil_work_count<false>(shape, interior), 1);
    }
    const auto parallel_shape = iai::detail::stencil_execution_shape<iai::detail::stencil_inner_left<input_span>()>(
      output,
      input,
      points,
      interior,
      4
    );
    EXPECT_GE(iai::detail::stencil_work_count<false>(parallel_shape, interior), 4);
    iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), points, directional);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const bool inside = i >= 3 && i < m - 2 && j >= 5 && j < n - 1;
        const auto p      = static_cast<std::size_t>(mapping(i, j));
        EXPECT_EQ(writes[p].load(), inside ? 1 : 0);
        const auto expected = inside ? input[i - 3, j - 5] + 3 * input[i, j] + 5 * input[i + 2, j + 1] : -999;
        EXPECT_EQ(out[p], expected);
      }
    }
    // Any padding still has its original sentinel and no store.
    for (std::size_t p = 0; p < size; ++p) {
      if (writes[p].load() == 0) {
        EXPECT_EQ(out[p], -999);
      }
    }
  };
  check.template operator()<std::layout_right>(21, 35);
  check.template operator()<std::layout_left>(21, 35);
  check.template operator()<std::layout_stride>(21, 35);
  check.template operator()<std::layout_right>(25, 1131);
}

TEST(StencilProjected, OverwriteWithRuntimeAndConstantNeighborhoods) {
  using extent = std::dextents<std::size_t, 2>;
  using layout = layout_tiled::layout_rtl<2, 4>;
  using view   = std::mdspan<double, extent, layout>;
  for (auto n : {8u, 12u}) {
    typename view::mapping_type mapping(extent(n, n));
    std::vector<double> a(mapping.required_span_size(), -77), b(mapping.required_span_size(), -33);
    view input(a.data(), mapping), output(b.data(), mapping);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        input[i, j] = static_cast<double>(i * 100 + j);
      }
    }
    iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), cross, [](auto values) -> double {
      return 7.0 + values[2];
    });
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        EXPECT_EQ((output[i, j]), (i && j && i + 1 < n && j + 1 < n ? 7 + input[i, j] : -33));
      }
    }
    std::ranges::fill(b, -49);
    iai::stencil<cross>(iai::out<I, J>(output), iai::in<I, J>(input), [](auto values) noexcept -> double {
      return 2 * (7 + values[2]) + values[0] - values[1];
    });
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto expected
          = i && j && i + 1 < n && j + 1 < n ? 2 * (7 + input[i, j]) + input[i - 1, j] - input[i, j - 1] : -49;
        EXPECT_EQ((output[i, j]), expected);
      }
    }
  }
}

TEST(StencilProjected, FoldedAsymmetricDuplicatesNonlinear) {
  constexpr auto taps = iai::neighborhood<I, J, K>(
    iai::offsets<iai::offset<0, 0, 0>, iai::offset<-1, 2, 0>, iai::offset<1, -1, 1>, iai::offset<-1, 2, 0>>
  );
  using span = std::mdspan<float, std::dextents<std::size_t, 3>, layout_tiled::layout_rtl<2, 4, 1>>;
  typename span::mapping_type mapping(std::dextents<std::size_t, 3>(8, 12, 5));
  std::vector<float> a(mapping.required_span_size(), -99), b(mapping.required_span_size(), -77);
  span input(a.data(), mapping), output(b.data(), mapping);
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        input[i, j, k] = static_cast<float>(i * 3 + j * 2 + k);
      }
    }
  }
  iai::stencil(iai::out<I, J, K>(output), iai::in<I, J, K>(input), taps, [](auto p) -> float {
    return 3.f + p[0] * p[1] - p[2] + p[3];
  });
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      for (std::size_t k = 0; k < 5; ++k) {
        float expected = -77;
        if (i >= 1 && i + 1 < 8 && j >= 1 && j + 2 < 12 && k + 1 < 5) {
          expected = 3 + input[i, j, k] * input[i - 1, j + 2, k] - input[i + 1, j - 1, k + 1] + input[i - 1, j + 2, k];
        }
        EXPECT_EQ((output[i, j, k]), expected);
      }
    }
  }
}

namespace {
struct non_default_output {
  double value; // NOLINT(misc-non-private-member-variables-in-classes)
  non_default_output() = delete;
  explicit non_default_output(double v) : value(v) {}
};
} // namespace

TEST(StencilProjected, NonDefaultConstructibleOutputWithOut) {
  using layout = layout_tiled::layout_rtr<2, 2>;
  using ext2   = std::extents<std::size_t, 4, 4>;
  std::array<double, 16> in_storage{};
  for (std::size_t i = 0; i < 16; ++i) {
    in_storage[i] = static_cast<double>(i + 1);
  }
  std::vector<non_default_output> out_storage(16, non_default_output{-5.0});
  std::mdspan<const double, ext2, layout> input(in_storage.data());
  std::mdspan<non_default_output, ext2, layout> output(out_storage.data());
  iai::stencil(iai::out<I, J>(output), iai::in<I, J>(input), cross, [](auto pts) -> non_default_output {
    return non_default_output{pts[0] + pts[1] + pts[2] + pts[3] + pts[4]};
  });
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      const bool inside = i > 0 && i < 3 && j > 0 && j < 3;
      const double expected
        = inside ? input[i - 1, j] + input[i, j - 1] + input[i, j] + input[i, j + 1] + input[i + 1, j] : -5.0;
      EXPECT_DOUBLE_EQ((output[i, j].value), expected);
    }
  }
}
