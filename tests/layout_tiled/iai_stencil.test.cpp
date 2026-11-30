// tests/layout_tiled/iai_stencil.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <atomic>
#include <cstddef>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <iai/stencil.hpp>

namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

constexpr auto cross = iai::neighborhood<I, J>(
  iai::offsets<iai::offset<-1, 0>, iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>, iai::offset<1, 0>>
);

constexpr auto directional = [](auto& update, auto values) -> auto {
  for (std::size_t p = 0; p < values.size(); ++p) {
    update += static_cast<double>(2 * p + 1) * values[p];
  }
};

template <class... Arguments>
concept can_stencil = requires(Arguments... arguments) { iai::stencil<I, J>(arguments...); };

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

static_assert(can_stencil<view2<std::layout_right>, view2<std::layout_left>, decltype(cross), decltype(directional)>);
static_assert(
  !can_stencil<view2<std::layout_right, const double>, view2<std::layout_left>, decltype(cross), decltype(directional)>
);
static_assert(!can_make_2d<iai::offset<1>>);
static_assert(!can_stencil<
              view2<layout_tiled::layout_rtr<2, 3>>,
              view2<layout_tiled::layout_rtr<2, 2>>,
              decltype(cross),
              decltype(directional)>);
static_assert(!can_stencil<
              std::mdspan<double, std::extents<std::size_t, 4, 4>>,
              std::mdspan<double, std::extents<std::size_t, 4, 5>>,
              decltype(cross),
              decltype(directional)>);
static_assert(!can_stencil<view2<std::layout_right>, view2<std::layout_right>, decltype(cross), int>);

struct custom_layout {
  template <class Extents>
  struct mapping : std::layout_right::mapping<Extents> {
    using layout_type = custom_layout;
    using std::layout_right::mapping<Extents>::mapping;
  };
};
static_assert(!can_stencil<view2<custom_layout>, view2<std::layout_right>, decltype(cross), decltype(directional)>);

template <class Layout>
auto make_mapping(std::size_t m, std::size_t n) {
  using mapping = typename Layout::template mapping<extents2>;
  if constexpr (std::is_same_v<Layout, std::layout_stride>) {
    return mapping(extents2(m, n), std::array<std::size_t, 2>{2 * n + 3, 2});
  } else {
    return mapping(extents2(m, n));
  }
}

template <class InputLayout, class OutputLayout, class Points>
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
  iai::stencil<I, J>(output, input, points, directional);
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
  iai::md_stencil<I>(output, input, points, [](auto& update, auto values) -> auto {
    auto [west, center, east] = values;
    update                    = west + 2 * center + 3 * east;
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
  iai::stencil<I, J, K>(output, input, seven, directional);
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
  static_assert(iai::detail::make_stencil_partition<wide, wide>(many).region_count() == 125);
  iai::stencil<I, J, K>(b, a, many, directional);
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
  iai::stencil<I, J>(output, input, center, [](auto& update, auto points) -> auto { update = points[0] / 2.0; });
  for (std::size_t p = 0; p < in.size(); ++p) {
    EXPECT_DOUBLE_EQ(out[p], in[p] / 2.0);
  }
}

TEST(iai_stencil, empty_and_unrepresentable_halos_do_not_access_storage) {
  double sentinel = 123;
  auto empty      = view2<std::layout_right>(&sentinel, 0, 4);
  iai::stencil<I, J>(empty, empty, cross, directional);
  auto small      = view2<std::layout_right>(&sentinel, 1, 1);
  const auto huge = iai::neighborhood<I, J>(
    {{std::numeric_limits<std::ptrdiff_t>::min(), 0}, {0, std::numeric_limits<std::ptrdiff_t>::max()}}
  );
  iai::stencil<I, J>(small, small, huge, directional);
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
  iai::stencil<I, J>(output, input, cross, directional);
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
  iai::stencil<I, J>(output, input, cross, directional);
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

#ifndef NDEBUG
TEST(iai_stencil, debug_contracts) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  std::array<double, 100> storage{};
  auto a        = view2<std::layout_right>(storage.data(), 5, 5);
  auto overlap  = view2<std::layout_right>(storage.data() + 1, 5, 5);
  auto mismatch = view2<std::layout_right>(storage.data() + 30, 4, 5);
  EXPECT_DEATH((iai::stencil<I, J>(a, overlap, cross, directional)), "output overlaps input");
  EXPECT_DEATH((iai::stencil<I, J>(a, mismatch, cross, directional)), "incompatible logical extents");
}
#endif

} // namespace
