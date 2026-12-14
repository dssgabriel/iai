// tests/layout_tiled/iai_tiled_strided.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include <iai/md_reduce.hpp>
#include <iai/stencil.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <layout_tiled/layout_tiled_strided.hpp>

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

auto make_strided_slice(std::size_t first, std::size_t last, std::size_t stride) -> auto {
  return std::range_slice<std::size_t, std::size_t, std::size_t>{first, last, stride};
}

template <class Layout3D>
auto check_fixed_plane_gemm(std::size_t fixed_axis, std::size_t slice_index) -> void {
  constexpr std::size_t n = 12;
  using ext3              = std::dextents<std::size_t, 3>;
  using map3              = typename Layout3D::template mapping<ext3>;
  const map3 m(ext3(n, n, n));
  std::vector<double> a_buf(m.required_span_size()), b_buf(m.required_span_size()),
    c_buf(m.required_span_size(), -9.0);
  const std::mdspan<double, ext3, Layout3D> a3(a_buf.data(), m);
  const std::mdspan<double, ext3, Layout3D> b3(b_buf.data(), m);
  const std::mdspan<double, ext3, Layout3D> c3(c_buf.data(), m);

  for (std::size_t x = 0; x < n; ++x) {
    for (std::size_t y = 0; y < n; ++y) {
      for (std::size_t z = 0; z < n; ++z) {
        a3[x, y, z] = static_cast<double>((x * 3 + y * 5 + z * 7) % 17) - 8.0;
        b3[x, y, z] = static_cast<double>((x * 11 + y * 2 + z * 3) % 13) - 6.0;
      }
    }
  }

  auto run = [&](auto a2, auto b2, auto c2) {
    static_assert(iai::detail::recognized_layout_tiled_strided_mdspan<decltype(a2)>);
    CHECK(a2.mapping().is_tile_aligned());

    auto out_bind = iai::out<I, J>(c2, 1.5);
    auto a_bind   = iai::in<I, K>(a2);
    auto b_bind   = iai::in<K, J>(b2);
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(out_bind, std::tuple{a_bind, b_bind}))
      == iai::detail::strided_tiled_reduce_path::tiled_aligned
    );

    iai::md_reduce<K>(out_bind, a_bind, b_bind, [](double& acc, double lhs, double rhs) { acc += lhs * rhs; });

    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double expected = 1.5;
        for (std::size_t k = 0; k < n; ++k) {
          expected += a2[i, k] * b2[k, j];
        }
        CHECK_THAT((c2[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  };

  if (fixed_axis == 0) {
    run(
      std::submdspan(a3, slice_index, std::full_extent, std::full_extent),
      std::submdspan(b3, slice_index, std::full_extent, std::full_extent),
      std::submdspan(c3, slice_index, std::full_extent, std::full_extent)
    );
  } else {
    run(
      std::submdspan(a3, std::full_extent, std::full_extent, slice_index),
      std::submdspan(b3, std::full_extent, std::full_extent, slice_index),
      std::submdspan(c3, std::full_extent, std::full_extent, slice_index)
    );
  }
}

TEST_CASE("iai-tiled-strided.traits-and-tier1-reduce-paths", "[iai-tiled-strided]") {
  using strided_map_2d = layout_tiled::layout_tiled_strided<4, 4>::mapping<std::dextents<std::size_t, 2>>;
  static_assert(iai::detail::recognized_layout_tiled_strided_mapping<strided_map_2d>);
  static_assert(iai::detail::any_recognized_layout_tiled_mapping<strided_map_2d>);
  static_assert(!iai::detail::recognized_layout_tiled_mapping<strided_map_2d>);
  static_assert(
    iai::detail::layout_tiled_strided_mapping_traits<strided_map_2d>::tile_extents == std::array<std::size_t, 2>{4, 4}
  );

  // Tier 1B: fixed-i (dense inner tile) and fixed-k (strided inner tile) planes across all 4 layouts
  check_fixed_plane_gemm<layout_tiled::layout_rtr<4, 4, 4>>(0, 2);
  check_fixed_plane_gemm<layout_tiled::layout_rtr<4, 4, 4>>(2, 3);
  check_fixed_plane_gemm<layout_tiled::layout_ltl<4, 4, 4>>(0, 1);
  check_fixed_plane_gemm<layout_tiled::layout_ltl<4, 4, 4>>(2, 2);
  check_fixed_plane_gemm<layout_tiled::layout_rtl<4, 4, 4>>(0, 3);
  check_fixed_plane_gemm<layout_tiled::layout_ltr<4, 4, 4>>(2, 1);
}

TEST_CASE("iai-tiled-strided.tier1-strided-and-aligned-subdomain-reduce", "[iai-tiled-strided]") {
  constexpr std::size_t n = 16;
  using ext2              = std::dextents<std::size_t, 2>;
  using layout2           = layout_tiled::layout_rtr<4, 4>;
  using map2              = layout2::mapping<ext2>;
  const map2 m(ext2(n, n));
  std::vector<double> a_buf(m.required_span_size()), b_buf(m.required_span_size()), c_buf(m.required_span_size(), 2.0);
  const std::mdspan<double, ext2, layout2> a(a_buf.data(), m);
  const std::mdspan<double, ext2, layout2> b(b_buf.data(), m);
  const std::mdspan<double, ext2, layout2> c(c_buf.data(), m);

  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      a[i, j] = static_cast<double>(i + 2 * j + 1);
      b[i, j] = static_cast<double>(3 * static_cast<std::ptrdiff_t>(i) - static_cast<std::ptrdiff_t>(j));
      c[i, j] = 2.0;
    }
  }

  // Tier 1A: single-tile subviews (is_strided() == true) take affine_strided path + inout accumulation
  {
    const auto a_sub
      = std::submdspan(a, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{0, 4});
    const auto b_sub
      = std::submdspan(b, std::pair<std::size_t, std::size_t>{0, 4}, std::pair<std::size_t, std::size_t>{8, 12});
    const auto c_sub
      = std::submdspan(c, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{8, 12});
    CHECK((a_sub.mapping().is_strided() && b_sub.mapping().is_strided() && c_sub.mapping().is_strided()));
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::inout<I, J>(c_sub),
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      ))
      == iai::detail::strided_tiled_reduce_path::affine_strided
    );

    iai::md_reduce<K>(
      iai::inout<I, J>(c_sub),
      iai::in<I, K>(a_sub),
      iai::in<K, J>(b_sub),
      [](double& acc, double lhs, double rhs) { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        double expected = 2.0;
        for (std::size_t k = 0; k < 4; ++k) {
          expected += a[4 + i, k] * b[k, 8 + j];
        }
        CHECK_THAT((c[4 + i, 8 + j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }

  // Tier 1B: mixed layout_tiled_strided inputs + base layout_rtr output
  {
    const auto a_sub
      = std::submdspan(a, std::pair<std::size_t, std::size_t>{4, 12}, std::pair<std::size_t, std::size_t>{4, 16});
    const auto b_sub
      = std::submdspan(b, std::pair<std::size_t, std::size_t>{4, 16}, std::pair<std::size_t, std::size_t>{0, 8});
    std::vector<double> out_buf(64, -1.0);
    const std::mdspan<double, ext2, layout2> out_view(out_buf.data(), map2(ext2(8, 8)));

    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::out<I, J>(out_view, 0.0),
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      ))
      == iai::detail::strided_tiled_reduce_path::tiled_aligned
    );

    iai::md_reduce<K>(
      iai::out<I, J>(out_view, 0.0),
      iai::in<I, K>(a_sub),
      iai::in<K, J>(b_sub),
      [](double& acc, double lhs, double rhs) { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        double expected = 0.0;
        for (std::size_t k = 0; k < 12; ++k) {
          expected += a[4 + i, 4 + k] * b[4 + k, j];
        }
        CHECK_THAT((out_view[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }

  // Fallback: non-unit slice_stride > 1 with tile_jump > 0
  {
    const auto a_step = std::submdspan(a, make_strided_slice(0, 16, 2), make_strided_slice(0, 16, 2));
    const auto b_step = std::submdspan(b, make_strided_slice(0, 16, 2), make_strided_slice(0, 16, 2));
    std::vector<double> out_buf(64, -5.0);
    const std::mdspan<double, ext2, layout2> out_view(out_buf.data(), map2(ext2(8, 8)));
    CHECK_FALSE(a_step.mapping().is_contiguous_tiled());
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::out<I, J>(out_view, 0.0),
        std::tuple{iai::in<I, K>(a_step), iai::in<K, J>(b_step)}
      ))
      == iai::detail::strided_tiled_reduce_path::direct_fallback
    );

    iai::md_reduce<K>(
      iai::out<I, J>(out_view, 0.0),
      iai::in<I, K>(a_step),
      iai::in<K, J>(b_step),
      [](double& acc, double lhs, double rhs) { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        double expected = 0.0;
        for (std::size_t k = 0; k < 8; ++k) {
          expected += a[2 * i, 2 * k] * b[2 * k, 2 * j];
        }
        CHECK_THAT((out_view[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }
}

TEST_CASE("iai-tiled-strided.tier1-stencil-strided-and-fixed-planes", "[iai-tiled-strided]") {
  constexpr auto star_2d = iai::neighborhood<0, 1>(
    iai::offsets<iai::offset<-1, 0>, iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>, iai::offset<1, 0>>
  );
  const auto dyn_star_2d = iai::neighborhood<0, 1>({{-1, 0}, {0, -1}, {0, 0}, {0, 1}, {1, 0}});

  constexpr std::size_t n = 16;
  using ext3              = std::dextents<std::size_t, 3>;
  using map3              = layout_tiled::layout_rtr<4, 4, 4>::mapping<ext3>;
  const map3 m3(ext3(n, n, n));
  std::vector<double> in_buf(m3.required_span_size()), out_buf(m3.required_span_size(), -7.0);
  const std::mdspan<double, ext3, layout_tiled::layout_rtr<4, 4, 4>> in3(in_buf.data(), m3);
  const std::mdspan<double, ext3, layout_tiled::layout_rtr<4, 4, 4>> out3(out_buf.data(), m3);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t k = 0; k < n; ++k) {
        in3[i, j, k] = static_cast<double>(i * 100 + j * 10 + k + 1);
      }
    }
  }

  const auto check_2d_stencil = [&](auto out_view, auto in_view, const auto& nb) {
    const auto rows = out_view.extent(0);
    const auto cols = out_view.extent(1);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        out_view[i, j] = -7.0;
      }
    }
    iai::stencil(iai::out<0, 1>(out_view), iai::in<0, 1>(in_view), nb, [](auto v) {
      return v[0] + 2.0 * v[1] + 3.0 * v[2] + 4.0 * v[3] + 5.0 * v[4];
    });
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        if (i == 0 || i + 1 == rows || j == 0 || j + 1 == cols) {
          CHECK_THAT((out_view[i, j]), Catch::Matchers::WithinULP(-7.0, 4));
        } else {
          const double expected = in_view[i - 1, j] + 2.0 * in_view[i, j - 1] + 3.0 * in_view[i, j]
                                  + 4.0 * in_view[i, j + 1] + 5.0 * in_view[i + 1, j];
          CHECK_THAT((out_view[i, j]), Catch::Matchers::WithinULP(expected, 4));
        }
      }
    }
  };

  // Tier 1B: fixed-i plane (dense inner) & fixed-k plane (strided inner), static & dynamic
  const auto in_plane_i  = std::submdspan(in3, std::size_t{2}, std::full_extent, std::full_extent);
  const auto out_plane_i = std::submdspan(out3, std::size_t{2}, std::full_extent, std::full_extent);
  CHECK(in_plane_i.mapping().is_tile_aligned());
  check_2d_stencil(out_plane_i, in_plane_i, star_2d);
  check_2d_stencil(out_plane_i, in_plane_i, dyn_star_2d);

  const auto in_plane_k  = std::submdspan(in3, std::full_extent, std::full_extent, std::size_t{3});
  const auto out_plane_k = std::submdspan(out3, std::full_extent, std::full_extent, std::size_t{3});
  CHECK(in_plane_k.mapping().is_tile_aligned());
  check_2d_stencil(out_plane_k, in_plane_k, star_2d);

  // Tier 1A: single-tile strided subview (is_strided() == true)
  const auto in_single
    = std::submdspan(in_plane_i, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{4, 8});
  const auto out_single = std::submdspan(
    out_plane_i,
    std::pair<std::size_t, std::size_t>{4, 8},
    std::pair<std::size_t, std::size_t>{4, 8}
  );
  CHECK((in_single.mapping().is_strided() && out_single.mapping().is_strided()));
  check_2d_stencil(out_single, in_single, star_2d);

  // Mixed: layout_right output + layout_tiled_strided input, and vice versa
  std::vector<double> dense_buf(n * n, -7.0);
  const std::mdspan<double, std::dextents<std::size_t, 2>> dense_out(dense_buf.data(), n, n);
  check_2d_stencil(dense_out, in_plane_i, star_2d);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      dense_out[i, j] = in_plane_i[i, j];
    }
  }
  check_2d_stencil(out_plane_i, dense_out, star_2d);

  // Fallback: non-unit slice_stride > 1 with tile_jump > 0
  const auto in_step  = std::submdspan(in_plane_i, make_strided_slice(0, n, 2), make_strided_slice(0, n, 2));
  const auto out_step = std::submdspan(out_plane_i, make_strided_slice(0, n, 2), make_strided_slice(0, n, 2));
  CHECK_FALSE(in_step.mapping().is_contiguous_tiled());
  check_2d_stencil(out_step, in_step, star_2d);
}

template <class Layout2D>
auto check_tier2_unaligned_gemm(
  std::size_t i0,
  std::size_t i1,
  std::size_t j0,
  std::size_t j1,
  std::size_t k0,
  std::size_t k1,
  bool use_inout
) -> void {
  constexpr std::size_t n = 16;
  using ext2              = std::dextents<std::size_t, 2>;
  using map2              = typename Layout2D::template mapping<ext2>;
  const map2 m(ext2(n, n));
  std::vector<double> a_buf(m.required_span_size()), b_buf(m.required_span_size()),
    c_buf(m.required_span_size(), 3.25);
  const std::mdspan<double, ext2, Layout2D> a(a_buf.data(), m);
  const std::mdspan<double, ext2, Layout2D> b(b_buf.data(), m);
  const std::mdspan<double, ext2, Layout2D> c(c_buf.data(), m);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t col = 0; col < n; ++col) {
      a[r, col] = static_cast<double>((r * 5 + col * 3) % 19) - 9.0;
      b[r, col] = static_cast<double>((r * 7 + col * 2) % 17) - 8.0;
      c[r, col] = 3.25;
    }
  }
  const auto a_sub
    = std::submdspan(a, std::pair<std::size_t, std::size_t>{i0, i1}, std::pair<std::size_t, std::size_t>{k0, k1});
  const auto b_sub
    = std::submdspan(b, std::pair<std::size_t, std::size_t>{k0, k1}, std::pair<std::size_t, std::size_t>{j0, j1});
  const auto c_sub
    = std::submdspan(c, std::pair<std::size_t, std::size_t>{i0, i1}, std::pair<std::size_t, std::size_t>{j0, j1});
  const auto init_val = use_inout ? 3.25 : 1.75;

  if (use_inout) {
    auto out_bind = iai::inout<I, J>(c_sub);
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        out_bind,
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      ))
      == iai::detail::strided_tiled_reduce_path::tiled_peel_body_remainder
    );
    iai::md_reduce<K>(out_bind, iai::in<I, K>(a_sub), iai::in<K, J>(b_sub), [](double& acc, double lhs, double rhs) {
      acc += lhs * rhs;
    });
  } else {
    auto out_bind = iai::out<I, J>(c_sub, init_val);
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        out_bind,
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      ))
      == iai::detail::strided_tiled_reduce_path::tiled_peel_body_remainder
    );
    iai::md_reduce<K>(out_bind, iai::in<I, K>(a_sub), iai::in<K, J>(b_sub), [](double& acc, double lhs, double rhs) {
      acc += lhs * rhs;
    });
  }

  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t col = 0; col < n; ++col) {
      if (r < i0 || r >= i1 || col < j0 || col >= j1) {
        CHECK_THAT((c[r, col]), Catch::Matchers::WithinULP(3.25, 4));
      } else {
        double expected = init_val;
        for (std::size_t k = k0; k < k1; ++k) {
          expected += a[r, k] * b[k, col];
        }
        CHECK_THAT((c[r, col]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }
}

TEST_CASE("iai-tiled-strided.tier2-unaligned-peel-body-remainder-reduce", "[iai-tiled-strided]") {
  // Peel + aligned full-tile body + remainder across all 4 base tiled layouts
  check_tier2_unaligned_gemm<layout_tiled::layout_rtr<4, 4>>(1, 15, 2, 13, 3, 14, false);
  check_tier2_unaligned_gemm<layout_tiled::layout_rtr<4, 4>>(1, 15, 2, 13, 3, 14, true);
  check_tier2_unaligned_gemm<layout_tiled::layout_ltl<4, 4>>(1, 14, 3, 15, 2, 13, false);
  check_tier2_unaligned_gemm<layout_tiled::layout_rtl<4, 4>>(2, 15, 1, 13, 1, 14, true);
  check_tier2_unaligned_gemm<layout_tiled::layout_ltr<4, 4>>(3, 14, 2, 15, 1, 13, false);

  // Short partial slice crossing a single tile boundary (zero full body tiles: peel + remainder only)
  check_tier2_unaligned_gemm<layout_tiled::layout_rtr<4, 4>>(3, 6, 2, 7, 3, 6, false);

  // Conflicting phases on shared axis K -> cleanly selects direct_fallback and preserves exact result
  {
    constexpr std::size_t n = 16;
    using ext2              = std::dextents<std::size_t, 2>;
    using layout2           = layout_tiled::layout_rtr<4, 4>;
    const layout2::mapping<ext2> m(ext2(n, n));
    std::vector<double> a_buf(m.required_span_size()), b_buf(m.required_span_size()),
      c_buf(m.required_span_size(), 0.0);
    const std::mdspan<double, ext2, layout2> a(a_buf.data(), m), b(b_buf.data(), m), c(c_buf.data(), m);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        a[i, j] = static_cast<double>(i + 3 * j + 1);
        b[i, j] = static_cast<double>(2 * i + j + 1);
      }
    }
    const auto a_sub
      = std::submdspan(a, std::pair<std::size_t, std::size_t>{1, 13}, std::pair<std::size_t, std::size_t>{1, 13});
    const auto b_sub
      = std::submdspan(b, std::pair<std::size_t, std::size_t>{2, 14}, std::pair<std::size_t, std::size_t>{1, 13});
    const auto c_sub
      = std::submdspan(c, std::pair<std::size_t, std::size_t>{1, 13}, std::pair<std::size_t, std::size_t>{1, 13});
    CHECK(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::out<I, J>(c_sub, 0.0),
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      ))
      == iai::detail::strided_tiled_reduce_path::direct_fallback
    );
    iai::md_reduce<K>(
      iai::out<I, J>(c_sub, 0.0),
      iai::in<I, K>(a_sub),
      iai::in<K, J>(b_sub),
      [](double& acc, double lhs, double rhs) { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 12; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        double expected = 0.0;
        for (std::size_t k = 0; k < 12; ++k) {
          expected += a[1 + i, 1 + k] * b[2 + k, 1 + j];
        }
        CHECK_THAT((c[1 + i, 1 + j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }
}

TEST_CASE("iai-tiled-strided.tier2-halo-trimmed-stencil-peel-body-remainder", "[iai-tiled-strided]") {
  constexpr auto star_2d = iai::neighborhood<0, 1>(
    iai::offsets<iai::offset<-1, 0>, iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>, iai::offset<1, 0>>
  );
  const auto dyn_asym_2d = iai::neighborhood<0, 1>({{-2, 0}, {0, -1}, {0, 0}, {0, 2}, {1, 1}});

  auto check_2d_halo_trim = [&]<class Layout2D>(std::size_t rows, std::size_t cols) {
    using ext2 = std::dextents<std::size_t, 2>;
    const typename Layout2D::template mapping<ext2> m(ext2(rows, cols));
    std::vector<double> in_buf(m.required_span_size()), out_buf(m.required_span_size(), -11.0);
    const std::mdspan<double, ext2, Layout2D> in(in_buf.data(), m), out(out_buf.data(), m);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        in[i, j] = static_cast<double>(i * 37 + j + 1);
      }
    }
    // 1-cell halo trim: phase = (1, 1), non-multiple extents (rows - 2, cols - 2)
    const auto in_sub = std::submdspan(
      in,
      std::pair<std::size_t, std::size_t>{1, rows - 1},
      std::pair<std::size_t, std::size_t>{1, cols - 1}
    );
    const auto out_sub = std::submdspan(
      out,
      std::pair<std::size_t, std::size_t>{1, rows - 1},
      std::pair<std::size_t, std::size_t>{1, cols - 1}
    );
    CHECK_FALSE(in_sub.mapping().is_tile_aligned());
    CHECK(in_sub.mapping().is_contiguous_tiled());
    CHECK(
      iai::detail::inspect_stencil_tiled_strided_path(out_sub, in_sub)
      == iai::detail::stencil_tiled_strided_path::tiled_peel_body_remainder
    );

    const auto run_and_verify = [&](const auto& nb) {
      std::ranges::fill(out_buf, -11.0);
      iai::stencil(iai::out<0, 1>(out_sub), iai::in<0, 1>(in_sub), nb, [](auto v) {
        return v[0] + 2.0 * v[1] + 3.0 * v[2] + 4.0 * v[3] + 5.0 * v[4];
      });
      const auto sub_r = out_sub.extent(0);
      const auto sub_c = out_sub.extent(1);
      for (std::size_t i = 0; i < sub_r; ++i) {
        for (std::size_t j = 0; j < sub_c; ++j) {
          bool admitted   = true;
          double expected = 0.0;
          for (std::size_t p = 0; p < 5; ++p) {
            const auto rr = static_cast<std::ptrdiff_t>(i) + nb[p][0];
            const auto cc = static_cast<std::ptrdiff_t>(j) + nb[p][1];
            if (rr < 0 || cc < 0 || rr >= static_cast<std::ptrdiff_t>(sub_r)
                || cc >= static_cast<std::ptrdiff_t>(sub_c)) {
              admitted = false;
              break;
            }
            expected
              += static_cast<double>(p + 1) * in_sub[static_cast<std::size_t>(rr), static_cast<std::size_t>(cc)];
          }
          CHECK_THAT((out_sub[i, j]), Catch::Matchers::WithinULP(admitted ? expected : -11.0, 4));
        }
      }
      // Untouched halo border outside submdspan
      for (std::size_t j = 0; j < cols; ++j) {
        CHECK_THAT((out[0, j]), Catch::Matchers::WithinULP(-11.0, 4));
        CHECK_THAT((out[rows - 1, j]), Catch::Matchers::WithinULP(-11.0, 4));
      }
    };

    run_and_verify(star_2d);
    run_and_verify(dyn_asym_2d);
  };

  check_2d_halo_trim.template operator()<layout_tiled::layout_rtr<4, 8>>(16, 24);
  check_2d_halo_trim.template operator()<layout_tiled::layout_ltl<4, 8>>(16, 24);
  check_2d_halo_trim.template operator()<layout_tiled::layout_rtl<4, 8>>(16, 24);
  check_2d_halo_trim.template operator()<layout_tiled::layout_ltr<4, 8>>(16, 24);

  // 3D halo-trimmed interior on layout_rtr<4, 4, 4> and layout_rtl<2, 4, 1>
  constexpr auto star_3d  = iai::neighborhood<0, 1, 2>(iai::offsets<
                                                       iai::offset<-1, 0, 0>,
                                                       iai::offset<0, -1, 0>,
                                                       iai::offset<0, 0, -1>,
                                                       iai::offset<0, 0, 0>,
                                                       iai::offset<0, 0, 1>,
                                                       iai::offset<0, 1, 0>,
                                                       iai::offset<1, 0, 0>>);
  auto check_3d_halo_trim = [&]<class Layout3D>(std::size_t n) {
    using ext3 = std::dextents<std::size_t, 3>;
    const typename Layout3D::template mapping<ext3> m(ext3(n, n, n));
    std::vector<double> in_buf(m.required_span_size()), out_buf(m.required_span_size(), -5.0);
    const std::mdspan<double, ext3, Layout3D> in(in_buf.data(), m), out(out_buf.data(), m);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < n; ++k) {
          in[i, j, k] = static_cast<double>(i * 100 + j * 11 + k + 1);
        }
      }
    }
    const auto in_sub = std::submdspan(
      in,
      std::pair<std::size_t, std::size_t>{1, n - 1},
      std::pair<std::size_t, std::size_t>{1, n - 1},
      std::pair<std::size_t, std::size_t>{1, n - 1}
    );
    const auto out_sub = std::submdspan(
      out,
      std::pair<std::size_t, std::size_t>{1, n - 1},
      std::pair<std::size_t, std::size_t>{1, n - 1},
      std::pair<std::size_t, std::size_t>{1, n - 1}
    );
    CHECK(
      iai::detail::inspect_stencil_tiled_strided_path(out_sub, in_sub)
      == iai::detail::stencil_tiled_strided_path::tiled_peel_body_remainder
    );
    iai::stencil(iai::out<0, 1, 2>(out_sub), iai::in<0, 1, 2>(in_sub), star_3d, [](auto v) {
      return v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6];
    });
    const auto sub_n = n - 2;
    for (std::size_t i = 0; i < sub_n; ++i) {
      for (std::size_t j = 0; j < sub_n; ++j) {
        for (std::size_t k = 0; k < sub_n; ++k) {
          if (i == 0 || i + 1 == sub_n || j == 0 || j + 1 == sub_n || k == 0 || k + 1 == sub_n) {
            CHECK_THAT((out_sub[i, j, k]), Catch::Matchers::WithinULP(-5.0, 4));
          } else {
            const double expected = in_sub[i - 1, j, k] + in_sub[i, j - 1, k] + in_sub[i, j, k - 1] + in_sub[i, j, k]
                                    + in_sub[i, j, k + 1] + in_sub[i, j + 1, k] + in_sub[i + 1, j, k];
            CHECK_THAT((out_sub[i, j, k]), Catch::Matchers::WithinULP(expected, 4));
          }
        }
      }
    }
  };
  check_3d_halo_trim.template operator()<layout_tiled::layout_rtr<4, 4, 4>>(12);
  check_3d_halo_trim.template operator()<layout_tiled::layout_rtl<2, 4, 1>>(12);

  // Mixed: affine layout_right + unaligned layout_tiled_strided, plus mismatched-phase fallback
  {
    using ext2 = std::dextents<std::size_t, 2>;
    const layout_tiled::layout_rtr<4, 4>::mapping<ext2> m(ext2(16, 16));
    std::vector<double> in_buf(m.required_span_size()), out_buf(m.required_span_size(), -2.0);
    const std::mdspan<double, ext2, layout_tiled::layout_rtr<4, 4>> in(in_buf.data(), m), out(out_buf.data(), m);
    for (std::size_t i = 0; i < 16; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        in[i, j] = static_cast<double>(i * 19 + j + 1);
      }
    }
    const auto in_sub
      = std::submdspan(in, std::pair<std::size_t, std::size_t>{1, 14}, std::pair<std::size_t, std::size_t>{2, 15});
    std::vector<double> dense_buf(13UL * 13UL, -2.0);
    const std::mdspan<double, ext2> dense(dense_buf.data(), 13, 13);
    CHECK(
      iai::detail::inspect_stencil_tiled_strided_path(dense, in_sub)
      == iai::detail::stencil_tiled_strided_path::tiled_peel_body_remainder
    );
    iai::stencil(iai::out<0, 1>(dense), iai::in<0, 1>(in_sub), star_2d, [](auto v) {
      return v[0] + v[1] + v[2] + v[3] + v[4];
    });
    for (std::size_t i = 1; i < 12; ++i) {
      for (std::size_t j = 1; j < 12; ++j) {
        const double expected
          = in_sub[i - 1, j] + in_sub[i, j - 1] + in_sub[i, j] + in_sub[i, j + 1] + in_sub[i + 1, j];
        CHECK_THAT((dense[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }

    // Mismatched phases: output at {2, 15} vs input at {1, 14} -> reference_fallback
    const auto out_shifted
      = std::submdspan(out, std::pair<std::size_t, std::size_t>{2, 15}, std::pair<std::size_t, std::size_t>{1, 14});
    CHECK(
      iai::detail::inspect_stencil_tiled_strided_path(out_shifted, in_sub)
      == iai::detail::stencil_tiled_strided_path::reference_fallback
    );
    iai::stencil(iai::out<0, 1>(out_shifted), iai::in<0, 1>(in_sub), star_2d, [](auto v) {
      return v[0] + v[1] + v[2] + v[3] + v[4];
    });
    for (std::size_t i = 1; i < 12; ++i) {
      for (std::size_t j = 1; j < 12; ++j) {
        const double expected
          = in_sub[i - 1, j] + in_sub[i, j - 1] + in_sub[i, j] + in_sub[i, j + 1] + in_sub[i + 1, j];
        CHECK_THAT((out_shifted[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  }
}

} // namespace
#else
TEST_CASE("iai-tiled-strided.submdspan-unavailable-compiles-cleanly", "[iai-tiled-strided]") {
  static_assert(
    !iai::detail::recognized_layout_tiled_strided_mapping<std::layout_right::mapping<std::dextents<std::size_t, 2>>>
  );
  SUCCEED();
}
#endif // LAYOUT_TILED_HAS_SUBMDSPAN
