// tests/layout_tiled/iai_tiled_strided.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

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

auto make_strided_slice(std::size_t first, std::size_t last, std::size_t stride) {
  return std::range_slice<std::size_t, std::size_t, std::size_t>{first, last, stride};
}

template <class Layout3D>
void check_fixed_plane_gemm(std::size_t fixed_axis, std::size_t slice_index) {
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

  auto run = [&](auto a2, auto b2, auto c2) -> void {
    static_assert(iai::detail::recognized_layout_tiled_strided_mdspan<decltype(a2)>);
    EXPECT_TRUE(a2.mapping().is_tile_aligned());

    auto out_bind = iai::out<I, J>(c2, 1.5);
    auto a_bind   = iai::in<I, K>(a2);
    auto b_bind   = iai::in<K, J>(b2);
    EXPECT_EQ(
      (
        iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(out_bind, std::tuple{a_bind, b_bind})
      ),
      iai::detail::strided_tiled_reduce_path::tiled_aligned
    );

    iai::md_reduce<K>(out_bind, a_bind, b_bind, [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; });

    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double expected = 1.5;
        for (std::size_t k = 0; k < n; ++k) {
          expected += a2[i, k] * b2[k, j];
        }
        EXPECT_DOUBLE_EQ((c2[i, j]), expected);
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

TEST(iai_tiled_strided, traits_and_tier1_reduce_paths) {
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

TEST(iai_tiled_strided, tier1_strided_and_aligned_subdomain_reduce) {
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
    EXPECT_TRUE(a_sub.mapping().is_strided() && b_sub.mapping().is_strided() && c_sub.mapping().is_strided());
    EXPECT_EQ(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::inout<I, J>(c_sub),
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      )),
      iai::detail::strided_tiled_reduce_path::affine_strided
    );

    iai::md_reduce<K>(
      iai::inout<I, J>(c_sub),
      iai::in<I, K>(a_sub),
      iai::in<K, J>(b_sub),
      [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        double expected = 2.0;
        for (std::size_t k = 0; k < 4; ++k) {
          expected += a[4 + i, k] * b[k, 8 + j];
        }
        EXPECT_DOUBLE_EQ((c[4 + i, 8 + j]), expected);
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

    EXPECT_EQ(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::out<I, J>(out_view, 0.0),
        std::tuple{iai::in<I, K>(a_sub), iai::in<K, J>(b_sub)}
      )),
      iai::detail::strided_tiled_reduce_path::tiled_aligned
    );

    iai::md_reduce<K>(
      iai::out<I, J>(out_view, 0.0),
      iai::in<I, K>(a_sub),
      iai::in<K, J>(b_sub),
      [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        double expected = 0.0;
        for (std::size_t k = 0; k < 12; ++k) {
          expected += a[4 + i, 4 + k] * b[4 + k, j];
        }
        EXPECT_DOUBLE_EQ((out_view[i, j]), expected);
      }
    }
  }

  // Fallback: non-unit slice_stride > 1 with tile_jump > 0
  {
    const auto a_step = std::submdspan(a, make_strided_slice(0, 16, 2), make_strided_slice(0, 16, 2));
    const auto b_step = std::submdspan(b, make_strided_slice(0, 16, 2), make_strided_slice(0, 16, 2));
    std::vector<double> out_buf(64, -5.0);
    const std::mdspan<double, ext2, layout2> out_view(out_buf.data(), map2(ext2(8, 8)));
    EXPECT_FALSE(a_step.mapping().is_contiguous_tiled());
    EXPECT_EQ(
      (iai::detail::inspect_strided_tiled_reduce_path<iai::detail::axis_list<K>>(
        iai::out<I, J>(out_view, 0.0),
        std::tuple{iai::in<I, K>(a_step), iai::in<K, J>(b_step)}
      )),
      iai::detail::strided_tiled_reduce_path::direct_fallback
    );

    iai::md_reduce<K>(
      iai::out<I, J>(out_view, 0.0),
      iai::in<I, K>(a_step),
      iai::in<K, J>(b_step),
      [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; }
    );
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        double expected = 0.0;
        for (std::size_t k = 0; k < 8; ++k) {
          expected += a[2 * i, 2 * k] * b[2 * k, 2 * j];
        }
        EXPECT_DOUBLE_EQ((out_view[i, j]), expected);
      }
    }
  }
}

TEST(iai_tiled_strided, tier1_stencil_strided_and_fixed_planes) {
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

  const auto check_2d_stencil = [&](auto out_view, auto in_view, const auto& nb) -> void {
    const auto rows = out_view.extent(0);
    const auto cols = out_view.extent(1);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        out_view[i, j] = -7.0;
      }
    }
    iai::stencil<0, 1>(out_view, in_view, nb, [](double& dst, auto v) -> void {
      dst = v[0] + 2.0 * v[1] + 3.0 * v[2] + 4.0 * v[3] + 5.0 * v[4];
    });
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        if (i == 0 || i + 1 == rows || j == 0 || j + 1 == cols) {
          EXPECT_DOUBLE_EQ((out_view[i, j]), -7.0);
        } else {
          const double expected = in_view[i - 1, j] + 2.0 * in_view[i, j - 1] + 3.0 * in_view[i, j]
                                  + 4.0 * in_view[i, j + 1] + 5.0 * in_view[i + 1, j];
          EXPECT_DOUBLE_EQ((out_view[i, j]), expected);
        }
      }
    }
  };

  // Tier 1B: fixed-i plane (dense inner) & fixed-k plane (strided inner), static & dynamic
  const auto in_plane_i  = std::submdspan(in3, std::size_t{2}, std::full_extent, std::full_extent);
  const auto out_plane_i = std::submdspan(out3, std::size_t{2}, std::full_extent, std::full_extent);
  EXPECT_TRUE(in_plane_i.mapping().is_tile_aligned());
  check_2d_stencil(out_plane_i, in_plane_i, star_2d);
  check_2d_stencil(out_plane_i, in_plane_i, dyn_star_2d);

  const auto in_plane_k  = std::submdspan(in3, std::full_extent, std::full_extent, std::size_t{3});
  const auto out_plane_k = std::submdspan(out3, std::full_extent, std::full_extent, std::size_t{3});
  EXPECT_TRUE(in_plane_k.mapping().is_tile_aligned());
  check_2d_stencil(out_plane_k, in_plane_k, star_2d);

  // Tier 1A: single-tile strided subview (is_strided() == true)
  const auto in_single
    = std::submdspan(in_plane_i, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{4, 8});
  const auto out_single = std::submdspan(
    out_plane_i,
    std::pair<std::size_t, std::size_t>{4, 8},
    std::pair<std::size_t, std::size_t>{4, 8}
  );
  EXPECT_TRUE(in_single.mapping().is_strided() && out_single.mapping().is_strided());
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
  EXPECT_FALSE(in_step.mapping().is_contiguous_tiled());
  check_2d_stencil(out_step, in_step, star_2d);
}

} // namespace
#else
TEST(iai_tiled_strided, submdspan_unavailable_compiles_cleanly) {
  static_assert(
    !iai::detail::recognized_layout_tiled_strided_mapping<std::layout_right::mapping<std::dextents<std::size_t, 2>>>
  );
  SUCCEED();
}
#endif // LAYOUT_TILED_HAS_SUBMDSPAN
