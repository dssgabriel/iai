// tests/layout_tiled/doc_examples.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
// --8<-- [start:quick_start_mdspan]
#include <mdspan>
// --8<-- [end:quick_start_mdspan]
#endif

// --8<-- [start:quick_start_includes]
#include <cstddef>
#include <vector>

#include <layout_tiled/layout_rtr.hpp>
// --8<-- [end:quick_start_includes]

namespace {

// --8<-- [start:quick_start]
auto tiled_value() -> int {
  using extents = std::dextents<std::size_t, 2>;
  using layout  = layout_tiled::layout_rtr<2, 2>;

  layout::mapping<extents> mapping(extents(4, 4));
  std::vector<int> storage(mapping.required_span_size());
  std::mdspan<int, extents, layout> values(storage.data(), mapping);

  values[2, 1] = 7;
  return storage[mapping(2, 1)];
}
// --8<-- [end:quick_start]

} // namespace

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

#include <iai/md_copy.hpp>
#include <iai/md_map.hpp>
#include <iai/md_reduce.hpp>
#include <iai/stencil.hpp>
#include <iai/tuning.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>

namespace {

// --8<-- [start:tiled_mapping_queries]
auto inspect_tiled_mapping() {
  using Extents = std::dextents<std::size_t, 2>;
  using Layout  = layout_tiled::layout_rtl<2, 4>;

  Layout::mapping<Extents> mapping(Extents(4, 8));
  std::vector<double> storage(mapping.required_span_size(), 0.0);
  std::mdspan view(storage.data(), mapping);

  const auto tile_base = mapping.tile_grid_offset(1, 1); // base offset of tile (1, 1)
  const auto coords    = mapping.tile_and_local_coords(3, 5);
  view[3, 5]           = 42.0;

  return std::tuple{
    mapping.tile_grid_extents(),
    Layout::mapping<Extents>::has_linear_fast_dim(),
    tile_base,
    coords.tile,
    coords.local,
    storage[mapping(3, 5)]
  };
}
// --8<-- [end:tiled_mapping_queries]

// --8<-- [start:layout_orders]
template <class Layout>
auto offsets() {
  using extents = std::extents<std::size_t, 4, 4>;
  typename Layout::template mapping<extents> mapping;
  return std::array{mapping(0, 1), mapping(1, 0), mapping(0, 2), mapping(2, 0)};
}
// --8<-- [end:layout_orders]

// NOLINTBEGIN(cppcoreguidelines-use-enum-class,performance-enum-size)
// --8<-- [start:axes]
enum Axis : std::size_t {
  I,
  J,
  K
};
// --8<-- [end:axes]
// NOLINTEND(cppcoreguidelines-use-enum-class,performance-enum-size)

// --8<-- [start:bindings]
template <class View>
auto matrix_bindings(View c, View a, View b) {
  return std::tuple{iai::out<I, J>(c, 0), iai::in<I, K>(a), iai::in<K, J>(b)};
}
// --8<-- [end:bindings]

// --8<-- [start:md_map]
using Tiled2D = std::mdspan<int, std::extents<std::size_t, 4, 4>, layout_tiled::layout_rtr<2, 2>>;
using Vec4    = std::mdspan<const int, std::extents<std::size_t, 4>>;

void affine_scale_bias(Tiled2D out, Tiled2D in, Vec4 scale, Vec4 bias) {
  iai::md_map(
    iai::out<I, J>(out),
    iai::in<I, J>(in),
    iai::in<J>(scale),
    iai::in<I>(bias),
    [](int x, int s, int b) -> int { return x * s + b; }
  );
}
// --8<-- [end:md_map]

// --8<-- [start:md_copy]
using RowMajor2D = std::mdspan<int, std::extents<std::size_t, 4, 4>>;

void pack_and_transpose(Tiled2D packed, RowMajor2D transposed, RowMajor2D source) {
  iai::md_copy(packed, source);
  iai::md_copy(iai::out<J, I>(transposed), iai::in<I, J>(packed));
}
// --8<-- [end:md_copy]

// --8<-- [start:tutorial_inplace_map]
void add_scaled_inplace(Tiled2D field, Tiled2D delta, int factor) {
  iai::md_map(iai::inout<I, J>(field), iai::in<I, J>(delta), [factor](int current, int d) -> int {
    return current + factor * d;
  });
}
// --8<-- [end:tutorial_inplace_map]

// --8<-- [start:tutorial_pack_gemm]
void pack_multiply_unpack(
  std::mdspan<double, std::dextents<std::size_t, 2>> c_row,
  std::mdspan<const double, std::dextents<std::size_t, 2>> a_row,
  std::mdspan<const double, std::dextents<std::size_t, 2>> b_row
) {
  using Extents = std::dextents<std::size_t, 2>;
  using Layout  = layout_tiled::layout_rtr<8, 8>;

  const Layout::mapping<Extents> map_a(a_row.extents());
  const Layout::mapping<Extents> map_b(b_row.extents());
  const Layout::mapping<Extents> map_c(c_row.extents());

  std::vector<double> buf_a(map_a.required_span_size());
  std::vector<double> buf_b(map_b.required_span_size());
  std::vector<double> buf_c(map_c.required_span_size());

  std::mdspan a_tiled(buf_a.data(), map_a);
  std::mdspan b_tiled(buf_b.data(), map_b);
  std::mdspan c_tiled(buf_c.data(), map_c);

  iai::md_copy(a_tiled, a_row);
  iai::md_copy(b_tiled, b_row);

  iai::md_reduce<K>(
    iai::out<I, J>(c_tiled, 0.0),
    iai::in<I, K>(a_tiled),
    iai::in<K, J>(b_tiled),
    [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; }
  );

  iai::md_copy(c_row, c_tiled);
}
// --8<-- [end:tutorial_pack_gemm]

// --8<-- [start:reduction]
using Matrix = std::mdspan<int, std::extents<std::size_t, 2, 2>, layout_tiled::layout_rtr<2, 2>>;

void multiply(Matrix c, Matrix a, Matrix b) {
  iai::md_reduce<K>(iai::out<I, J>(c, 0), iai::in<I, K>(a), iai::in<K, J>(b), [](auto& acc, int lhs, int rhs) -> void {
    acc += lhs * rhs;
  });
}
// --8<-- [end:reduction]

// --8<-- [start:stencil]
using Grid = std::mdspan<int, std::extents<std::size_t, 4, 4>, layout_tiled::layout_rtr<2, 2>>;

void sum_neighbors(Grid output, Grid input) {
  iai::stencil<I, J>(output, input, iai::cross<2, 1>, [](auto& value, auto points) -> void {
    auto [north, west, center, east, south] = points;
    value                                   = north + west + center + east + south;
  });
}
// --8<-- [end:stencil]

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
// --8<-- [start:submdspan]
using TiledMatrix = std::mdspan<int, std::extents<int, 4, 4>, layout_tiled::layout_rtr<2, 2>>;

auto skip_first_row(TiledMatrix matrix) {
  return std::submdspan(matrix, std::pair{1, 4}, std::full_extent);
}
// --8<-- [end:submdspan]

// --8<-- [start:tutorial_submdspan_stencil]
using LargeTiledGrid = std::mdspan<double, std::extents<std::size_t, 8, 8>, layout_tiled::layout_rtr<4, 4>>;

void stencil_on_subdomain(LargeTiledGrid dst, LargeTiledGrid src) {
  auto dst_sub = std::submdspan(dst, std::pair{1, 7}, std::pair{1, 7});
  auto src_sub = std::submdspan(src, std::pair{1, 7}, std::pair{1, 7});

  iai::stencil<I, J>(dst_sub, src_sub, iai::cross<2, 1>, [](double& out, auto pts) -> void {
    auto [north, west, center, east, south] = pts;
    out                                     = 0.5 * center + 0.125 * (north + west + east + south);
  });
}
// --8<-- [end:tutorial_submdspan_stencil]
#endif

// --8<-- [start:tuning]
namespace tune = iai::tuning;

using Workload = tune::reduction_workload<
  std::array<std::size_t, 3>{32, 32, 32},
  tune::axes<K>,
  tune::operand<double, I, J>,
  tune::operand<double, I, K>,
  tune::operand<double, K, J>>;

constexpr auto cand_8_rtr = tune::storage_candidate{
  std::array<std::size_t, 3>{8, 8, 8},
  std::array{tune::layout_order::rtr, tune::layout_order::rtr, tune::layout_order::rtr}
};
constexpr auto cand_16_rtr = tune::storage_candidate{
  std::array<std::size_t, 3>{16, 16, 16},
  std::array{tune::layout_order::rtr, tune::layout_order::rtr, tune::layout_order::rtr}
};
constexpr auto cand_16_mixed = tune::storage_candidate{
  std::array<std::size_t, 3>{16, 16, 16},
  std::array{tune::layout_order::rtr, tune::layout_order::rtr, tune::layout_order::rtl}
};

constexpr auto config
  = tune::recommend_storage<Workload, tune::storage_candidates<cand_8_rtr, cand_16_rtr, cand_16_mixed>>();
static_assert(config.valid());

template <std::size_t Operand>
using SelectedView
  = std::mdspan<double, decltype(config)::extents_type<Operand>, decltype(config)::layout_type<Operand>>;

void tuned_multiply(SelectedView<0> c, SelectedView<1> a, SelectedView<2> b) {
  iai::md_reduce<K>(
    tune::use<config>(),
    iai::out<I, J>(c, 0.0),
    iai::in<I, K>(a),
    iai::in<K, J>(b),
    [](double& acc, double lhs, double rhs) -> void { acc += lhs * rhs; }
  );
}
// --8<-- [end:tuning]

TEST(DocExamples, TiledMappingQueries) {
  const auto [grid, linear_fast, tile_base, tile_c, local_c, val] = inspect_tiled_mapping();
  EXPECT_EQ(grid, (std::array<std::size_t, 2>{2, 2}));
  EXPECT_TRUE(linear_fast);
  EXPECT_EQ(tile_base, 24U);
  EXPECT_EQ(tile_c, (std::array<std::size_t, 2>{1, 1}));
  EXPECT_EQ(local_c, (std::array<std::size_t, 2>{1, 1}));
  EXPECT_DOUBLE_EQ(val, 42.0);
}

TEST(DocExamples, MdMap) {
  std::array<int, 16> in_buf{};
  std::array<int, 16> out_buf{};
  for (std::size_t i = 0; i < 16; ++i) {
    in_buf[i] = static_cast<int>(i);
  }
  const std::array<int, 4> scale_buf{1, 2, 3, 4};
  const std::array<int, 4> bias_buf{10, 20, 30, 40};
  const Tiled2D in(in_buf.data());
  const Tiled2D out(out_buf.data());
  affine_scale_bias(out, in, Vec4(scale_buf.data()), Vec4(bias_buf.data()));
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_EQ((out[i, j]), (in[i, j]) * scale_buf[j] + bias_buf[i]);
    }
  }
}

TEST(DocExamples, MdCopy) {
  std::array<int, 16> src_buf{};
  std::array<int, 16> packed_buf{};
  std::array<int, 16> trans_buf{};
  for (std::size_t i = 0; i < 16; ++i) {
    src_buf[i] = static_cast<int>(i + 1);
  }
  const RowMajor2D src(src_buf.data());
  const Tiled2D packed(packed_buf.data());
  const RowMajor2D trans(trans_buf.data());
  pack_and_transpose(packed, trans, src);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_EQ((packed[i, j]), (src[i, j]));
      EXPECT_EQ((trans[j, i]), (src[i, j]));
    }
  }
}

TEST(DocExamples, QuickStart) {
  EXPECT_EQ(tiled_value(), 7);
}

TEST(DocExamples, LayoutOrders) {
  EXPECT_EQ((offsets<layout_tiled::layout_rtr<2, 2>>()), (std::array<std::size_t, 4>{1, 2, 4, 8}));
  EXPECT_EQ((offsets<layout_tiled::layout_rtl<2, 2>>()), (std::array<std::size_t, 4>{2, 1, 4, 8}));
  EXPECT_EQ((offsets<layout_tiled::layout_ltr<2, 2>>()), (std::array<std::size_t, 4>{1, 2, 8, 4}));
  EXPECT_EQ((offsets<layout_tiled::layout_ltl<2, 2>>()), (std::array<std::size_t, 4>{2, 1, 8, 4}));
}

TEST(DocExamples, Reduction) {
  std::array a{1, 2, 3, 4};
  std::array b{5, 6, 7, 8};
  std::array<int, 4> c{};
  multiply(Matrix(c.data()), Matrix(a.data()), Matrix(b.data()));
  EXPECT_EQ(c, (std::array{19, 22, 43, 50}));
}

TEST(DocExamples, BindingsAreLazy) {
  std::array a{1, 2, 3, 4};
  std::array b{5, 6, 7, 8};
  std::array c{-1, -1, -1, -1};
  const auto [output, left, right] = matrix_bindings(Matrix(c.data()), Matrix(a.data()), Matrix(b.data()));
  EXPECT_EQ(output.identity(), 0);
  EXPECT_EQ(left.view().data_handle(), a.data());
  EXPECT_EQ(right.view().data_handle(), b.data());
  EXPECT_EQ(c, (std::array{-1, -1, -1, -1}));
}

TEST(DocExamples, TutorialInplaceMap) {
  std::array<int, 16> field_buf{};
  std::array<int, 16> delta_buf{};
  field_buf.fill(10);
  delta_buf.fill(3);
  const Tiled2D field(field_buf.data());
  const Tiled2D delta(delta_buf.data());
  add_scaled_inplace(field, delta, 2);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      EXPECT_EQ((field[i, j]), 16);
    }
  }
}

TEST(DocExamples, TutorialPackGemm) {
  constexpr std::size_t n = 16;
  std::vector<double> a(n * n, 1.0);
  std::vector<double> b(n * n, 2.0);
  std::vector<double> c(n * n, 0.0);
  using Ext = std::dextents<std::size_t, 2>;
  pack_multiply_unpack(
    std::mdspan<double, Ext>(c.data(), n, n),
    std::mdspan<const double, Ext>(a.data(), n, n),
    std::mdspan<const double, Ext>(b.data(), n, n)
  );
  for (const double v : c) {
    EXPECT_DOUBLE_EQ(v, 32.0);
  }
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
TEST(DocExamples, Submdspan) {
  std::array<int, 16> storage{};
  TiledMatrix matrix(storage.data());
  auto rows = skip_first_row(matrix);
  static_assert(std::is_same_v<typename decltype(rows)::layout_type, layout_tiled::layout_tiled_strided<2, 2>>);
  EXPECT_FALSE(rows.mapping().is_strided());
  rows[1, 2] = 7;
  EXPECT_EQ((matrix[2, 2]), 7);
}

TEST(DocExamples, TutorialSubmdspanStencil) {
  std::array<double, 64> src_buf{};
  std::array<double, 64> dst_buf{};
  src_buf.fill(4.0);
  dst_buf.fill(-1.0);
  const LargeTiledGrid src(src_buf.data());
  const LargeTiledGrid dst(dst_buf.data());
  stencil_on_subdomain(dst, src);
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t j = 0; j < 8; ++j) {
      const bool interior = i >= 2 && i <= 5 && j >= 2 && j <= 5;
      EXPECT_DOUBLE_EQ((dst[i, j]), interior ? 4.0 : -1.0);
    }
  }
}
#endif

TEST(DocExamples, TunedReduction) {
  std::vector<double> a(32UL * 32UL, 1.0);
  std::vector<double> b(32UL * 32UL, 2.0);
  std::vector<double> c(32UL * 32UL, 0.0);
  tuned_multiply(SelectedView<0>(c.data()), SelectedView<1>(a.data()), SelectedView<2>(b.data()));
  for (const double v : c) {
    EXPECT_DOUBLE_EQ(v, 64.0);
  }
}

TEST(DocExamples, Stencil) {
  std::array<int, 16> input{};
  input.fill(2);
  std::array<int, 16> output{};
  output.fill(-1);
  Grid result(output.data());
  sum_neighbors(result, Grid(input.data()));
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      const bool boundary = i == 0 || j == 0 || i == 3 || j == 3;
      EXPECT_EQ((result[i, j]), boundary ? -1 : 10) << i << ", " << j;
    }
  }
}

} // namespace
