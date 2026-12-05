// tests/layout_tiled/doc_examples.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

// --8<-- [start:quick_start]
#include <cstddef>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <vector>

#include <layout_tiled/layout_rtr.hpp>

namespace {

auto tiled_value() -> int {
  using extents = std::dextents<std::size_t, 2>;
  using layout  = layout_tiled::layout_rtr<2, 2>;

  layout::mapping<extents> mapping(extents(4, 4));
  std::vector<int> storage(mapping.required_span_size());
  std::mdspan<int, extents, layout> values(storage.data(), mapping);

  values[2, 1] = 7;
  return storage[mapping(2, 1)];
}

} // namespace
// --8<-- [end:quick_start]

#include <array>

#include <iai/md_reduce.hpp>
#include <iai/stencil.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>

namespace {

// --8<-- [start:layout_orders]
template <class Layout>
auto offsets() {
  using extents = std::extents<std::size_t, 4, 4>;
  typename Layout::template mapping<extents> mapping;
  return std::array{mapping(0, 1), mapping(1, 0), mapping(0, 2), mapping(2, 0)};
}
// --8<-- [end:layout_orders]

// --8<-- [start:reduction]
constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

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
