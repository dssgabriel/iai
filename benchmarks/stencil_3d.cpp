// benchmarks/stencil_3d.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <fstream>
#include <iostream>
#include <limits>
#include <print>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include <iai/stencil.hpp>
#include <layout_tiled/detail/macros.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(IAI_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

#include "stencil_microtile.hpp"
#include "utils.hpp"

// Enable YASK-style vector-folded microtiles for small folded layouts (lanes <= 32).
// Large L1/L2 tiles (8^3, 32^3) are unaffected because their lane count exceeds 32.
template <>
struct iai::detail::stencil_microtile_policy<3> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 3> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};

namespace stencil_3d_bench {

using Type = double;
using Exts = std::dextents<size_t, 3>;

constexpr size_t TILE_L1 = 8;
constexpr size_t TILE_L2 = 32;

enum class StencilShape {
  Cross,
  Star,
  Box
};

template <StencilShape Shape>
constexpr size_t NEIGHBORS = Shape == StencilShape::Cross  ? 6
                             : Shape == StencilShape::Star ? 18
                                                           : 26;

template <StencilShape Shape>
constexpr size_t HALO = 1;
using FoldLayout      = decltype(benchmark_utils::stencil_microtile_layout<Type, 3>());
using FoldSpan        = std::mdspan<Type, Exts, FoldLayout>;

enum Axes : size_t {
  I,
  J,
  K
};

struct Config {
  std::uint64_t n_ = 128;
  std::string output_;
  std::string_view pattern_   = "cross";
  std::string implementation_ = "all";
};

template <StencilShape Shape, class Input, class Output>
auto naive(Input input, Output output) -> void {
  const size_t n = output.extent(0);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t i = HALO<Shape>; i < n - HALO<Shape>; ++i) {
    for (size_t j = HALO<Shape>; j < n - HALO<Shape>; ++j) {
      for (size_t k = HALO<Shape>; k < n - HALO<Shape>; ++k) {
        Type sum = input[i - 1, j, k] + input[i + 1, j, k] + input[i, j - 1, k] + input[i, j + 1, k]
                   + input[i, j, k - 1] + input[i, j, k + 1];
        if constexpr (Shape != StencilShape::Cross) {
          sum += input[i - 1, j - 1, k] + input[i - 1, j, k - 1] + input[i - 1, j, k + 1] + input[i - 1, j + 1, k]
                 + input[i, j - 1, k - 1] + input[i, j - 1, k + 1] + input[i, j + 1, k - 1] + input[i, j + 1, k + 1]
                 + input[i + 1, j - 1, k] + input[i + 1, j, k - 1] + input[i + 1, j, k + 1] + input[i + 1, j + 1, k];
        }
        if constexpr (Shape == StencilShape::Box) {
          sum += input[i - 1, j - 1, k - 1] + input[i - 1, j - 1, k + 1] + input[i - 1, j + 1, k - 1]
                 + input[i - 1, j + 1, k + 1] + input[i + 1, j - 1, k - 1] + input[i + 1, j - 1, k + 1]
                 + input[i + 1, j + 1, k - 1] + input[i + 1, j + 1, k + 1];
        }
        output[i, j, k] = input[i, j, k] + sum / static_cast<Type>(NEIGHBORS<Shape>);
      }
    }
  }
}

template <StencilShape Shape, size_t Tile, class Input, class Output>
  requires IsLayoutRight<Input> && IsLayoutRight<Output>
auto loop_blocked(Input input, Output output) -> void {
  const size_t n = output.extent(0);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t x = HALO<Shape>; x < n - HALO<Shape>; x += Tile) {
    for (size_t y = HALO<Shape>; y < n - HALO<Shape>; y += Tile) {
      for (size_t z = HALO<Shape>; z < n - HALO<Shape>; z += Tile) {
        const size_t i_end = std::min(x + Tile, n - HALO<Shape>);
        const size_t j_end = std::min(y + Tile, n - HALO<Shape>);
        const size_t k_end = std::min(z + Tile, n - HALO<Shape>);
        for (size_t i = x; i < i_end; ++i) {
          for (size_t j = y; j < j_end; ++j) {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
            for (size_t k = z; k < k_end; ++k) {
              Type sum = input[i - 1, j, k] + input[i + 1, j, k] + input[i, j - 1, k] + input[i, j + 1, k]
                         + input[i, j, k - 1] + input[i, j, k + 1];
              if constexpr (Shape != StencilShape::Cross) {
                sum += input[i - 1, j - 1, k] + input[i - 1, j, k - 1] + input[i - 1, j, k + 1]
                       + input[i - 1, j + 1, k] + input[i, j - 1, k - 1] + input[i, j - 1, k + 1]
                       + input[i, j + 1, k - 1] + input[i, j + 1, k + 1] + input[i + 1, j - 1, k]
                       + input[i + 1, j, k - 1] + input[i + 1, j, k + 1] + input[i + 1, j + 1, k];
              }
              if constexpr (Shape == StencilShape::Box) {
                sum += input[i - 1, j - 1, k - 1] + input[i - 1, j - 1, k + 1] + input[i - 1, j + 1, k - 1]
                       + input[i - 1, j + 1, k + 1] + input[i + 1, j - 1, k - 1] + input[i + 1, j - 1, k + 1]
                       + input[i + 1, j + 1, k - 1] + input[i + 1, j + 1, k + 1];
              }
              output[i, j, k] = input[i, j, k] + sum / static_cast<Type>(NEIGHBORS<Shape>);
            }
          }
        }
      }
    }
  }
}

template <StencilShape Shape, size_t Tile, class Input, class Output>
  requires std::same_as<typename Input::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
           && std::same_as<typename Output::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
auto loop_blocked_tiled(Input input, Output output) -> void {
  using LocalExtents = std::extents<size_t, Tile, Tile, Tile>;
  using InTile       = std::mdspan<const Type, LocalExtents>;
  using OutTile      = std::mdspan<Type, LocalExtents>;
  const size_t n     = output.extent(0);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t x = 0; x < n; x += Tile) {
    for (size_t y = 0; y < n; y += Tile) {
      for (size_t z = 0; z < n; z += Tile) {
        if (x >= n - HALO<Shape> || y >= n - HALO<Shape> || z >= n - HALO<Shape>) {
          continue;
        }
        const size_t ib = std::max(x, HALO<Shape>) - x;
        const size_t ie = std::min(x + Tile, n - HALO<Shape>) - x;
        const size_t jb = std::max(y, HALO<Shape>) - y;
        const size_t je = std::min(y + Tile, n - HALO<Shape>) - y;
        const size_t kb = std::max(z, HALO<Shape>) - z;
        const size_t ke = std::min(z + Tile, n - HALO<Shape>) - z;
        if (ib >= ie || jb >= je || kb >= ke) {
          continue;
        }
        const auto local_input
          = InTile(input.accessor().offset(input.data_handle(), input.mapping().tile_offset_outer(x, y, z)));
        auto local_output
          = OutTile(output.accessor().offset(output.data_handle(), output.mapping().tile_offset_outer(x, y, z)));
        for (size_t i = ib; i < ie; ++i) {
          for (size_t j = jb; j < je; ++j) {
            for (size_t k = kb; k < ke; ++k) {
              if (i >= HALO<Shape> && i < Tile - HALO<Shape> && j >= HALO<Shape> && j < Tile - HALO<Shape>
                  && k >= HALO<Shape> && k < Tile - HALO<Shape>) {
                Type sum = local_input[i - 1, j, k] + local_input[i + 1, j, k] + local_input[i, j - 1, k]
                           + local_input[i, j + 1, k] + local_input[i, j, k - 1] + local_input[i, j, k + 1];
                if constexpr (Shape != StencilShape::Cross) {
                  sum += local_input[i - 1, j - 1, k] + local_input[i - 1, j, k - 1] + local_input[i - 1, j, k + 1]
                         + local_input[i - 1, j + 1, k] + local_input[i, j - 1, k - 1] + local_input[i, j - 1, k + 1]
                         + local_input[i, j + 1, k - 1] + local_input[i, j + 1, k + 1] + local_input[i + 1, j - 1, k]
                         + local_input[i + 1, j, k - 1] + local_input[i + 1, j, k + 1] + local_input[i + 1, j + 1, k];
                }
                if constexpr (Shape == StencilShape::Box) {
                  sum += local_input[i - 1, j - 1, k - 1] + local_input[i - 1, j - 1, k + 1]
                         + local_input[i - 1, j + 1, k - 1] + local_input[i - 1, j + 1, k + 1]
                         + local_input[i + 1, j - 1, k - 1] + local_input[i + 1, j - 1, k + 1]
                         + local_input[i + 1, j + 1, k - 1] + local_input[i + 1, j + 1, k + 1];
                }
                local_output[i, j, k] = local_input[i, j, k] + sum / static_cast<Type>(NEIGHBORS<Shape>);
              } else {
                const auto gi = x + i;
                const auto gj = y + j;
                const auto gk = z + k;
                Type sum      = input[gi - 1, gj, gk] + input[gi + 1, gj, gk] + input[gi, gj - 1, gk]
                           + input[gi, gj + 1, gk] + input[gi, gj, gk - 1] + input[gi, gj, gk + 1];
                if constexpr (Shape != StencilShape::Cross) {
                  sum += input[gi - 1, gj - 1, gk] + input[gi - 1, gj, gk - 1] + input[gi - 1, gj, gk + 1]
                         + input[gi - 1, gj + 1, gk] + input[gi, gj - 1, gk - 1] + input[gi, gj - 1, gk + 1]
                         + input[gi, gj + 1, gk - 1] + input[gi, gj + 1, gk + 1] + input[gi + 1, gj - 1, gk]
                         + input[gi + 1, gj, gk - 1] + input[gi + 1, gj, gk + 1] + input[gi + 1, gj + 1, gk];
                }
                if constexpr (Shape == StencilShape::Box) {
                  sum += input[gi - 1, gj - 1, gk - 1] + input[gi - 1, gj - 1, gk + 1] + input[gi - 1, gj + 1, gk - 1]
                         + input[gi - 1, gj + 1, gk + 1] + input[gi + 1, gj - 1, gk - 1]
                         + input[gi + 1, gj - 1, gk + 1] + input[gi + 1, gj + 1, gk - 1]
                         + input[gi + 1, gj + 1, gk + 1];
                }
                output[gi, gj, gk] = input[gi, gj, gk] + sum / static_cast<Type>(NEIGHBORS<Shape>);
              }
            }
          }
        }
      }
    }
  }
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
template <StencilShape Shape, size_t Tile, class Input, class Output>
  requires std::same_as<typename Input::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
           && std::same_as<typename Output::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
auto submdspan_tiled(Input input, Output output) -> void {
  const size_t n = output.extent(0);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t x = 0; x < n; x += Tile) {
    for (size_t y = 0; y < n; y += Tile) {
      for (size_t z = 0; z < n; z += Tile) {
        if (x >= n - HALO<Shape> || y >= n - HALO<Shape> || z >= n - HALO<Shape>) {
          continue;
        }
        const size_t ib = std::max(x, HALO<Shape>) - x;
        const size_t ie = std::min(x + Tile, n - HALO<Shape>) - x;
        const size_t jb = std::max(y, HALO<Shape>) - y;
        const size_t je = std::min(y + Tile, n - HALO<Shape>) - y;
        const size_t kb = std::max(z, HALO<Shape>) - z;
        const size_t ke = std::min(z + Tile, n - HALO<Shape>) - z;
        if (ib >= ie || jb >= je || kb >= ke) {
          continue;
        }
        const auto local_input
          = std::submdspan(input, std::pair{x, x + Tile}, std::pair{y, y + Tile}, std::pair{z, z + Tile});
        auto local_output
          = std::submdspan(output, std::pair{x, x + Tile}, std::pair{y, y + Tile}, std::pair{z, z + Tile});
        for (size_t i = ib; i < ie; ++i) {
          for (size_t j = jb; j < je; ++j) {
            for (size_t k = kb; k < ke; ++k) {
              if (i >= HALO<Shape> && i < Tile - HALO<Shape> && j >= HALO<Shape> && j < Tile - HALO<Shape>
                  && k >= HALO<Shape> && k < Tile - HALO<Shape>) {
                Type sum = local_input[i - 1, j, k] + local_input[i + 1, j, k] + local_input[i, j - 1, k]
                           + local_input[i, j + 1, k] + local_input[i, j, k - 1] + local_input[i, j, k + 1];
                if constexpr (Shape != StencilShape::Cross) {
                  sum += local_input[i - 1, j - 1, k] + local_input[i - 1, j, k - 1] + local_input[i - 1, j, k + 1]
                         + local_input[i - 1, j + 1, k] + local_input[i, j - 1, k - 1] + local_input[i, j - 1, k + 1]
                         + local_input[i, j + 1, k - 1] + local_input[i, j + 1, k + 1] + local_input[i + 1, j - 1, k]
                         + local_input[i + 1, j, k - 1] + local_input[i + 1, j, k + 1] + local_input[i + 1, j + 1, k];
                }
                if constexpr (Shape == StencilShape::Box) {
                  sum += local_input[i - 1, j - 1, k - 1] + local_input[i - 1, j - 1, k + 1]
                         + local_input[i - 1, j + 1, k - 1] + local_input[i - 1, j + 1, k + 1]
                         + local_input[i + 1, j - 1, k - 1] + local_input[i + 1, j - 1, k + 1]
                         + local_input[i + 1, j + 1, k - 1] + local_input[i + 1, j + 1, k + 1];
                }
                local_output[i, j, k] = local_input[i, j, k] + sum / static_cast<Type>(NEIGHBORS<Shape>);
              } else {
                const auto gi = x + i;
                const auto gj = y + j;
                const auto gk = z + k;
                Type sum      = input[gi - 1, gj, gk] + input[gi + 1, gj, gk] + input[gi, gj - 1, gk]
                           + input[gi, gj + 1, gk] + input[gi, gj, gk - 1] + input[gi, gj, gk + 1];
                if constexpr (Shape != StencilShape::Cross) {
                  sum += input[gi - 1, gj - 1, gk] + input[gi - 1, gj, gk - 1] + input[gi - 1, gj, gk + 1]
                         + input[gi - 1, gj + 1, gk] + input[gi, gj - 1, gk - 1] + input[gi, gj - 1, gk + 1]
                         + input[gi, gj + 1, gk - 1] + input[gi, gj + 1, gk + 1] + input[gi + 1, gj - 1, gk]
                         + input[gi + 1, gj, gk - 1] + input[gi + 1, gj, gk + 1] + input[gi + 1, gj + 1, gk];
                }
                if constexpr (Shape == StencilShape::Box) {
                  sum += input[gi - 1, gj - 1, gk - 1] + input[gi - 1, gj - 1, gk + 1] + input[gi - 1, gj + 1, gk - 1]
                         + input[gi - 1, gj + 1, gk + 1] + input[gi + 1, gj - 1, gk - 1]
                         + input[gi + 1, gj - 1, gk + 1] + input[gi + 1, gj + 1, gk - 1]
                         + input[gi + 1, gj + 1, gk + 1];
                }
                output[gi, gj, gk] = input[gi, gj, gk] + sum / static_cast<Type>(NEIGHBORS<Shape>);
              }
            }
          }
        }
      }
    }
  }
}
#endif

template <StencilShape Shape, class Input, class Output>
auto iai_stencil(Input input, Output output) -> void {
  const auto destination = iai::out<I, J, K>(output);
  const auto source      = iai::in<I, J, K>(input);
  constexpr auto points  = [] {
    if constexpr (Shape == StencilShape::Cross) {
      return iai::neighborhood<I, J, K>(iai::offsets<
                                         iai::offset<0, 0, 0>,
                                         iai::offset<-1, 0, 0>,
                                         iai::offset<1, 0, 0>,
                                         iai::offset<0, -1, 0>,
                                         iai::offset<0, 1, 0>,
                                         iai::offset<0, 0, -1>,
                                         iai::offset<0, 0, 1>>);
    } else if constexpr (Shape == StencilShape::Star) {
      return iai::neighborhood<I, J, K>(iai::offsets<
                                         iai::offset<0, 0, 0>,
                                         iai::offset<-1, 0, 0>,
                                         iai::offset<1, 0, 0>,
                                         iai::offset<0, -1, 0>,
                                         iai::offset<0, 1, 0>,
                                         iai::offset<0, 0, -1>,
                                         iai::offset<0, 0, 1>,
                                         iai::offset<-1, -1, 0>,
                                         iai::offset<-1, 0, -1>,
                                         iai::offset<-1, 0, 1>,
                                         iai::offset<-1, 1, 0>,
                                         iai::offset<0, -1, -1>,
                                         iai::offset<0, -1, 1>,
                                         iai::offset<0, 1, -1>,
                                         iai::offset<0, 1, 1>,
                                         iai::offset<1, -1, 0>,
                                         iai::offset<1, 0, -1>,
                                         iai::offset<1, 0, 1>,
                                         iai::offset<1, 1, 0>>);
    } else {
      return iai::neighborhood<I, J, K>(iai::offsets<
                                         iai::offset<0, 0, 0>,
                                         iai::offset<-1, 0, 0>,
                                         iai::offset<1, 0, 0>,
                                         iai::offset<0, -1, 0>,
                                         iai::offset<0, 1, 0>,
                                         iai::offset<0, 0, -1>,
                                         iai::offset<0, 0, 1>,
                                         iai::offset<-1, -1, 0>,
                                         iai::offset<-1, 0, -1>,
                                         iai::offset<-1, 0, 1>,
                                         iai::offset<-1, 1, 0>,
                                         iai::offset<0, -1, -1>,
                                         iai::offset<0, -1, 1>,
                                         iai::offset<0, 1, -1>,
                                         iai::offset<0, 1, 1>,
                                         iai::offset<1, -1, 0>,
                                         iai::offset<1, 0, -1>,
                                         iai::offset<1, 0, 1>,
                                         iai::offset<1, 1, 0>,
                                         iai::offset<-1, -1, -1>,
                                         iai::offset<-1, -1, 1>,
                                         iai::offset<-1, 1, -1>,
                                         iai::offset<-1, 1, 1>,
                                         iai::offset<1, -1, -1>,
                                         iai::offset<1, -1, 1>,
                                         iai::offset<1, 1, -1>,
                                         iai::offset<1, 1, 1>>);
    }
  }();
  iai::stencil(destination, source, points, [](const std::array<Type, NEIGHBORS<Shape> + 1>& neighbors) -> Type {
    Type sum = neighbors[1] + neighbors[2] + neighbors[3] + neighbors[4] + neighbors[5] + neighbors[6];
    if constexpr (Shape != StencilShape::Cross) {
      sum += neighbors[7] + neighbors[8] + neighbors[9] + neighbors[10] + neighbors[11] + neighbors[12] + neighbors[13]
             + neighbors[14] + neighbors[15] + neighbors[16] + neighbors[17] + neighbors[18];
    }
    if constexpr (Shape == StencilShape::Box) {
      sum += neighbors[19] + neighbors[20] + neighbors[21] + neighbors[22] + neighbors[23] + neighbors[24]
             + neighbors[25] + neighbors[26];
    }
    return neighbors[0] + sum / static_cast<Type>(NEIGHBORS<Shape>);
  });
}

template <StencilShape Shape>
auto run_bench(const Config& cfg, std::string_view fold_label) -> int {
  using namespace std::chrono_literals;

  const std::array<std::string_view, 15> labels{
    "N-R",
    "LB-R-L1",
    "LB-R-L2",
    "N-RTR-L1",
    "N-RTR-L2",
    "LB-RTR-L1",
    "LB-RTR-L2",
    "SUB-RTR-L1",
    "SUB-RTR-L2",
    "IAI-R",
    "IAI-RTR-L1",
    "IAI-RTR-L2",
    fold_label,
    "IAI-SUBA-RTR-L2",
    "IAI-SUBU-RTR-L2"
  };
  if (cfg.implementation_ != "all" && std::ranges::find(labels, cfg.implementation_) == labels.end()) {
    std::println(stderr, "error: unknown implementation '{}'", cfg.implementation_);
    return 1;
  }

  const auto n      = static_cast<size_t>(cfg.n_);
  const size_t size = n * n * n;

  auto sr_input        = MemorySlice<Type>(size);
  auto sr_output       = MemorySlice<Type>(size);
  auto l1_input        = MemorySlice<Type>(size);
  auto l1_output       = MemorySlice<Type>(size);
  auto l2_input        = MemorySlice<Type>(size);
  auto l2_output       = MemorySlice<Type>(size);
  const auto fold_size = FoldSpan::mapping_type(Exts(n, n, n)).required_span_size();
  auto fold_input      = MemorySlice<Type>(fold_size);
  auto fold_output     = MemorySlice<Type>(fold_size);
  auto input_fold      = FoldSpan(fold_input.get(), n, n, n);
  auto output_fold     = FoldSpan(fold_output.get(), n, n, n);
  auto input           = std::mdspan<Type, Exts>(sr_input.get(), n, n, n);
  auto output          = std::mdspan<Type, Exts>(sr_output.get(), n, n, n);
  auto input_l1
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1, TILE_L1>>(l1_input.get(), n, n, n);
  auto output_l1
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1, TILE_L1>>(l1_output.get(), n, n, n);
  auto input_l2
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2, TILE_L2>>(l2_input.get(), n, n, n);
  auto output_l2
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2, TILE_L2>>(l2_output.get(), n, n, n);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t k = 0; k < n; ++k) {
        const std::uint64_t hash = (static_cast<std::uint64_t>(i) * UINT64_C(1315423911))
                                   ^ (static_cast<std::uint64_t>(j) * UINT64_C(2654435761))
                                   ^ (static_cast<std::uint64_t>(k) * UINT64_C(2246822519));
        input[i, j, k] = static_cast<Type>(static_cast<int>(hash % 4097) - 2048) / 1024.0;
      }
    }
  }
  benchmark_utils::fill_3d_copy(input_l1, input);
  benchmark_utils::fill_3d_copy(input_l2, input);
  benchmark_utils::fill_3d_copy(input_fold, input);
  benchmark_utils::fill_zeroes(output);
  benchmark_utils::fill_zeroes(output_l1);
  benchmark_utils::fill_zeroes(output_l2);
  benchmark_utils::fill_zeroes(output_fold);

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  const size_t n_pad  = n + TILE_L2;
  auto pad_l2_in_mem  = MemorySlice<Type>(n_pad * n_pad * n_pad);
  auto pad_l2_out_mem = MemorySlice<Type>(n_pad * n_pad * n_pad);
  auto pad_l2_in      = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2, TILE_L2>>(
    pad_l2_in_mem.get(),
    n_pad,
    n_pad,
    n_pad
  );
  auto pad_l2_out = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2, TILE_L2>>(
    pad_l2_out_mem.get(),
    n_pad,
    n_pad,
    n_pad
  );
  benchmark_utils::fill_zeroes(pad_l2_in);
  benchmark_utils::fill_zeroes(pad_l2_out);
  auto sub_l2_in = std::submdspan(
    input_l2,
    std::pair<size_t, size_t>{0, n},
    std::pair<size_t, size_t>{0, n},
    std::pair<size_t, size_t>{0, n}
  );
  auto sub_l2_out = std::submdspan(
    output_l2,
    std::pair<size_t, size_t>{0, n},
    std::pair<size_t, size_t>{0, n},
    std::pair<size_t, size_t>{0, n}
  );
  auto sub_unaligned_in = std::submdspan(
    pad_l2_in,
    std::pair<size_t, size_t>{1, n + 1},
    std::pair<size_t, size_t>{1, n + 1},
    std::pair<size_t, size_t>{1, n + 1}
  );
  auto sub_unaligned_out = std::submdspan(
    pad_l2_out,
    std::pair<size_t, size_t>{1, n + 1},
    std::pair<size_t, size_t>{1, n + 1},
    std::pair<size_t, size_t>{1, n + 1}
  );
  benchmark_utils::fill_3d_copy(sub_unaligned_in, input);
#endif

#if defined(IAI_BENCH_ENABLE_CHECKS)
  constexpr Type sentinel = -987654.5;
  auto reference_storage  = MemorySlice<Type>(size);
  auto* reference         = reference_storage.get();
  std::fill_n(reference, size, sentinel);
  const auto* samples = sr_input.get();
  const auto plane    = n * n;
  for (size_t i = HALO<Shape>; i < n - HALO<Shape>; ++i) {
    for (size_t j = HALO<Shape>; j < n - HALO<Shape>; ++j) {
      for (size_t k = HALO<Shape>; k < n - HALO<Shape>; ++k) {
        const auto center = (i * n + j) * n + k;
        long double sum   = static_cast<long double>(samples[center - plane]) + samples[center + plane]
                          + samples[center - n] + samples[center + n] + samples[center - 1] + samples[center + 1];
        if constexpr (Shape != StencilShape::Cross) {
          sum += samples[center - plane - n] + samples[center - plane - 1] + samples[center - plane + 1]
                 + samples[center - plane + n] + samples[center - n - 1] + samples[center - n + 1]
                 + samples[center + n - 1] + samples[center + n + 1] + samples[center + plane - n]
                 + samples[center + plane - 1] + samples[center + plane + 1] + samples[center + plane + n];
        }
        if constexpr (Shape == StencilShape::Box) {
          sum += samples[center - plane - n - 1] + samples[center - plane - n + 1] + samples[center - plane + n - 1]
                 + samples[center - plane + n + 1] + samples[center + plane - n - 1] + samples[center + plane - n + 1]
                 + samples[center + plane + n - 1] + samples[center + plane + n + 1];
        }
        reference[center] = static_cast<Type>(samples[center] + sum / static_cast<long double>(NEIGHBORS<Shape>));
      }
    }
  }
  int result          = 0;
  const auto run_case = [&](std::string_view label, auto view, auto operation) -> void {
    if (cfg.implementation_ != "all" && cfg.implementation_ != label) {
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
          view[i, j, k] = sentinel;
        }
      }
    }
    operation();
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
          const auto expected = reference[(i * n + j) * n + k];
          const auto actual   = view[i, j, k];
          const bool boundary = i < HALO<Shape> || i >= n - HALO<Shape> || j < HALO<Shape> || j >= n - HALO<Shape>
                                || k < HALO<Shape> || k >= n - HALO<Shape>;
          const auto tolerance = boundary ? 0.0
                                          : 64.0 * std::numeric_limits<Type>::epsilon() * (NEIGHBORS<Shape> + 1)
                                              * std::max(1.0, std::abs(expected));
          if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
            std::println(
              stderr,
              "error({}): [{},{},{}] expected {:.17g}, got {:.17g}",
              label,
              i,
              j,
              k,
              expected,
              actual
            );
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "{}: passed (n={}, points={})", label, n, NEIGHBORS<Shape> + 1);
  };
#else
  const std::uint64_t side                 = n - 2 * HALO<Shape>;
  const std::uint64_t updates              = side * side * side;
  constexpr std::uint64_t flops_per_update = NEIGHBORS<Shape> + 1;
  ankerl::nanobench::Bench bench;
  bench.output(nullptr).timeUnit(1s, "s").epochs(11).minEpochTime(50ms).warmup(3);
#if defined(IAI_BENCH_ENABLE_OMP)
  const auto threads = omp_get_max_threads();
#else
  constexpr int threads = 1;
#endif
  bench.title(std::format("{0}x{0}x{0} {1}C {2} P{3}", n, threads, cfg.pattern_, NEIGHBORS<Shape> + 1));
  const auto run_case = [&](std::string_view label, auto, auto operation) -> void {
    if (cfg.implementation_ == "all" || cfg.implementation_ == label) {
      bench.run(std::string(label), operation);
    }
  };
#endif

  run_case("N-R", output, [&]() -> void { naive<Shape>(input, output); });
  run_case("LB-R-L1", output, [&]() -> void { loop_blocked<Shape, TILE_L1>(input, output); });
  run_case("LB-R-L2", output, [&]() -> void { loop_blocked<Shape, TILE_L2>(input, output); });
  run_case("N-RTR-L1", output_l1, [&]() -> void { naive<Shape>(input_l1, output_l1); });
  run_case("N-RTR-L2", output_l2, [&]() -> void { naive<Shape>(input_l2, output_l2); });
  run_case("LB-RTR-L1", output_l1, [&]() -> void { loop_blocked_tiled<Shape, TILE_L1>(input_l1, output_l1); });
  run_case("LB-RTR-L2", output_l2, [&]() -> void { loop_blocked_tiled<Shape, TILE_L2>(input_l2, output_l2); });
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  run_case("SUB-RTR-L1", output_l1, [&]() -> void { submdspan_tiled<Shape, TILE_L1>(input_l1, output_l1); });
  run_case("SUB-RTR-L2", output_l2, [&]() -> void { submdspan_tiled<Shape, TILE_L2>(input_l2, output_l2); });
#endif
  run_case("IAI-R", output, [&]() -> void { iai_stencil<Shape>(input, output); });
  run_case("IAI-RTR-L1", output_l1, [&]() -> void { iai_stencil<Shape>(input_l1, output_l1); });
  run_case("IAI-RTR-L2", output_l2, [&]() -> void { iai_stencil<Shape>(input_l2, output_l2); });
  run_case(fold_label, output_fold, [&]() -> void { iai_stencil<Shape>(input_fold, output_fold); });
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  run_case("IAI-SUBA-RTR-L2", sub_l2_out, [&]() -> void { iai_stencil<Shape>(sub_l2_in, sub_l2_out); });
  run_case("IAI-SUBU-RTR-L2", sub_unaligned_out, [&]() -> void {
    iai_stencil<Shape>(sub_unaligned_in, sub_unaligned_out);
  });
#endif

#if defined(IAI_BENCH_ENABLE_CHECKS)
  return result;
#else
  std::ofstream file;
  std::ostream* stream = &std::cout;
  if (!cfg.output_.empty()) {
    file.open(cfg.output_, std::ios::app | std::ios::binary);
    if (!file) {
      std::println(stderr, "error: cannot open '{}'", cfg.output_);
      return 1;
    }
    stream = &file;
  }
  std::ostringstream rendered;
  bench.render(ankerl::nanobench::templates::csv(), rendered);
  std::istringstream lines(rendered.str());
  std::string line;
  std::getline(lines, line);
  *stream << line << ",points,updates,flops_per_update,GLUP/s,GFLOP/s\n";
  for (const auto& measurement : bench.results()) {
    std::getline(lines, line);
    const auto elapsed = measurement.median(ankerl::nanobench::Result::Measure::elapsed);
    *stream << line << ',' << NEIGHBORS<Shape> + 1 << ',' << updates << ',' << flops_per_update << ','
            << static_cast<double>(updates) / elapsed / 1e9 << ','
            << static_cast<double>(updates) * flops_per_update / elapsed / 1e9 << '\n';
  }
  return *stream ? 0 : 1;
#endif
}

} // namespace stencil_3d_bench

auto main(int argc, char* argv[]) -> int {
  using namespace stencil_3d_bench;

  const auto fold_label = benchmark_utils::stencil_microtile_label<FoldSpan::mapping_type>();
  constexpr auto help   = "Execute the 3D stencil (center plus the average of its neighbors)\n\n"
                          "  -n, --size N               Cubic extent, multiple of 32 [default: 128]\n"
                          "  -p, --pattern NAME         cross, star or box [default: cross]\n"
                          "  -i, --implementation NAME  Variant name or all [default: all]\n"
                          "  -o, --output FILE          Append CSV to file\n"
                          "  -h, --help                 Show help\n\n"
                          "Variants: N-R, LB-R-L1, LB-R-L2, N-RTR-L1, N-RTR-L2,\n"
                          "          LB-RTR-L1, LB-RTR-L2, SUB-RTR-L1, SUB-RTR-L2,\n"
                          "          IAI-R, IAI-RTR-L1, IAI-RTR-L2, {},\n"
                          "          IAI-SUBA-RTR-L2, IAI-SUBU-RTR-L2\n";
  static constexpr std::array<option, 6> options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "pattern", .has_arg = required_argument, .flag = nullptr, .val = 'p'},
    {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};
  Config cfg;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:p:i:o:h", options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n': {
      const std::string_view argument(optarg);
      const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), cfg.n_);
      if (error != std::errc{} || end != argument.data() + argument.size() || cfg.n_ == 0) {
        std::println(stderr, "error: -{} requires a positive integer", static_cast<char>(opt));
        return 1;
      }
      break;
    }
    case 'p':
      cfg.pattern_ = optarg;
      break;
    case 'i':
      cfg.implementation_ = optarg;
      break;
    case 'o':
      cfg.output_ = optarg;
      break;
    case 'h':
      std::print(help, fold_label);
      return 0;
    default:
      std::print(stderr, help, fold_label);
      return 1;
    }
  }
  if (optind != argc || cfg.n_ % TILE_L2 != 0
      || cfg.n_ > std::numeric_limits<size_t>::max() / sizeof(Type) / cfg.n_ / cfg.n_
      || cfg.n_ > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
    std::println(stderr, "error: require representable size divisible by 32");
    return 1;
  }
  if (cfg.pattern_ == "cross") {
    return run_bench<StencilShape::Cross>(cfg, fold_label);
  }
  if (cfg.pattern_ == "star") {
    return run_bench<StencilShape::Star>(cfg, fold_label);
  }
  if (cfg.pattern_ == "box") {
    return run_bench<StencilShape::Box>(cfg, fold_label);
  }
  std::println(stderr, "error: unknown pattern '{}'", cfg.pattern_);
  return 1;
}
