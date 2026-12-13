// benchmarks/stencil_2d.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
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
#include <string>
#include <string_view>
#include <type_traits>

#include <iai/stencil.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(IAI_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

#include "stencil_microtile.hpp"
#include "utils.hpp"

using namespace std::chrono_literals;
using Type = double;
using Exts = std::dextents<size_t, 2>;

template <>
struct iai::detail::stencil_microtile_policy<2> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 2> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};

namespace {

constexpr size_t TILE_L1 = 64;
constexpr size_t TILE_L2 = 256;

enum class StencilShape {
  Cross,
  Star,
  Box
};

template <StencilShape Shape>
constexpr size_t NEIGHBORS = Shape == StencilShape::Cross  ? 4
                             : Shape == StencilShape::Star ? 16
                                                           : 8;

template <StencilShape Shape>
constexpr size_t HALO = Shape == StencilShape::Star ? 2 : 1;
using FoldLayout      = decltype(benchmark_utils::stencil_microtile_layout<Type, 2>());
using FoldSpan        = std::mdspan<Type, Exts, FoldLayout>;

struct Config {
  std::uint64_t n_ = 512;
  std::string output_;
  std::string_view pattern_   = "cross";
  std::string implementation_ = "all";
};

template <StencilShape Shape, class MdSpanIn, class MdSpanOut>
  requires IsMdSpan2D<MdSpanIn> && IsMdSpan2D<MdSpanOut>
auto naive(MdSpanIn in, MdSpanOut out) -> void {
  assert(in.extent(0) == out.extent(0));
  assert(in.extent(1) == out.extent(1));

  const size_t M = out.extent(0);
  const size_t N = out.extent(1);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = HALO<Shape>; i < M - HALO<Shape>; ++i) {
    for (size_t j = HALO<Shape>; j < N - HALO<Shape>; ++j) {
      Type sum = in[i - 1, j] + in[i + 1, j] + in[i, j - 1] + in[i, j + 1];
      if constexpr (Shape != StencilShape::Cross) {
        sum += in[i - 1, j - 1] + in[i - 1, j + 1] + in[i + 1, j - 1] + in[i + 1, j + 1];
      }
      if constexpr (Shape == StencilShape::Star) {
        sum += in[i - 2, j] + in[i + 2, j] + in[i, j - 2] + in[i, j + 2] + in[i - 2, j - 2] + in[i - 2, j + 2]
               + in[i + 2, j - 2] + in[i + 2, j + 2];
      }
      out[i, j] = in[i, j] + sum / static_cast<Type>(NEIGHBORS<Shape>);
    }
  }
}

template <StencilShape Shape, size_t TM, size_t TN, class MdSpanIn, class MdSpanOut>
  requires IsMdSpan2D<MdSpanIn> && IsMdSpan2D<MdSpanOut> && IsLayoutRight<MdSpanIn> && IsLayoutRight<MdSpanOut>
auto loop_blocked(MdSpanIn in, MdSpanOut out) -> void {
  assert(in.extent(0) == out.extent(0));
  assert(in.extent(1) == out.extent(1));

  const size_t M = out.extent(0);
  const size_t N = out.extent(1);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t x = HALO<Shape>; x < M - HALO<Shape>; x += TM) {
    for (size_t y = HALO<Shape>; y < N - HALO<Shape>; y += TN) {
      const size_t i_end = std::min(x + TM, M - HALO<Shape>);
      const size_t j_end = std::min(y + TN, N - HALO<Shape>);
      for (size_t i = x; i < i_end; ++i) {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t j = y; j < j_end; ++j) {
          Type sum = in[i - 1, j] + in[i + 1, j] + in[i, j - 1] + in[i, j + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[i - 1, j - 1] + in[i - 1, j + 1] + in[i + 1, j - 1] + in[i + 1, j + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[i - 2, j] + in[i + 2, j] + in[i, j - 2] + in[i, j + 2] + in[i - 2, j - 2] + in[i - 2, j + 2]
                   + in[i + 2, j - 2] + in[i + 2, j + 2];
          }
          out[i, j] = in[i, j] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
    }
  }
}

template <StencilShape Shape, size_t TM, size_t TN, class MdSpanIn, class MdSpanOut>
  requires IsMdSpan2D<MdSpanIn> && IsMdSpan2D<MdSpanOut>
auto loop_blocked_tiled(MdSpanIn in, MdSpanOut out) -> void {
  static_assert(std::is_same_v<typename MdSpanIn::layout_type, layout_tiled::layout_rtr<TM, TN>>);
  static_assert(std::is_same_v<typename MdSpanOut::layout_type, layout_tiled::layout_rtr<TM, TN>>);
  assert(in.extent(0) == out.extent(0));
  assert(in.extent(1) == out.extent(1));

  using InTile  = std::mdspan<Type, std::extents<size_t, TM, TN>, std::layout_right>;
  using OutTile = std::mdspan<Type, std::extents<size_t, TM, TN>, std::layout_right>;

  const size_t M = out.extent(0);
  const size_t N = out.extent(1);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t x = 0; x < M; x += TM) {
    for (size_t y = 0; y < N; y += TN) {
      const size_t tx = std::min(TM, M - x);
      const size_t ty = std::min(TN, N - y);

      const size_t gi_begin = std::max(x, HALO<Shape>);
      const size_t gi_end   = std::min(x + tx, M - HALO<Shape>);
      const size_t gj_begin = std::max(y, HALO<Shape>);
      const size_t gj_end   = std::min(y + ty, N - HALO<Shape>);
      if (gi_begin >= gi_end || gj_begin >= gj_end) {
        continue;
      }

      const size_t li_begin = gi_begin - x;
      const size_t li_end   = gi_end - x;
      const size_t lj_begin = gj_begin - y;
      const size_t lj_end   = gj_end - y;

      const auto t_in = InTile(in.accessor().offset(in.data_handle(), in.mapping().tile_offset_outer(x, y)));
      auto t_out      = OutTile(out.accessor().offset(out.data_handle(), out.mapping().tile_offset_outer(x, y)));

      size_t fi_begin = 0;
      size_t fi_end   = 0;
      size_t fj_begin = 0;
      size_t fj_end   = 0;
      if (tx > HALO<Shape> && ty > HALO<Shape>) {
        fi_begin = std::max(li_begin, HALO<Shape>);
        fi_end   = std::min(li_end, tx - HALO<Shape>);
        fj_begin = std::max(lj_begin, HALO<Shape>);
        fj_end   = std::min(lj_end, ty - HALO<Shape>);
      }

      for (size_t i = fi_begin; i < fi_end; ++i) {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t j = fj_begin; j < fj_end; ++j) {
          Type sum = t_in[i - 1, j] + t_in[i + 1, j] + t_in[i, j - 1] + t_in[i, j + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += t_in[i - 1, j - 1] + t_in[i - 1, j + 1] + t_in[i + 1, j - 1] + t_in[i + 1, j + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += t_in[i - 2, j] + t_in[i + 2, j] + t_in[i, j - 2] + t_in[i, j + 2] + t_in[i - 2, j - 2]
                   + t_in[i - 2, j + 2] + t_in[i + 2, j - 2] + t_in[i + 2, j + 2];
          }
          t_out[i, j] = t_in[i, j] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }

      // When the halo consumes the fast box, opposing edge bands overlap.
      // Traverse the valid tile once instead of writing the overlap twice.
      if (fi_begin >= fi_end || fj_begin >= fj_end) {
        for (size_t i = li_begin; i < li_end; ++i) {
          for (size_t j = lj_begin; j < lj_end; ++j) {
            const auto gi = x + i;
            const auto gj = y + j;
            Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
            if constexpr (Shape != StencilShape::Cross) {
              sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
            }
            if constexpr (Shape == StencilShape::Star) {
              sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                     + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
            }
            out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
          }
        }
        continue;
      }

      for (size_t i = li_begin; i < std::min(li_end, fi_begin); ++i) {
        for (size_t j = lj_begin; j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
      for (size_t i = std::max(li_begin, fi_end); i < li_end; ++i) {
        for (size_t j = lj_begin; j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
      for (size_t i = std::max(li_begin, fi_begin); i < std::min(li_end, fi_end); ++i) {
        for (size_t j = lj_begin; j < std::min(lj_end, fj_begin); ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
        for (size_t j = std::max(lj_begin, fj_end); j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
    }
  }
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
template <StencilShape Shape, size_t TM, size_t TN, class MdSpanIn, class MdSpanOut>
  requires IsMdSpan2D<MdSpanIn> && IsMdSpan2D<MdSpanOut>
auto submdspan_tiled(MdSpanIn in, MdSpanOut out) -> void {
  static_assert(std::is_same_v<typename MdSpanIn::layout_type, layout_tiled::layout_rtr<TM, TN>>);
  static_assert(std::is_same_v<typename MdSpanOut::layout_type, layout_tiled::layout_rtr<TM, TN>>);
  assert(in.extent(0) == out.extent(0));
  assert(in.extent(1) == out.extent(1));

  const size_t M = out.extent(0);
  const size_t N = out.extent(1);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t x = 0; x < M; x += TM) {
    for (size_t y = 0; y < N; y += TN) {
      const size_t tx = std::min(TM, M - x);
      const size_t ty = std::min(TN, N - y);

      const size_t gi_begin = std::max(x, HALO<Shape>);
      const size_t gi_end   = std::min(x + tx, M - HALO<Shape>);
      const size_t gj_begin = std::max(y, HALO<Shape>);
      const size_t gj_end   = std::min(y + ty, N - HALO<Shape>);
      if (gi_begin >= gi_end || gj_begin >= gj_end) {
        continue;
      }

      const size_t li_begin = gi_begin - x;
      const size_t li_end   = gi_end - x;
      const size_t lj_begin = gj_begin - y;
      const size_t lj_end   = gj_end - y;

      const auto t_in = std::submdspan(in, std::pair{x, x + tx}, std::pair{y, y + ty});
      auto t_out      = std::submdspan(out, std::pair{x, x + tx}, std::pair{y, y + ty});

      size_t fi_begin = 0;
      size_t fi_end   = 0;
      size_t fj_begin = 0;
      size_t fj_end   = 0;
      if (tx > HALO<Shape> && ty > HALO<Shape>) {
        fi_begin = std::max(li_begin, HALO<Shape>);
        fi_end   = std::min(li_end, tx - HALO<Shape>);
        fj_begin = std::max(lj_begin, HALO<Shape>);
        fj_end   = std::min(lj_end, ty - HALO<Shape>);
      }

      for (size_t i = fi_begin; i < fi_end; ++i) {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t j = fj_begin; j < fj_end; ++j) {
          Type sum = t_in[i - 1, j] + t_in[i + 1, j] + t_in[i, j - 1] + t_in[i, j + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += t_in[i - 1, j - 1] + t_in[i - 1, j + 1] + t_in[i + 1, j - 1] + t_in[i + 1, j + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += t_in[i - 2, j] + t_in[i + 2, j] + t_in[i, j - 2] + t_in[i, j + 2] + t_in[i - 2, j - 2]
                   + t_in[i - 2, j + 2] + t_in[i + 2, j - 2] + t_in[i + 2, j + 2];
          }
          t_out[i, j] = t_in[i, j] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }

      if (fi_begin >= fi_end || fj_begin >= fj_end) {
        for (size_t i = li_begin; i < li_end; ++i) {
          for (size_t j = lj_begin; j < lj_end; ++j) {
            const auto gi = x + i;
            const auto gj = y + j;
            Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
            if constexpr (Shape != StencilShape::Cross) {
              sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
            }
            if constexpr (Shape == StencilShape::Star) {
              sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                     + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
            }
            out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
          }
        }
        continue;
      }

      for (size_t i = li_begin; i < std::min(li_end, fi_begin); ++i) {
        for (size_t j = lj_begin; j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
      for (size_t i = std::max(li_begin, fi_end); i < li_end; ++i) {
        for (size_t j = lj_begin; j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
      for (size_t i = std::max(li_begin, fi_begin); i < std::min(li_end, fi_end); ++i) {
        for (size_t j = lj_begin; j < std::min(lj_end, fj_begin); ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
        for (size_t j = std::max(lj_begin, fj_end); j < lj_end; ++j) {
          const auto gi = x + i;
          const auto gj = y + j;
          Type sum      = in[gi - 1, gj] + in[gi + 1, gj] + in[gi, gj - 1] + in[gi, gj + 1];
          if constexpr (Shape != StencilShape::Cross) {
            sum += in[gi - 1, gj - 1] + in[gi - 1, gj + 1] + in[gi + 1, gj - 1] + in[gi + 1, gj + 1];
          }
          if constexpr (Shape == StencilShape::Star) {
            sum += in[gi - 2, gj] + in[gi + 2, gj] + in[gi, gj - 2] + in[gi, gj + 2] + in[gi - 2, gj - 2]
                   + in[gi - 2, gj + 2] + in[gi + 2, gj - 2] + in[gi + 2, gj + 2];
          }
          out[gi, gj] = in[gi, gj] + sum / static_cast<Type>(NEIGHBORS<Shape>);
        }
      }
    }
  }
}
#endif

template <StencilShape Shape, class MdSpanIn, class MdSpanOut>
auto iai_stencil(MdSpanIn in, MdSpanOut out) -> void {
  enum Axes : size_t {
    I,
    J
  };
  const auto destination = iai::out<I, J>(out);
  const auto source      = iai::in<I, J>(in);
  constexpr auto points  = [] {
    if constexpr (Shape == StencilShape::Cross) {
      return iai::neighborhood<I, J>(
        iai::offsets<iai::offset<0, 0>, iai::offset<-1, 0>, iai::offset<1, 0>, iai::offset<0, -1>, iai::offset<0, 1>>
      );
    } else if constexpr (Shape == StencilShape::Box) {
      return iai::neighborhood<I, J>(iai::offsets<
                                      iai::offset<0, 0>,
                                      iai::offset<-1, 0>,
                                      iai::offset<1, 0>,
                                      iai::offset<0, -1>,
                                      iai::offset<0, 1>,
                                      iai::offset<-1, -1>,
                                      iai::offset<-1, 1>,
                                      iai::offset<1, -1>,
                                      iai::offset<1, 1>>);
    } else {
      return iai::neighborhood<I, J>(iai::offsets<
                                      iai::offset<0, 0>,
                                      iai::offset<-1, 0>,
                                      iai::offset<1, 0>,
                                      iai::offset<0, -1>,
                                      iai::offset<0, 1>,
                                      iai::offset<-1, -1>,
                                      iai::offset<-1, 1>,
                                      iai::offset<1, -1>,
                                      iai::offset<1, 1>,
                                      iai::offset<-2, 0>,
                                      iai::offset<2, 0>,
                                      iai::offset<0, -2>,
                                      iai::offset<0, 2>,
                                      iai::offset<-2, -2>,
                                      iai::offset<-2, 2>,
                                      iai::offset<2, -2>,
                                      iai::offset<2, 2>>);
    }
  }();
  iai::stencil(destination, source, points, [](const std::array<Type, NEIGHBORS<Shape> + 1>& neighbors) -> Type {
    Type sum = neighbors[1] + neighbors[2] + neighbors[3] + neighbors[4];
    if constexpr (Shape != StencilShape::Cross) {
      sum += neighbors[5] + neighbors[6] + neighbors[7] + neighbors[8];
    }
    if constexpr (Shape == StencilShape::Star) {
      sum += neighbors[9] + neighbors[10] + neighbors[11] + neighbors[12] + neighbors[13] + neighbors[14]
             + neighbors[15] + neighbors[16];
    }
    return neighbors[0] + sum / static_cast<Type>(NEIGHBORS<Shape>);
  });
}

template <StencilShape Shape>
auto run_bench(const Config& cfg, std::string_view fold_label) -> int {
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

  auto lr_in       = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto lr_out      = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto mlr_in      = std::mdspan<Type, Exts>(lr_in.get(), cfg.n_, cfg.n_);
  auto mlr_out     = std::mdspan<Type, Exts>(lr_out.get(), cfg.n_, cfg.n_);
  auto lrtr_l1_in  = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto lrtr_l1_out = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto mlrtr_l1_in
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1>>(lrtr_l1_in.get(), cfg.n_, cfg.n_);
  auto mlrtr_l1_out
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1>>(lrtr_l1_out.get(), cfg.n_, cfg.n_);
  auto lrtr_l2_in  = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto lrtr_l2_out = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto mlrtr_l2_in
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(lrtr_l2_in.get(), cfg.n_, cfg.n_);
  auto mlrtr_l2_out
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(lrtr_l2_out.get(), cfg.n_, cfg.n_);

  const auto fold_size = FoldSpan::mapping_type(Exts(cfg.n_, cfg.n_)).required_span_size();
  auto fold_in         = MemorySlice<Type>(fold_size);
  auto fold_out        = MemorySlice<Type>(fold_size);
  auto input_fold      = FoldSpan(fold_in.get(), cfg.n_, cfg.n_);
  auto output_fold     = FoldSpan(fold_out.get(), cfg.n_, cfg.n_);

#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < cfg.n_; ++i) {
    for (size_t j = 0; j < cfg.n_; ++j) {
      const auto value = static_cast<int>((131 * (i % 257) + 17 * (j % 257)) % 257) - 128;
      mlr_in[i, j]     = static_cast<Type>(value) / 128.0;
    }
  }
  benchmark_utils::fill_2d_copy(mlrtr_l1_in, mlr_in);
  benchmark_utils::fill_2d_copy(mlrtr_l2_in, mlr_in);
  benchmark_utils::fill_2d_copy(input_fold, mlr_in);
  benchmark_utils::fill_zeroes(output_fold);
  benchmark_utils::fill_zeroes(mlr_out);
  benchmark_utils::fill_zeroes(mlrtr_l1_out);
  benchmark_utils::fill_zeroes(mlrtr_l2_out);

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  const size_t n_pad  = static_cast<size_t>(cfg.n_) + TILE_L2;
  auto pad_l2_in_mem  = MemorySlice<Type>(n_pad * n_pad);
  auto pad_l2_out_mem = MemorySlice<Type>(n_pad * n_pad);
  auto pad_l2_in
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(pad_l2_in_mem.get(), n_pad, n_pad);
  auto pad_l2_out
    = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(pad_l2_out_mem.get(), n_pad, n_pad);
  benchmark_utils::fill_zeroes(pad_l2_in);
  benchmark_utils::fill_zeroes(pad_l2_out);
  auto sub_l2_in
    = std::submdspan(mlrtr_l2_in, std::pair<size_t, size_t>{0, cfg.n_}, std::pair<size_t, size_t>{0, cfg.n_});
  auto sub_l2_out
    = std::submdspan(mlrtr_l2_out, std::pair<size_t, size_t>{0, cfg.n_}, std::pair<size_t, size_t>{0, cfg.n_});
  auto sub_unaligned_in
    = std::submdspan(pad_l2_in, std::pair<size_t, size_t>{1, cfg.n_ + 1}, std::pair<size_t, size_t>{1, cfg.n_ + 1});
  auto sub_unaligned_out
    = std::submdspan(pad_l2_out, std::pair<size_t, size_t>{1, cfg.n_ + 1}, std::pair<size_t, size_t>{1, cfg.n_ + 1});
  benchmark_utils::fill_2d_copy(sub_unaligned_in, mlr_in);
#endif

#if defined(IAI_BENCH_ENABLE_CHECKS)
  constexpr Type sentinel = -987654.5;
  auto reference_storage  = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto reference          = std::mdspan<Type, Exts>(reference_storage.get(), cfg.n_, cfg.n_);
  std::fill_n(reference.data_handle(), reference.size(), sentinel);
  naive<Shape>(mlr_in, reference);
  int result          = 0;
  const auto run_case = [&](std::string_view label, auto output, auto operation) -> void {
    if (cfg.implementation_ != "all" && cfg.implementation_ != label) {
      return;
    }
    for (size_t i = 0; i < cfg.n_; ++i) {
      for (size_t j = 0; j < cfg.n_; ++j) {
        output[i, j] = sentinel;
      }
    }
    operation();
    for (size_t i = 0; i < cfg.n_; ++i) {
      for (size_t j = 0; j < cfg.n_; ++j) {
        if (output[i, j] != reference[i, j]) {
          std::println(stderr, "error({}): [{},{}] expected {}, got {}", label, i, j, reference[i, j], output[i, j]);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "{}: passed (n={}, points={})", label, cfg.n_, NEIGHBORS<Shape> + 1);
  };
#else
  ankerl::nanobench::Bench bs;
  bs.output(nullptr).timeUnit(1s, "s").relative(true).epochs(11).minEpochTime(50ms).warmup(3);
#if defined(IAI_BENCH_ENABLE_OMP)
  bs.title(std::format("{0}x{0} {1}C {2} P{3}", cfg.n_, omp_get_max_threads(), cfg.pattern_, NEIGHBORS<Shape> + 1));
#else
  bs.title(std::format("{0}x{0} 1C {1} P{2}", cfg.n_, cfg.pattern_, NEIGHBORS<Shape> + 1));
#endif
  const auto run_case = [&](std::string_view label, auto, auto operation) -> void {
    if (cfg.implementation_ == "all" || cfg.implementation_ == label) {
      bs.run(std::string(label), operation);
    }
  };
#endif

  run_case("N-R", mlr_out, [&]() -> void { naive<Shape>(mlr_in, mlr_out); });
  run_case("LB-R-L1", mlr_out, [&]() -> void { loop_blocked<Shape, TILE_L1, TILE_L1>(mlr_in, mlr_out); });
  run_case("LB-R-L2", mlr_out, [&]() -> void { loop_blocked<Shape, TILE_L2, TILE_L2>(mlr_in, mlr_out); });
  run_case("N-RTR-L1", mlrtr_l1_out, [&]() -> void { naive<Shape>(mlrtr_l1_in, mlrtr_l1_out); });
  run_case("N-RTR-L2", mlrtr_l2_out, [&]() -> void { naive<Shape>(mlrtr_l2_in, mlrtr_l2_out); });
  run_case("LB-RTR-L1", mlrtr_l1_out, [&]() -> void {
    loop_blocked_tiled<Shape, TILE_L1, TILE_L1>(mlrtr_l1_in, mlrtr_l1_out);
  });
  run_case("LB-RTR-L2", mlrtr_l2_out, [&]() -> void {
    loop_blocked_tiled<Shape, TILE_L2, TILE_L2>(mlrtr_l2_in, mlrtr_l2_out);
  });
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  run_case("SUB-RTR-L1", mlrtr_l1_out, [&]() -> void {
    submdspan_tiled<Shape, TILE_L1, TILE_L1>(mlrtr_l1_in, mlrtr_l1_out);
  });
  run_case("SUB-RTR-L2", mlrtr_l2_out, [&]() -> void {
    submdspan_tiled<Shape, TILE_L2, TILE_L2>(mlrtr_l2_in, mlrtr_l2_out);
  });
#endif
  run_case("IAI-R", mlr_out, [&]() -> void { iai_stencil<Shape>(mlr_in, mlr_out); });
  run_case("IAI-RTR-L1", mlrtr_l1_out, [&]() -> void { iai_stencil<Shape>(mlrtr_l1_in, mlrtr_l1_out); });
  run_case("IAI-RTR-L2", mlrtr_l2_out, [&]() -> void { iai_stencil<Shape>(mlrtr_l2_in, mlrtr_l2_out); });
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
  if (cfg.output_.empty()) {
    bs.render(ankerl::nanobench::templates::csv(), std::cout);
  } else {
    std::ofstream stream(cfg.output_, std::ios::app | std::ios::binary);
    if (!stream) {
      std::println(stderr, "error: cannot open output file '{}'", cfg.output_);
      return 1;
    }
    bs.render(ankerl::nanobench::templates::csv(), stream);
    if (!stream) {
      std::println(stderr, "error: cannot write output file '{}'", cfg.output_);
      return 1;
    }
  }
  return 0;
#endif
}

} // namespace

auto main(int argc, char* argv[]) -> int {
  const auto fold_label = benchmark_utils::stencil_microtile_label<FoldSpan::mapping_type>();
  constexpr auto help   = "Execute the 2D stencil (center plus the average of its neighbors)\n\n"
                          "Usage: layout_tiled.benchmarks.stencil_2d [OPTIONS]\n\n"
                          "  -n, --size <SIZE>             Matrix size, multiple of 256 [default: 512]\n"
                          "  -p, --pattern NAME         cross, star or box [default: cross]\n"
                          "  -i, --implementation <NAME>   Variant name or all [default: all]\n"
                          "  -o, --output <FILENAME>       Append CSV to file\n"
                          "  -h, --help                    Show this help\n\n"
                          "Variants: N-R, LB-R-L1, LB-R-L2, N-RTR-L1, N-RTR-L2,\n"
                          "          LB-RTR-L1, LB-RTR-L2, SUB-RTR-L1, SUB-RTR-L2,\n"
                          "          IAI-R, IAI-RTR-L1, IAI-RTR-L2, {}, IAI-SUBA-RTR-L2, IAI-SUBU-RTR-L2\n";
  static constexpr std::array<option, 6> long_options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "pattern", .has_arg = required_argument, .flag = nullptr, .val = 'p'},
    {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};
  Config cfg;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:p:i:o:h", long_options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n': {
      const std::string_view argument(optarg);
      const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), cfg.n_);
      if (error != std::errc{} || end != argument.data() + argument.size() || cfg.n_ == 0) {
        std::println(stderr, "error: -{} requires a positive integer (got '{}')", static_cast<char>(opt), argument);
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
  if (optind != argc || cfg.n_ % TILE_L2 != 0 || cfg.n_ > std::numeric_limits<size_t>::max() / sizeof(Type) / cfg.n_) {
    std::println(stderr, "error: size must fit storage and be divisible by 256");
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
