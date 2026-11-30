// benchmarks/stencil_3d.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <fstream>
#include <iostream>
#include <limits>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/core.h>
#include <iai/stencil.hpp>
#include <layout_tiled/detail/macros.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

#include "utils.hpp"

using namespace std::chrono_literals;
using Type = double;
using Exts = std::dextents<size_t, 3>;

namespace {

constexpr size_t TILE_L1 = 8;
constexpr size_t TILE_L2 = 32;

constexpr size_t I = 0;
constexpr size_t J = 1;
constexpr size_t K = 2;

struct Config {
  std::uint64_t n_ = 128;
  std::uint64_t d_ = 1;
  unsigned radius_ = 8;
  std::string output_;
  std::string implementation_ = "all";
  std::string pattern_        = "star";
};

enum class StencilKind : std::uint8_t {
  Star,
  Box,
  Asymmetric,
  Nonlinear
};

constexpr std::array<std::array<std::ptrdiff_t, 3>, 13> asymmetric_offsets{
  {{0, 0, 0},
   {-1, 0, 0},
   {1, 0, 0},
   {0, -1, 0},
   {0, 1, 0},
   {0, 0, -1},
   {0, 0, 1},
   {-1, -1, 0},
   {-1, 0, -1},
   {0, -1, -1},
   {-1, -1, -1},
   {-1, 1, 0},
   {1, 0, 1}}
};

template <size_t Radius, StencilKind Kind>
consteval auto compute_point_count() -> size_t {
  if constexpr (Kind == StencilKind::Box) {
    return 27;
  } else if constexpr (Kind == StencilKind::Asymmetric) {
    return 13;
  } else {
    return 1 + 6 * Radius;
  }
}

template <size_t Radius, StencilKind Kind>
inline constexpr size_t point_count
  = compute_point_count<Radius, Kind>(); // NOLINT(google-readability-casting,modernize-avoid-c-style-cast)

// Stars: center, then -I,+I,-J,+J,-K,+K at each distance. Boxes: lexicographic.
template <StencilKind Kind>
constexpr auto displacement(size_t point) -> std::array<std::ptrdiff_t, 3> {
  if constexpr (Kind == StencilKind::Box) {
    return {
      static_cast<std::ptrdiff_t>(point / 9) - 1,
      static_cast<std::ptrdiff_t>((point / 3) % 3) - 1,
      static_cast<std::ptrdiff_t>(point % 3) - 1
    };
  } else if constexpr (Kind == StencilKind::Asymmetric) {
    return asymmetric_offsets[point];
  } else {
    std::array<std::ptrdiff_t, 3> result{};
    if (point != 0) {
      const auto direction  = (point - 1) % 6;
      const auto distance   = static_cast<std::ptrdiff_t>((point - 1) / 6 + 1);
      result[direction / 2] = direction % 2 == 0 ? -distance : distance;
    }
    return result;
  }
}

template <size_t Radius, StencilKind Kind>
constexpr auto coefficient(size_t point) -> Type {
  if constexpr (Kind == StencilKind::Box || Kind == StencilKind::Asymmetric) {
    return static_cast<Type>(point % 7 + 1) / 8.0;
  } else if constexpr (Radius == 1) {
    return 1.0;
  } else {
    if (point == 0) {
      return 1.25;
    }
    const auto distance = (point - 1) / 6 + 1;
    return (distance % 2 == 0 ? -1.0 : 1.0) / static_cast<Type>(distance + 1);
  }
}

template <size_t Radius, StencilKind Kind, class Reader, size_t... Points>
IAI_ALWAYS_INLINE auto evaluate(const Reader& read, std::index_sequence<Points...>) -> Type {
  if constexpr (Kind == StencilKind::Nonlinear) {
    const Type first = read.template operator()<0>();
    Type result      = first * first;
    (
      [&]() -> void {
        const Type value = read.template operator()<Points + 1>();
        result += value * value;
      }(),
      ...
    );
    return result;
  } else if constexpr (Radius == 1 && Kind == StencilKind::Star) {
    Type result = read.template operator()<0>();
    ((result += read.template operator()<Points + 1>()), ...);
    return result;
  } else {
    Type result = coefficient<Radius, Kind>(0) * read.template operator()<0>();
    ((result += coefficient<Radius, Kind>(Points + 1) * read.template operator()<Points + 1>()), ...);
    return result;
  }
}

template <size_t Radius, StencilKind Kind, class View>
IAI_ALWAYS_INLINE auto at_point(View input, size_t i, size_t j, size_t k, size_t spacing) -> Type {
  return evaluate<Radius, Kind>(
    [&]<size_t Point>() -> Type {
      constexpr auto offset = displacement<Kind>(Point);
      const auto step       = static_cast<std::ptrdiff_t>(spacing);
      return input
        [static_cast<size_t>(static_cast<std::ptrdiff_t>(i) + step * offset[0]),
         static_cast<size_t>(static_cast<std::ptrdiff_t>(j) + step * offset[1]),
         static_cast<size_t>(static_cast<std::ptrdiff_t>(k) + step * offset[2])];
    },
    std::make_index_sequence<point_count<Radius, Kind> - 1>{}
  );
}

template <size_t Radius, StencilKind Kind, class Input, class Output>
auto naive(Input input, Output output, size_t spacing) -> void {
  const size_t n    = output.extent(0);
  const size_t halo = Radius * spacing;
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t i = halo; i < n - halo; ++i) {
    for (size_t j = halo; j < n - halo; ++j) {
      for (size_t k = halo; k < n - halo; ++k) {
        output[i, j, k] = at_point<Radius, Kind>(input, i, j, k, spacing);
      }
    }
  }
}

template <size_t Radius, StencilKind Kind, size_t Tile, class Input, class Output>
  requires IsLayoutRight<Input> && IsLayoutRight<Output>
auto loop_blocked(Input input, Output output, size_t spacing) -> void {
  const size_t n    = output.extent(0);
  const size_t halo = Radius * spacing;
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t x = halo; x < n - halo; x += Tile) {
    for (size_t y = halo; y < n - halo; y += Tile) {
      for (size_t z = halo; z < n - halo; z += Tile) {
        const size_t i_end = std::min(x + Tile, n - halo);
        const size_t j_end = std::min(y + Tile, n - halo);
        const size_t k_end = std::min(z + Tile, n - halo);
        for (size_t i = x; i < i_end; ++i) {
          for (size_t j = y; j < j_end; ++j) {
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
            for (size_t k = z; k < k_end; ++k) {
              output[i, j, k] = at_point<Radius, Kind>(input, i, j, k, spacing);
            }
          }
        }
      }
    }
  }
}

template <size_t Radius, StencilKind Kind, size_t Tile, class Input, class Output>
  requires std::same_as<typename Input::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
           && std::same_as<typename Output::layout_type, layout_tiled::layout_rtr<Tile, Tile, Tile>>
auto loop_blocked_tiled(Input input, Output output, size_t spacing) -> void {
  using LocalExtents = std::extents<size_t, Tile, Tile, Tile>;
  using InTile       = std::mdspan<const Type, LocalExtents>;
  using OutTile      = std::mdspan<Type, LocalExtents>;
  const size_t n     = output.extent(0);
  const size_t halo  = Radius * spacing;
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t x = 0; x < n; x += Tile) {
    for (size_t y = 0; y < n; y += Tile) {
      for (size_t z = 0; z < n; z += Tile) {
        if (x >= n - halo || y >= n - halo || z >= n - halo) {
          continue;
        }
        const size_t ib = std::max(x, halo) - x;
        const size_t ie = std::min(x + Tile, n - halo) - x;
        const size_t jb = std::max(y, halo) - y;
        const size_t je = std::min(y + Tile, n - halo) - y;
        const size_t kb = std::max(z, halo) - z;
        const size_t ke = std::min(z + Tile, n - halo) - z;
        if (ib >= ie || jb >= je || kb >= ke) {
          continue;
        }
        const auto local_input
          = InTile(input.accessor().offset(input.data_handle(), input.mapping().tile_offset_outer(x, y, z)));
        auto local_output
          = OutTile(output.accessor().offset(output.data_handle(), output.mapping().tile_offset_outer(x, y, z)));
        const bool has_fast_box = halo < Tile && halo < Tile - halo;
        for (size_t i = ib; i < ie; ++i) {
          for (size_t j = jb; j < je; ++j) {
            for (size_t k = kb; k < ke; ++k) {
              if (has_fast_box && i >= halo && i < Tile - halo && j >= halo && j < Tile - halo && k >= halo
                  && k < Tile - halo) {
                local_output[i, j, k] = at_point<Radius, Kind>(local_input, i, j, k, spacing);
              } else {
                output[x + i, y + j, z + k] = at_point<Radius, Kind>(input, x + i, y + j, z + k, spacing);
              }
            }
          }
        }
      }
    }
  }
}

template <size_t Radius, StencilKind Kind, size_t... Points>
constexpr auto static_neighborhood(std::index_sequence<Points...>) {
  return iai::neighborhood<I, J, K>(
    iai::offsets<
      iai::offset<displacement<Kind>(Points)[0], displacement<Kind>(Points)[1], displacement<Kind>(Points)[2]>...>
  );
}

template <size_t Radius, StencilKind Kind, size_t... Points>
auto runtime_neighborhood(size_t spacing, std::index_sequence<Points...>) {
  const auto step      = static_cast<std::ptrdiff_t>(spacing);
  const auto make_step = [step](size_t p) -> std::array<std::ptrdiff_t, 3> {
    const auto d = displacement<Kind>(p);
    return {d[0] * step, d[1] * step, d[2] * step};
  };
  return iai::neighborhood<I, J, K>(make_step(Points)...);
}

template <size_t Radius, StencilKind Kind, bool Projected = false, class Input, class Output>
auto iai_stencil(Input input, Output output, size_t spacing) -> void {
  const auto updater = [](auto& result, const auto& points) -> void {
    result = evaluate<Radius, Kind>(
      [&]<size_t Point>() -> Type { return points[Point]; },
      std::make_index_sequence<point_count<Radius, Kind> - 1>{}
    );
  };
  if (spacing == 1) {
    constexpr auto points = static_neighborhood<Radius, Kind>(std::make_index_sequence<point_count<Radius, Kind>>{});
    if constexpr (Projected) {
      iai::stencil(iai::out<I, J, K>(output, Type{}), iai::in<I, J, K>(input), points, updater);
    } else {
      iai::stencil<I, J, K>(output, input, points, updater);
    }
  } else {
    const auto points
      = runtime_neighborhood<Radius, Kind>(spacing, std::make_index_sequence<point_count<Radius, Kind>>{});
    if constexpr (Projected) {
      iai::stencil(iai::out<I, J, K>(output, Type{}), iai::in<I, J, K>(input), points, updater);
    } else {
      iai::stencil<I, J, K>(output, input, points, updater);
    }
  }
}

template <size_t Radius, StencilKind Kind>
auto run_bench(const Config& cfg) -> int {
  constexpr std::array<std::string_view, 11> labels{
    "N-R",
    "LB-R-L1",
    "LB-R-L2",
    "N-RTR-L1",
    "N-RTR-L2",
    "LB-RTR-L1",
    "LB-RTR-L2",
    "IAI-R",
    "IAI-RTR-L1",
    "IAI-RTR-L2",
    "IAI-RTL-2X4X1"
  };
  if (cfg.implementation_ != "all" && std::ranges::find(labels, cfg.implementation_) == labels.end()) {
    fmt::println(stderr, "error: unknown implementation '{}'", cfg.implementation_);
    return 1;
  }

  const auto n      = static_cast<size_t>(cfg.n_);
  const size_t size = n * n * n;
  const size_t halo = Radius * cfg.d_;

  auto sr_input        = MemorySlice<Type>(size);
  auto sr_output       = MemorySlice<Type>(size);
  auto l1_input        = MemorySlice<Type>(size);
  auto l1_output       = MemorySlice<Type>(size);
  auto l2_input        = MemorySlice<Type>(size);
  auto l2_output       = MemorySlice<Type>(size);
  using FoldLayout     = layout_tiled::layout_rtl<2, 4, 1>;
  using FoldSpan       = std::mdspan<Type, Exts, FoldLayout>;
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

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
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

#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  constexpr Type sentinel = -987654.5;
  auto reference_storage  = MemorySlice<Type>(size);
  auto* reference         = reference_storage.get();
  std::fill_n(reference, size, sentinel);
  for (size_t i = halo; i < n - halo; ++i) {
    for (size_t j = halo; j < n - halo; ++j) {
      for (size_t k = halo; k < n - halo; ++k) {
        double value          = 0.0;
        const auto accumulate = [&](size_t point, size_t x, size_t y, size_t z) -> void {
          const double sample = sr_input.get()[(x * n + y) * n + z];
          if constexpr (Kind == StencilKind::Nonlinear) {
            value += sample * sample;
          } else {
            value += coefficient<Radius, Kind>(point) * sample;
          }
        };
        if constexpr (Kind == StencilKind::Box) {
          size_t point = 0;
          for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
              for (int z = -1; z <= 1; ++z) {
                accumulate(
                  point++,
                  static_cast<size_t>(static_cast<std::ptrdiff_t>(i) + x * static_cast<std::ptrdiff_t>(cfg.d_)),
                  static_cast<size_t>(static_cast<std::ptrdiff_t>(j) + y * static_cast<std::ptrdiff_t>(cfg.d_)),
                  static_cast<size_t>(static_cast<std::ptrdiff_t>(k) + z * static_cast<std::ptrdiff_t>(cfg.d_))
                );
              }
            }
          }
        } else if constexpr (Kind == StencilKind::Asymmetric) {
          size_t point = 0;
          for (const auto& offset : asymmetric_offsets) {
            const auto step = static_cast<std::ptrdiff_t>(cfg.d_);
            accumulate(
              point++,
              static_cast<size_t>(static_cast<std::ptrdiff_t>(i) + step * offset[0]),
              static_cast<size_t>(static_cast<std::ptrdiff_t>(j) + step * offset[1]),
              static_cast<size_t>(static_cast<std::ptrdiff_t>(k) + step * offset[2])
            );
          }
        } else {
          accumulate(0, i, j, k);
          for (size_t distance = 1; distance <= Radius; ++distance) {
            for (size_t axis = 0; axis < 3; ++axis) {
              std::array<size_t, 3> source{i, j, k};
              const auto step  = distance * cfg.d_;
              const auto point = 1 + 6 * (distance - 1) + 2 * axis;
              source[axis] -= step;
              accumulate(point, source[0], source[1], source[2]);
              source[axis] += 2 * step;
              accumulate(point + 1, source[0], source[1], source[2]);
            }
          }
        }
        reference[(i * n + j) * n + k] = static_cast<Type>(value);
      }
    }
  }
  int result          = 0;
  const auto run_case = [&](std::string_view label, auto view, auto operation) -> void {
    if (cfg.implementation_ != "all" && cfg.implementation_ != label) {
      return;
    }
    std::fill_n(view.data_handle(), view.mapping().required_span_size(), sentinel);
    operation();
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
          const auto expected  = reference[(i * n + j) * n + k];
          const auto actual    = view[i, j, k];
          const bool boundary  = i < halo || i >= n - halo || j < halo || j >= n - halo || k < halo || k >= n - halo;
          const auto tolerance = boundary ? 0.0
                                          : 64.0 * std::numeric_limits<Type>::epsilon() * point_count<Radius, Kind>
                                              * std::max(1.0, std::abs(expected));
          if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
            fmt::println(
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
    fmt::println(
      stderr,
      "{}: passed (n={}, radius={}, points={}, delta={})",
      label,
      n,
      Radius,
      point_count<Radius, Kind>,
      cfg.d_
    );
  };
#else
  const std::uint64_t side    = n - 2 * halo;
  const std::uint64_t updates = side * side * side;
  constexpr std::uint64_t flops_per_update
    = Radius == 1 && Kind == StencilKind::Star ? 6 : 2 * point_count<Radius, Kind> - 1;
  ankerl::nanobench::Bench bench;
  bench.output(nullptr).timeUnit(1s, "s").epochs(11).minEpochTime(50ms).warmup(3);
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
  const auto threads = omp_get_max_threads();
#else
  constexpr int threads = 1;
#endif
  bench.title(
    fmt::format(
      "{0}x{0}x{0} {1}C R{2} P{3} D{4} {5}",
      n,
      threads,
      Radius,
      point_count<Radius, Kind>,
      cfg.d_,
      cfg.pattern_
    )
  );
  const auto run_case = [&](std::string_view label, auto, auto operation) -> void {
    if (cfg.implementation_ == "all" || cfg.implementation_ == label) {
      bench.run(std::string(label), operation);
    }
  };
#endif

  run_case("N-R", output, [&]() -> void { naive<Radius, Kind>(input, output, cfg.d_); });
  run_case("LB-R-L1", output, [&]() -> void { loop_blocked<Radius, Kind, TILE_L1>(input, output, cfg.d_); });
  run_case("LB-R-L2", output, [&]() -> void { loop_blocked<Radius, Kind, TILE_L2>(input, output, cfg.d_); });
  run_case("N-RTR-L1", output_l1, [&]() -> void { naive<Radius, Kind>(input_l1, output_l1, cfg.d_); });
  run_case("N-RTR-L2", output_l2, [&]() -> void { naive<Radius, Kind>(input_l2, output_l2, cfg.d_); });
  run_case("LB-RTR-L1", output_l1, [&]() -> void {
    loop_blocked_tiled<Radius, Kind, TILE_L1>(input_l1, output_l1, cfg.d_);
  });
  run_case("LB-RTR-L2", output_l2, [&]() -> void {
    loop_blocked_tiled<Radius, Kind, TILE_L2>(input_l2, output_l2, cfg.d_);
  });
  run_case("IAI-R", output, [&]() -> void { iai_stencil<Radius, Kind>(input, output, cfg.d_); });
  run_case("IAI-RTR-L1", output_l1, [&]() -> void { iai_stencil<Radius, Kind>(input_l1, output_l1, cfg.d_); });
  run_case("IAI-RTR-L2", output_l2, [&]() -> void { iai_stencil<Radius, Kind>(input_l2, output_l2, cfg.d_); });
  run_case("IAI-RTL-2X4X1", output_fold, [&]() -> void {
    iai_stencil<Radius, Kind, true>(input_fold, output_fold, cfg.d_);
  });

#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  return result;
#else
  std::ofstream file;
  std::ostream* stream = &std::cout;
  if (!cfg.output_.empty()) {
    file.open(cfg.output_, std::ios::app | std::ios::binary);
    if (!file) {
      fmt::println(stderr, "error: cannot open '{}'", cfg.output_);
      return 1;
    }
    stream = &file;
  }
  std::ostringstream rendered;
  bench.render(ankerl::nanobench::templates::csv(), rendered);
  std::istringstream lines(rendered.str());
  std::string line;
  std::getline(lines, line);
  *stream << line << ",radius,points,updates,flops_per_update,GLUP/s,GFLOP/s,pattern\n";
  for (const auto& measurement : bench.results()) {
    std::getline(lines, line);
    const auto elapsed = measurement.median(ankerl::nanobench::Result::Measure::elapsed);
    *stream << line << ',' << Radius << ',' << point_count<Radius, Kind> << ',' << updates << ',' << flops_per_update
            << ',' << static_cast<double>(updates) / elapsed / 1e9 << ','
            << static_cast<double>(updates) * flops_per_update / elapsed / 1e9 << ',' << cfg.pattern_ << '\n';
  }
  return *stream ? 0 : 1;
#endif
}

} // namespace

auto main(int argc, char* argv[]) -> int {
  constexpr auto help = "Execute 3D stencil benchmark\n\n"
                        "  -n, --size N               Cubic extent, multiple of 32 [default: 128]\n"
                        "  -r, --radius R             8: weighted 49 points; 1: seven-point sum [default: 8]\n"
                        "  -p, --pattern NAME         star, box (27), asymmetric (13), nonlinear (7) [default: star]\n"
                        "  -d, --delta D              Spacing between radial samples [default: 1]\n"
                        "  -i, --implementation NAME  Variant name or all [default: all]\n"
                        "  -o, --output FILE          Append CSV to file\n"
                        "  -h, --help                 Show help\n\n"
                        "Variants: N-R, LB-R-L1, LB-R-L2, N-RTR-L1, N-RTR-L2,\n"
                        "          LB-RTR-L1, LB-RTR-L2, IAI-R, IAI-RTR-L1, IAI-RTR-L2, IAI-RTL-2X4X1\n";
  static constexpr std::array<option, 8> options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "radius", .has_arg = required_argument, .flag = nullptr, .val = 'r'},
    {.name = "pattern", .has_arg = required_argument, .flag = nullptr, .val = 'p'},
    {.name = "delta", .has_arg = required_argument, .flag = nullptr, .val = 'd'},
    {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};
  Config cfg;
  std::uint64_t radius = cfg.radius_;
  bool radius_set      = false;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:r:d:i:o:p:h", options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n':
    case 'r':
    case 'd': {
      if (opt == 'r') {
        radius_set = true;
      }
      auto& value = opt == 'n' ? cfg.n_ : opt == 'r' ? radius : cfg.d_;
      const std::string_view argument(optarg);
      const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), value);
      if (error != std::errc{} || end != argument.data() + argument.size() || value == 0) {
        fmt::println(stderr, "error: -{} requires a positive integer", static_cast<char>(opt));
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
      fmt::print("{}", help);
      return 0;
    default:
      fmt::print(stderr, "{}", help);
      return 1;
    }
  }
  if (cfg.pattern_ != "star" && cfg.pattern_ != "box" && cfg.pattern_ != "asymmetric" && cfg.pattern_ != "nonlinear") {
    fmt::println(stderr, "error: unknown pattern '{}'", cfg.pattern_);
    return 1;
  }
  if (cfg.pattern_ != "star" && !radius_set) {
    radius = 1;
  }
  if (optind != argc || (cfg.pattern_ != "star" && radius != 1) || (radius != 1 && radius != 8)
      || cfg.n_ % TILE_L2 != 0 || cfg.d_ > (cfg.n_ - 1) / (2 * radius)
      || cfg.n_ > std::numeric_limits<size_t>::max() / sizeof(Type) / cfg.n_ / cfg.n_
      || cfg.n_ > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
    fmt::println(
      stderr,
      "error: require radius 1 or 8, representable size divisible by 32, and 2*radius*delta < size"
    );
    return 1;
  }
  cfg.radius_ = static_cast<unsigned>(radius);
  if (cfg.pattern_ == "box") {
    return run_bench<1, StencilKind::Box>(cfg);
  }
  if (cfg.pattern_ == "asymmetric") {
    return run_bench<1, StencilKind::Asymmetric>(cfg);
  }
  if (cfg.pattern_ == "nonlinear") {
    return run_bench<1, StencilKind::Nonlinear>(cfg);
  }
  return cfg.radius_ == 8 ? run_bench<8, StencilKind::Star>(cfg) : run_bench<1, StencilKind::Star>(cfg);
}
