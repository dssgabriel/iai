// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_BENCHMARKS_STENCIL_MICROTILE
#define INCLUDED_BENCHMARKS_STENCIL_MICROTILE

#include <algorithm>
#include <bit>
#include <cstddef>
#include <string>
#include <utility>

#include <iai/detail/native_tiled_execution_policy.hpp>
#include <layout_tiled/layout_rtl.hpp>

namespace benchmark_utils {

template <
  class Value,
  std::size_t Rank,
  std::size_t VectorBytes = iai::detail::host_stencil_vector_policy::VECTOR_BYTES>
  requires (Rank >= 2)
consteval auto stencil_microtile_layout() {
  // Power-of-two tiles divide the benchmark extents. The executor accepts up
  // to 32 lanes. Keep lanes on the second axis for small vectors and split
  // eight or more lanes across the first two axes.
  constexpr auto lanes = std::bit_floor(std::clamp(VectorBytes / sizeof(Value), std::size_t{1}, std::size_t{32}));
  constexpr auto first = lanes >= 8 ? std::size_t{2} : std::size_t{1};
  return []<std::size_t... Axes>(std::index_sequence<Axes...>) {
    return layout_tiled::layout_rtl<(Axes == 0 ? first : Axes == 1 ? lanes / first : 1)...>{};
  }(std::make_index_sequence<Rank>{});
}

template <class Mapping>
auto stencil_microtile_label() -> std::string {
  std::string label = "IAI-RTL-";
  for (std::size_t axis = 0; axis < Mapping::extents_type::rank(); ++axis) {
    if (axis != 0) {
      label += 'X';
    }
    label += std::to_string(Mapping::textent(axis));
  }
  return label;
}

} // namespace benchmark_utils

#endif // INCLUDED_BENCHMARKS_STENCIL_MICROTILE
