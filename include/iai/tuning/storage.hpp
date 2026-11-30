// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_TUNING_STORAGE
#define INCLUDED_IAI_TUNING_STORAGE

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../detail/axis.hpp"

namespace iai::tuning {

template <std::size_t... Axes>
using axes = iai::detail::axis_list<Axes...>;

template <class Value, std::size_t... Axes>
struct operand {
  using value_type               = std::remove_cv_t<Value>;
  using axes_type                = tuning::axes<Axes...>;
  static constexpr bool is_inout = false;
};

template <class Value, std::size_t... Axes>
struct inout_operand : operand<Value, Axes...> {
  static constexpr bool is_inout = true;
};

template <auto Extents, class ReductionAxes, class Output, class... Inputs>
struct reduction_workload {
  static constexpr auto extents = Extents;
  using reduction_axes          = ReductionAxes;
  using operands                = std::tuple<Output, Inputs...>;
};

// The first letter gives outer order. The last gives the order inside a tile.
enum class layout_order : std::uint8_t {
  rtr,
  rtl,
  ltr,
  ltl
};

template <std::size_t Rank, std::size_t Operands>
struct storage_candidate {
  std::array<std::size_t, Rank> tile_extents;
  std::array<layout_order, Operands> layouts;
};

template <auto... Candidates>
struct storage_candidates {
  static_assert(sizeof...(Candidates) <= 32, "Iai storage recommendations support up to 32 candidates");
};

enum class storage_status : std::uint8_t {
  recommended,
  no_legal_configuration
};

struct unavailable_storage_configuration {
  static constexpr auto status = storage_status::no_legal_configuration;
  [[nodiscard]] static constexpr auto valid() noexcept -> bool {
    return false;
  }
};

enum class execution_path : std::uint8_t {
  scalar,
  complete_fragment,
  reduction_blocked_fragment,
  staged_fragment
};

template <std::size_t Rank>
struct reduction_schedule {
  execution_path path;
  std::array<std::size_t, Rank> block_tiles;
  std::size_t working_set_bytes;
  std::size_t fragment_rows;
  std::size_t fragment_columns;
  std::size_t reduction_unroll;
};

template <auto Config>
struct configuration_tag {};

template <auto Config>
  requires (Config.valid())
[[nodiscard]] constexpr auto use() noexcept -> configuration_tag<Config> {
  return {};
}

namespace detail {

template <class Workload, std::size_t... Is>
consteval auto valid_workload(std::index_sequence<Is...>) -> bool {
  constexpr auto extents = Workload::extents;
  constexpr auto rank    = extents.size();
  using operands         = typename Workload::operands;
  using reduced          = typename Workload::reduction_axes;
  using output           = std::tuple_element_t<0, operands>;
  if (sizeof...(Is) < 2 || reduced::size == 0 || !reduced::is_unique()) {
    return false;
  }

  // Keep logical work and projected footprint arithmetic representable.
  constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
  std::size_t size     = 1;
  for (const auto extent : extents) {
    if (extent == 0 || extent > static_cast<std::size_t>(limit) / size) {
      return false;
    }
    size *= extent;
  }
  for (const auto axis : reduced::values) {
    if (axis >= rank) {
      return false;
    }
  }
  for (std::size_t axis = 0; axis < rank; ++axis) {
    if (iai::detail::axes_contain<reduced>(axis) == iai::detail::axes_contain<typename output::axes_type>(axis)) {
      return false;
    }
  }

  std::size_t total_bytes = 0;
  auto check_operand      = [&]<std::size_t I>() -> auto {
    using item       = std::tuple_element_t<I, operands>;
    using projection = typename item::axes_type;
    using value      = typename item::value_type;
    if constexpr (!std::is_arithmetic_v<value> || projection::size == 0 || !projection::is_unique()) {
      return false;
    } else {
      std::size_t elements = 1;
      for (const auto axis : projection::values) {
        if (axis >= rank) {
          return false;
        }
        elements *= extents[axis];
      }
      if (elements > (static_cast<std::size_t>(limit) - total_bytes) / sizeof(value)) {
        return false;
      }
      total_bytes += elements * sizeof(value);
      return I == 0 || !item::is_inout;
    }
  };
  if (!(check_operand.template operator()<Is>() && ...)) {
    return false;
  }
  for (const auto axis : reduced::values) {
    if (!((Is != 0 && iai::detail::axes_contain<typename std::tuple_element_t<Is, operands>::axes_type>(axis))
          || ...)) {
      return false;
    }
  }
  return true;
}

template <class Workload, auto Candidate>
consteval auto legal_candidate() -> bool {
  if (Candidate.tile_extents.size() != Workload::extents.size()
      || Candidate.layouts.size() != std::tuple_size_v<typename Workload::operands>) {
    return false;
  }
  for (std::size_t axis = 0; axis < Candidate.tile_extents.size(); ++axis) {
    const auto tile = Candidate.tile_extents[axis];
    if (tile == 0 || Workload::extents[axis] % tile != 0) {
      return false;
    }
  }
  for (const auto order : Candidate.layouts) {
    if (order != layout_order::rtr && order != layout_order::rtl && order != layout_order::ltr
        && order != layout_order::ltl) {
      return false;
    }
  }
  return true;
}

template <std::size_t Rank>
struct storage_estimate {
  bool legal{};
  reduction_schedule<Rank> schedule{};
  double traffic_bytes{};
};

template <std::size_t Rank, std::size_t Count>
consteval auto select_storage_candidate(const std::array<storage_estimate<Rank>, Count>& estimates) -> std::size_t {
  auto best = Count;
  for (std::size_t i = 0; i < Count; ++i) {
    const auto& candidate = estimates[i];
    if (!candidate.legal) {
      continue;
    }
    if (best == Count) {
      best = i;
      continue;
    }
    const auto& current = estimates[best];
    // Prefer native fragments. Keep caller order for equal costs and scalar fallbacks.
    if (candidate.schedule.path == execution_path::scalar) {
      continue;
    }
    if (current.schedule.path == execution_path::scalar || candidate.traffic_bytes < current.traffic_bytes) {
      best = i;
    }
  }
  return best;
}

} // namespace detail
} // namespace iai::tuning

#endif // INCLUDED_IAI_TUNING_STORAGE
