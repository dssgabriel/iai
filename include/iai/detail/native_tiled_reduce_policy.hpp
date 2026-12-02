// include/iai/detail/native_tiled_reduce_policy.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_NATIVE_TILED_REDUCE_POLICY
#define INCLUDED_IAI_DETAIL_NATIVE_TILED_REDUCE_POLICY

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include "native_tiled_staged_fragment_reduce.hpp"

namespace iai::detail {

enum class native_tiled_reduction_path : std::uint8_t {
  scalar,
  complete_fragment,
  reduction_blocked_fragment,
  staged_fragment
};

enum class native_tiled_reduction_override : std::uint8_t {
  automatic,
  force_scalar,
  force_complete_fragment,
  force_reduction_blocked_fragment,
  force_staged_fragment
};

template <std::size_t Rank>
struct native_tiled_reduction_schedule {
  native_tiled_reduction_path path{native_tiled_reduction_path::scalar};
  native_tile_block_shape<Rank> block_shape{};
  std::size_t complete_working_set_bytes{};
  std::size_t block_working_set_bytes{};
  std::size_t reduction_tile_count{1};
};

template <std::size_t Rank>
[[nodiscard]] constexpr auto clamped_native_block_extent(
  const std::array<std::size_t, Rank>& tile_counts,
  const std::size_t axis,
  const std::size_t requested
) -> std::size_t {
  return std::max<std::size_t>(1, std::min(tile_counts[axis], requested));
}

// A bounded independent-axis search: single-axis and pairwise growth. The
// quadratic bound prevents exponential instantiation/runtime cost at high rank.
template <std::size_t Rank, class ReductionAxes>
[[nodiscard]] constexpr auto native_tiled_block_candidates(const std::array<std::size_t, Rank>& tile_counts) {
  constexpr std::size_t capacity = 1 + 2 * Rank + 2 * Rank * (Rank - 1);
  std::array<native_tile_block_shape<Rank>, capacity> result{};
  std::size_t size = 0;
  native_tile_block_shape<Rank> unit{};
  unit.tile_extents.fill(1);
  auto append = [&](auto candidate) -> auto {
    for (std::size_t a = 0; a < Rank; ++a) {
      candidate.tile_extents[a] = clamped_native_block_extent(tile_counts, a, candidate.tile_extents[a]);
    }
    for (std::size_t i = 0; i < size; ++i) {
      if (result[i] == candidate) {
        return;
      }
    }
    result[size++] = candidate;
  };
  append(unit);
  for (std::size_t a = 0; a < Rank; ++a) {
    for (auto x : {2u, 4u}) {
      auto candidate            = unit;
      candidate.tile_extents[a] = x;
      append(candidate);
      for (std::size_t b = a + 1; b < Rank; ++b) {
        for (auto y : {2u, 4u}) {
          auto pair            = unit;
          pair.tile_extents[a] = x;
          pair.tile_extents[b] = y;
          append(pair);
        }
      }
    }
  }
  return result;
}

template <std::size_t Rank, class ReductionAxes>
[[nodiscard]] constexpr auto complete_native_tiled_reduction_shape(const std::array<std::size_t, Rank>& tile_counts)
  -> native_tile_block_shape<Rank> {
  native_tile_block_shape<Rank> result{};
  for (std::size_t axis = 0; axis < Rank; ++axis) {
    result.tile_extents[axis]
      = axes_contain<ReductionAxes>(axis) ? std::max<std::size_t>(1, tile_counts[axis]) : std::size_t{1};
  }
  return result;
}

template <
  class ReductionAxes,
  class Output,
  class InputTuple,
  native_tiled_reduction_override Override = native_tiled_reduction_override::automatic,
  class CachePolicy                        = host_native_tiled_schedule_policy,
  std::size_t Rank>
[[nodiscard]] constexpr auto
select_native_tiled_reduction_schedule_from_tile_counts(const std::array<std::size_t, Rank>& tile_counts)
  -> native_tiled_reduction_schedule<Rank> {
  native_tiled_reduction_schedule<Rank> result{};
  if constexpr (!native_complete_fragment_compatible_v<Output, InputTuple>) {
    return result;
  } else {
    using all_bindings_type = decltype(std::tuple_cat(std::tuple{std::declval<Output>()}, std::declval<InputTuple>()));
    const auto complete_shape         = complete_native_tiled_reduction_shape<Rank, ReductionAxes>(tile_counts);
    result.complete_working_set_bytes = native_tile_block_working_set_bytes<Rank, all_bindings_type>(complete_shape);
    for (const std::size_t axis : ReductionAxes::values) {
      result.reduction_tile_count *= tile_counts[axis];
    }

    using policy                   = native_fragment_policy<CachePolicy>;
    constexpr auto reduction_order = ordered_native_reduction_axes<ReductionAxes, InputTuple>();
    constexpr auto stage_axis      = reduction_order.back();
    constexpr bool staged          = Override == native_tiled_reduction_override::force_staged_fragment
                            || (Override == native_tiled_reduction_override::automatic && Output::axes_type::size > 1);
    auto candidates         = native_tiled_block_candidates<Rank, ReductionAxes>(tile_counts);
    std::size_t output_work = 1;
    for (auto axis : Output::axes_type::values) {
      output_work *= tile_counts[axis];
    }
    const auto minimum_work = std::min(output_work, policy::MIN_OUTPUT_WORK_ITEMS);
    double best_cost        = std::numeric_limits<double>::infinity();
    result.block_shape.tile_extents.fill(1);
    constexpr auto unit_shape = [] -> auto {
      native_tile_block_shape<Rank> unit;
      unit.tile_extents.fill(1);
      return unit;
    }();
    if constexpr (native_tile_block_working_set_bytes<Rank, all_bindings_type>(unit_shape)
                  <= CachePolicy::CACHE_BLOCK_BUDGET_BYTES) {
      for (auto candidate : candidates) {
        if (!candidate.valid()) {
          continue;
        }
        for (auto axis : ReductionAxes::values) {
          candidate.tile_extents[axis] = 1;
        }
        if constexpr (staged) {
          candidate.tile_extents[stage_axis]
            = clamped_native_block_extent(tile_counts, stage_axis, policy::REDUCTION_STAGE_TILES);
          while (
            candidate.tile_extents[stage_axis] > 1
            && (candidate.tile_count() > native_bound_tile_capacity || native_tile_block_working_set_bytes<Rank, all_bindings_type>(candidate) > policy::REDUCTION_STAGE_BUDGET_BYTES)
          ) {
            candidate.tile_extents[stage_axis] = (candidate.tile_extents[stage_axis] + 1) / 2;
          }
        }
        if (candidate.tile_count() > native_bound_tile_capacity) {
          continue;
        }
        const auto work_counts = native_tile_block_counts(tile_counts, candidate);
        std::size_t work       = 1;
        for (auto axis : Output::axes_type::values) {
          work *= work_counts[axis];
        }
        if (work < minimum_work) {
          continue;
        }
        const auto metrics = native_tile_block_metrics<Rank, all_bindings_type>(candidate);
        const auto bytes   = native_tile_block_working_set_bytes<Rank, all_bindings_type>(candidate);
        if (bytes > CachePolicy::CACHE_BLOCK_BUDGET_BYTES) {
          continue;
        }
        // Amortized input and partial-output bytes per physical update. Output
        // reuse is credited only when registers actually span the K stage.
        std::size_t traffic = 0;
        for (std::size_t i = 1; i < metrics.size(); ++i) {
          traffic += metrics[i].working_set_bytes;
        }
        std::size_t reductions = 1;
        for (auto axis : ReductionAxes::values) {
          reductions *= candidate.extent(axis);
        }
        traffic += 2 * metrics[0].working_set_bytes * (staged ? 1 : reductions);
        const double cost = static_cast<double>(traffic) / static_cast<double>(candidate.tile_count());
        if (cost < best_cost || (cost == best_cost && bytes < result.block_working_set_bytes)) {
          best_cost                      = cost;
          result.block_shape             = candidate;
          result.block_working_set_bytes = bytes;
        }
      }
    }
    if (result.block_working_set_bytes == 0) {
      result.block_working_set_bytes
        = native_tile_block_working_set_bytes<Rank, all_bindings_type>(result.block_shape);
    }

    if constexpr (Override == native_tiled_reduction_override::force_scalar) {
      result.path = native_tiled_reduction_path::scalar;
    } else if constexpr (Override == native_tiled_reduction_override::force_complete_fragment) {
      result.path = native_tiled_reduction_path::complete_fragment;
    } else if constexpr (Override == native_tiled_reduction_override::force_reduction_blocked_fragment) {
      result.path = native_tiled_reduction_path::reduction_blocked_fragment;
    } else if constexpr (Override == native_tiled_reduction_override::force_staged_fragment) {
      result.path = native_tiled_reduction_path::staged_fragment;
    } else {
      if (result.reduction_tile_count <= 1
          || result.complete_working_set_bytes <= CachePolicy::COMPLETE_REDUCTION_BUDGET_BYTES) {
        result.path = native_tiled_reduction_path::complete_fragment;
      } else {
        result.path = staged ? native_tiled_reduction_path::staged_fragment
                             : native_tiled_reduction_path::reduction_blocked_fragment;
      }
    }
    return result;
  }
}

template <
  class ReductionAxes,
  native_tiled_reduction_override Override = native_tiled_reduction_override::automatic,
  class CachePolicy                        = host_native_tiled_schedule_policy,
  class Output,
  class InputTuple>
[[nodiscard]] auto select_native_tiled_reduction_schedule(const Output& output, const InputTuple& inputs) {
  using all_bindings_type           = decltype(std::tuple_cat(std::tuple{output}, inputs));
  constexpr std::size_t input_count = std::tuple_size_v<InputTuple>;
  constexpr std::size_t rank
    = problem_rank<ReductionAxes, all_bindings_type>(std::make_index_sequence<input_count + 1>());
  constexpr auto tile_extents
    = common_native_tile_extents<rank, all_bindings_type>(std::make_index_sequence<input_count + 1>());
  const auto all_bindings = std::tuple_cat(std::tuple{output}, inputs);
  const auto extents      = merge_dynamic_extents<rank>(all_bindings, std::make_index_sequence<input_count + 1>());
  std::array<std::size_t, rank> tile_counts{};
  for (std::size_t axis = 0; axis < rank; ++axis) {
    assert(extents[axis] % tile_extents[axis] == 0);
    tile_counts[axis] = extents[axis] / tile_extents[axis];
  }
  return select_native_tiled_reduction_schedule_from_tile_counts<
    ReductionAxes,
    Output,
    InputTuple,
    Override,
    CachePolicy>(tile_counts);
}

template <
  class ReductionAxes,
  native_tiled_reduction_override Override = native_tiled_reduction_override::automatic,
  class CachePolicy                        = host_native_tiled_schedule_policy,
  class ArgumentTuple,
  std::size_t... InputIndexes>
void dispatch_native_tiled_reduce(ArgumentTuple& arguments, std::index_sequence<InputIndexes...>) {
  constexpr std::size_t argument_count = std::tuple_size_v<std::remove_reference_t<ArgumentTuple>>;
  auto inputs                          = std::tuple{std::get<InputIndexes + 1>(arguments)...};
  auto&& updater                       = std::get<argument_count - 1>(arguments);
  using output_type                    = std::remove_cvref_t<decltype(std::get<0>(arguments))>;
  using input_tuple_type               = decltype(inputs);
  if constexpr (native_complete_fragment_compatible_v<output_type, input_tuple_type>) {
    const auto schedule
      = select_native_tiled_reduction_schedule<ReductionAxes, Override, CachePolicy>(std::get<0>(arguments), inputs);

    if (schedule.reduction_tile_count == 0) {
      host_scalar_native_tiled_reduce<ReductionAxes>(std::get<0>(arguments), inputs, updater);
      return;
    }
    switch (schedule.path) {
    case native_tiled_reduction_path::complete_fragment:
      host_complete_native_fragment_reduce<ReductionAxes, CachePolicy>(std::get<0>(arguments), inputs, updater);
      return;
    case native_tiled_reduction_path::staged_fragment:
      if (schedule.block_shape.tile_count() == 1) {
        host_reduction_blocked_native_fragment_reduce<ReductionAxes, CachePolicy>(
          std::get<0>(arguments),
          inputs,
          updater
        );
        return;
      }
      host_staged_native_fragment_reduce<ReductionAxes, CachePolicy>(
        std::get<0>(arguments),
        inputs,
        updater,
        schedule.block_shape
      );
      return;
    case native_tiled_reduction_path::reduction_blocked_fragment:
      if (schedule.block_shape.tile_count() == 1) {
        host_reduction_blocked_native_fragment_reduce<ReductionAxes, CachePolicy>(
          std::get<0>(arguments),
          inputs,
          updater
        );
      } else {
        host_rectangular_reduction_blocked_native_fragment_reduce<ReductionAxes, CachePolicy>(
          std::get<0>(arguments),
          inputs,
          updater,
          schedule.block_shape
        );
      }
      return;
    case native_tiled_reduction_path::scalar:
      host_scalar_native_tiled_reduce<ReductionAxes>(std::get<0>(arguments), inputs, updater);
      return;
    }
  } else {
    host_scalar_native_tiled_reduce<ReductionAxes>(std::get<0>(arguments), inputs, updater);
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_NATIVE_TILED_REDUCE_POLICY
