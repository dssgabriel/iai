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

// Grow one or two output axes at a time. Reduction axes are searched separately.
template <std::size_t Rank, class ReductionAxes>
[[nodiscard]] constexpr auto native_tiled_block_candidates(const std::array<std::size_t, Rank>& tile_counts) {
  constexpr std::size_t output_rank = Rank - ReductionAxes::size;
  constexpr std::size_t capacity    = 1 + 2 * output_rank * output_rank;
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
    if (axes_contain<ReductionAxes>(a)) {
      continue;
    }
    for (auto x : {2u, 4u}) {
      auto candidate            = unit;
      candidate.tile_extents[a] = x;
      append(candidate);
      for (std::size_t b = a + 1; b < Rank; ++b) {
        if (axes_contain<ReductionAxes>(b)) {
          continue;
        }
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

template <class InputTuple, std::size_t Rank, std::size_t... Is>
[[nodiscard]] constexpr auto native_reduction_input_bytes(
  const std::array<std::size_t, Rank>& tile_counts,
  const std::array<std::size_t, Rank>& block_counts,
  std::size_t reuse_axis,
  std::index_sequence<Is...>
) -> double {
  // On axes carried by an input, distinct tiles sum to the full extent,
  // including a short final block. Other axes repeat those tile reads.
  auto bytes = [&]<class Input>() -> auto {
    auto total = static_cast<double>(native_binding_tile_element_count<Input>() * sizeof(typename Input::value_type));
    for (std::size_t axis = 0; axis < Rank; ++axis) {
      if (native_binding_carries_axis<Input>(axis)) {
        total *= static_cast<double>(tile_counts[axis]);
      } else if (axis == reuse_axis) {
        total *= static_cast<double>(block_counts[axis] / 2 + block_counts[axis] % 2);
      } else {
        total *= static_cast<double>(block_counts[axis]);
      }
    }
    return total;
  };
  return (0.0 + ... + bytes.template operator()<std::tuple_element_t<Is, InputTuple>>());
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

    constexpr bool staged = Override == native_tiled_reduction_override::force_staged_fragment
                            || (Override == native_tiled_reduction_override::automatic && Output::axes_type::size > 1);
    if constexpr (Override == native_tiled_reduction_override::force_scalar) {
      return result;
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
    if (result.path == native_tiled_reduction_path::complete_fragment) {
      result.block_shape             = complete_shape;
      result.block_working_set_bytes = result.complete_working_set_bytes;
      return result;
    }

    using policy              = native_fragment_policy<CachePolicy>;
    constexpr auto stage_axis = ordered_native_reduction_axes<ReductionAxes, InputTuple>().back();
    constexpr auto fast_axis  = native_reuse_output_order<Output, InputTuple>().back();
    constexpr auto output_tile_bytes
      = native_binding_tile_element_count<Output>() * sizeof(typename Output::value_type);
    constexpr auto output_reuse_budget = [] -> auto {
      if constexpr (requires { CachePolicy::OUTPUT_REUSE_BUDGET_BYTES; }) {
        return std::size_t{CachePolicy::OUTPUT_REUSE_BUDGET_BYTES};
      } else {
        return std::size_t{CachePolicy::CACHE_BLOCK_BUDGET_BYTES};
      }
    }();
    result.block_shape.tile_extents.fill(1);
    result.block_working_set_bytes = native_tile_block_working_set_bytes<Rank, all_bindings_type>(result.block_shape);
    if (result.reduction_tile_count == 0 || result.block_working_set_bytes > CachePolicy::CACHE_BLOCK_BUDGET_BYTES) {
      return result;
    }

    std::size_t output_work = 1;
    for (auto axis : Output::axes_type::values) {
      output_work *= tile_counts[axis];
    }
    const auto minimum_work          = std::min(output_work, policy::MIN_OUTPUT_WORK_ITEMS);
    const auto max_depth             = staged ? clamped_native_block_extent(
                                      tile_counts,
                                      stage_axis,
                                      std::min(policy::REDUCTION_STAGE_TILES, native_bound_tile_capacity)
                                    )
                                              : 1;
    const auto outer_reduction_tiles = result.reduction_tile_count / tile_counts[stage_axis];
    double best_cost                 = std::numeric_limits<double>::infinity();
    for (auto candidate : native_tiled_block_candidates<Rank, ReductionAxes>(tile_counts)) {
      if (!candidate.valid()) {
        break;
      }
      auto counts      = native_tile_block_counts(tile_counts, candidate);
      std::size_t work = 1;
      for (auto axis : Output::axes_type::values) {
        work *= counts[axis];
      }
      if (work < minimum_work) {
        continue;
      }

      std::size_t reuse_axis = Rank;
      if constexpr (staged && output_reuse_budget > 0) {
        if (result.complete_working_set_bytes <= output_reuse_budget && counts[fast_axis] > 1
            && work / 2 >= minimum_work) {
          auto adjacent = candidate;
          auto& width   = adjacent.tile_extents[fast_axis];
          width += std::min(width, tile_counts[fast_axis] - width);
          for (auto axis : ReductionAxes::values) {
            adjacent.tile_extents[axis] = tile_counts[axis];
          }
          // Work items finish all K stages before the next output block.
          // Credit one neighboring block when the full projected regions fit.
          if (native_tile_block_working_set_bytes<Rank, all_bindings_type>(adjacent) <= output_reuse_budget) {
            reuse_axis = fast_axis;
          }
        }
      }

      auto score = [&](std::size_t depth) -> auto {
        candidate.tile_extents[stage_axis] = depth;
        const auto volume                  = candidate.tile_count();
        if (volume > native_bound_tile_capacity) {
          return;
        }
        const auto bytes = native_tile_block_working_set_bytes<Rank, all_bindings_type>(candidate);
        if (bytes > CachePolicy::CACHE_BLOCK_BUDGET_BYTES
            || (depth > 1 && bytes > policy::REDUCTION_STAGE_BUDGET_BYTES)) {
          return;
        }
        counts[stage_axis]     = 1 + (tile_counts[stage_axis] - 1) / depth;
        const auto stages      = counts[stage_axis] * outer_reduction_tiles;
        const auto input_bytes = native_reduction_input_bytes<InputTuple>(
          tile_counts,
          counts,
          volume == 1 ? Rank : reuse_axis,
          std::make_index_sequence<std::tuple_size_v<InputTuple>>{}
        );
        const auto output_passes = 2.0 * static_cast<double>(stages) - (Output::is_inout ? 0.0 : 1.0);
        const double cost
          = input_bytes + static_cast<double>(output_work) * static_cast<double>(output_tile_bytes) * output_passes;
        if (cost < best_cost || (cost == best_cost && bytes < result.block_working_set_bytes)) {
          best_cost                      = cost;
          result.block_shape             = candidate;
          result.block_working_set_bytes = bytes;
        }
      };
      for (auto depth = max_depth; depth > 1; depth = (depth + 1) / 2) {
        score(depth);
      }
      score(1);
    }
    return result;
  }
}

template <std::size_t Rank, class AllBindings, std::size_t... Is>
[[nodiscard]] consteval auto
static_native_tile_counts(const std::array<std::size_t, Rank>& tile_extents, std::index_sequence<Is...>)
  -> std::array<std::size_t, Rank> {
  std::array<std::size_t, Rank> counts{};
  for (std::size_t axis = 0; axis < Rank; ++axis) {
    const auto merge = [&](const std::size_t extent) -> void {
      if (extent != std::dynamic_extent) {
        counts[axis] = extent / tile_extents[axis];
      }
    };
    (merge(static_extent_for_axis<std::tuple_element_t<Is, AllBindings>>(axis)), ...);
  }
  return counts;
}

template <
  class ReductionAxes,
  native_tiled_reduction_override Override = native_tiled_reduction_override::automatic,
  class CachePolicy                        = host_native_tiled_schedule_policy,
  class Output,
  class InputTuple>
[[nodiscard]] auto select_native_tiled_reduction_schedule(const Output& output, const InputTuple& inputs) {
  using all_bindings_type     = decltype(std::tuple_cat(std::tuple{output}, inputs));
  using binding_indexes       = std::make_index_sequence<std::tuple_size_v<all_bindings_type>>;
  constexpr std::size_t rank  = problem_rank<ReductionAxes, all_bindings_type>(binding_indexes{});
  constexpr auto tile_extents = common_native_tile_extents<rank, all_bindings_type>(binding_indexes{});
  constexpr bool all_static   = []<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
    return ((std::tuple_element_t<Is, all_bindings_type>::view_type::rank_dynamic() == 0) && ...);
  }(binding_indexes{});
  if constexpr (all_static) {
    constexpr auto tile_counts = static_native_tile_counts<rank, all_bindings_type>(tile_extents, binding_indexes{});
    constexpr auto schedule    = select_native_tiled_reduction_schedule_from_tile_counts<
         ReductionAxes,
         Output,
         InputTuple,
         Override,
         CachePolicy>(tile_counts);
    return schedule;
  } else {
    const auto all_bindings = std::tuple_cat(std::tuple{output}, inputs);
    const auto extents      = merge_dynamic_extents<rank>(all_bindings, binding_indexes{});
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
