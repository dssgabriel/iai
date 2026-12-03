// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_DETAIL_NATIVE_TILED_STAGED_FRAGMENT_REDUCE
#define INCLUDED_IAI_DETAIL_NATIVE_TILED_STAGED_FRAGMENT_REDUCE

#include <optional>

#include "native_tiled_blocked_fragment_reduce.hpp"

#if defined(__clang__) || defined(__GNUC__)
#define IAI_NATIVE_STAGE_ALWAYS_INLINE __attribute__((always_inline)) inline
#define IAI_NATIVE_STAGE_INLINE_CALLBACK __attribute__((always_inline))
#define IAI_NATIVE_STAGE_NOINLINE __attribute__((noinline))
#else
#define IAI_NATIVE_STAGE_ALWAYS_INLINE inline
#define IAI_NATIVE_STAGE_INLINE_CALLBACK
#define IAI_NATIVE_STAGE_NOINLINE
#endif

namespace iai::detail {

// Only bound handles/mappings are cached: no operand elements are copied.
inline constexpr std::size_t native_bound_tile_capacity = 64;

template <class Binding, std::size_t Rank>
class native_bound_tile_block {
  using tile_type = projected_native_tile<Binding, Rank>;
  std::array<std::optional<tile_type>, native_bound_tile_capacity> tiles_;
  std::array<std::size_t, Rank> origin_{};
  std::array<std::size_t, Binding::axes_type::size> counts_{};

public:
  native_bound_tile_block(const Binding& binding, const native_tile_block<Rank>& block) : origin_(block.begin) {
    std::size_t count = 1;
    for (std::size_t d = 0; d < Binding::axes_type::size; ++d) {
      counts_[d] = block.extents[Binding::axes_type::values[d]];
      count *= counts_[d];
    }
    assert(count <= native_bound_tile_capacity);
    if (count == 0) {
      return;
    }
    const projected_native_tile_range<Binding, Rank> range(binding, block.begin);
    for (std::size_t linear = 0; linear < count; ++linear) {
      auto coordinates = block.begin;
      auto remaining   = linear;
      for (std::size_t d = Binding::axes_type::size; d > 0; --d) {
        coordinates[Binding::axes_type::values[d - 1]] += remaining % counts_[d - 1];
        remaining /= counts_[d - 1];
      }
      tiles_[linear].emplace(range.bind_tile(coordinates));
    }
  }
  auto tile(const std::array<std::size_t, Rank>& coordinates) const -> const tile_type& {
    std::size_t index = 0;
    for (std::size_t d = 0; d < Binding::axes_type::size; ++d) {
      index = index * counts_[d] + coordinates[Binding::axes_type::values[d]] - origin_[Binding::axes_type::values[d]];
    }
    return *tiles_[index];
  }
};

template <class Inputs, std::size_t Rank, std::size_t... Is>
auto bind_native_stage(const Inputs& inputs, const native_tile_block<Rank>& stage, std::index_sequence<Is...>) {
  return std::tuple{native_bound_tile_block<std::tuple_element_t<Is, Inputs>, Rank>(std::get<Is>(inputs), stage)...};
}

template <class Caches, class Coordinates, std::size_t... Is>
IAI_NATIVE_STAGE_ALWAYS_INLINE auto
native_stage_tiles(const Caches& caches, const Coordinates& coordinates, std::index_sequence<Is...>) {
  return std::forward_as_tuple(std::get<Is>(caches).tile(coordinates)...);
}

template <
  std::size_t Depth,
  class Axes,
  class Inputs,
  auto Extents,
  std::size_t Unroll,
  class Coordinates,
  class Tiles,
  class Function>
IAI_NATIVE_STAGE_ALWAYS_INLINE auto
for_each_native_stage_element(Coordinates& coordinates, const Tiles& tiles, Function& function) -> void {
  static_assert(Unroll > 0 && Unroll <= 8, "Use a bounded local reduction unroll");
  constexpr auto order = ordered_native_reduction_axes<Axes, Inputs>();
  if constexpr (Depth == Axes::size) {
    function(tiles, coordinates);
  } else {
    constexpr auto axis = order[Depth];
    constexpr auto step = Depth + 1 == Axes::size ? Unroll : 1;
    constexpr auto full = Extents[axis] / step * step;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (std::size_t k = 0; k < full; k += step) {
      static_for<step>([&]<std::size_t Offset>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
        coordinates[axis] = k + Offset;
        for_each_native_stage_element<Depth + 1, Axes, Inputs, Extents, Unroll>(coordinates, tiles, function);
      });
    }
    for (std::size_t k = full; k < Extents[axis]; ++k) {
      coordinates[axis] = k;
      for_each_native_stage_element<Depth + 1, Axes, Inputs, Extents, Unroll>(coordinates, tiles, function);
    }
  }
}

// The physical extent and fragment remainders are types/constants. Dynamic
// global extents affect only the stage enumeration, never the local K loop.
template <
  std::size_t Rows,
  std::size_t Columns,
  bool First,
  std::size_t StageCount,
  class Policy,
  class ReductionAxes,
  class InputTuple,
  class Output,
  class OutputTile,
  class Caches,
  std::size_t Rank,
  class Updater>
// The call precedes accumulator initialization. Keep the complete stage in one
// optimization scope, independent of the surrounding translation unit's size.
IAI_NATIVE_STAGE_NOINLINE auto execute_native_stage_fragment(
  const Output& output,
  const OutputTile& source_output_tile,
  const Caches& caches,
  const native_tile_block<Rank>& stage,
  std::array<std::size_t, Rank> tile_coordinates,
  std::array<std::size_t, Rank> local,
  std::size_t row_begin,
  std::size_t column_begin,
  Updater& updater
) -> void {
  auto execute = [&](const auto& output_tile) IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
    using value_type = typename Output::value_type;
    using bindings   = decltype(std::tuple_cat(std::tuple{output}, std::declval<InputTuple>()));
    constexpr auto extents
      = common_native_tile_extents<Rank, bindings>(std::make_index_sequence<std::tuple_size_v<InputTuple> + 1>());
    constexpr auto row_axis    = native_fragment_row_axis<Output>();
    constexpr auto column_axis = native_fragment_vector_axis<Output>();
    std::array<std::array<value_type, Columns>, Rows> fragment;
    static_for<Rows>([&]<std::size_t Row>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
      static_for<Columns>([&]<std::size_t Column>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
        if constexpr (Output::axes_type::size > 1) {
          local[row_axis] = row_begin + Row;
        }
        local[column_axis] = column_begin + Column;
        if constexpr (First && !Output::is_inout) {
          fragment[Row][Column] = static_cast<value_type>(output.identity());
        } else {
          fragment[Row][Column] = static_cast<value_type>(output_tile.at(local));
        }
      });
    });
    auto visit = [&](const auto& coordinates) IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
      const auto tiles
        = native_stage_tiles(caches, coordinates, std::make_index_sequence<std::tuple_size_v<InputTuple>>());
      auto update = [&](const auto&, const auto& reduction_coordinates) IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
        static_for<Rows>([&]<std::size_t Row>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
          auto element_coordinates = reduction_coordinates;
          if constexpr (Output::axes_type::size > 1) {
            element_coordinates[row_axis] = row_begin + Row;
          }
          element_coordinates[column_axis] = column_begin;
          const auto rows                  = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
            return std::tuple{
              bind_native_fragment_input_row<column_axis>(std::get<Is>(tiles), element_coordinates)...
            };
          }(std::make_index_sequence<std::tuple_size_v<InputTuple>>());
          update_native_fragment_row<Columns>(
            fragment[Row].data(),
            rows,
            updater,
            std::make_index_sequence<std::tuple_size_v<InputTuple>>()
          );
        });
      };
      for_each_native_stage_element<
        0,
        ReductionAxes,
        InputTuple,
        extents,
        native_fragment_policy<Policy>::REDUCTION_UNROLL>(local, tiles, update);
    };
    // Preserve the mapping-derived reduction-axis order at both hierarchy levels.
    constexpr auto order = ordered_native_reduction_axes<ReductionAxes, InputTuple>();
    auto traverse        = [&]<std::size_t Depth>(auto&& self) IAI_NATIVE_STAGE_INLINE_CALLBACK -> void {
      if constexpr (Depth == ReductionAxes::size) {
        visit(tile_coordinates);
      } else {
        constexpr auto axis = order[Depth];
        const std::size_t end
          = Depth + 1 == ReductionAxes::size && StageCount != 0 ? stage.begin[axis] + StageCount : stage.end(axis);
        for (std::size_t k = stage.begin[axis]; k < end; ++k) {
          tile_coordinates[axis] = k;
          self.template operator()<Depth + 1>(self);
        }
      }
    };
    traverse.template operator()<0>(traverse);
    static_for<Rows>([&]<std::size_t Row>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
      static_for<Columns>([&]<std::size_t Column>() IAI_NATIVE_STAGE_INLINE_CALLBACK -> auto {
        if constexpr (Output::axes_type::size > 1) {
          local[row_axis] = row_begin + Row;
        }
        local[column_axis]    = column_begin + Column;
        output_tile.at(local) = fragment[Row][Column];
      });
    });
  };
  with_native_output_tile(source_output_tile, execute);
}

template <
  bool First,
  std::size_t StageCount,
  class ReductionAxes,
  class Policy,
  class InputTuple,
  class Output,
  class OutputTile,
  class Caches,
  std::size_t Rank,
  class Updater>
auto execute_native_stage_tile_impl(
  const Output& output,
  const OutputTile& output_tile,
  const Caches& caches,
  const native_tile_block<Rank>& stage,
  const std::array<std::size_t, Rank>& coordinates,
  Updater& updater
) -> void {
  using bindings = decltype(std::tuple_cat(std::tuple{output}, std::declval<InputTuple>()));
  constexpr auto extents
    = common_native_tile_extents<Rank, bindings>(std::make_index_sequence<std::tuple_size_v<InputTuple> + 1>());
  constexpr auto mr      = native_fragment_shape<Output, Policy>::rows;
  constexpr auto nr      = native_fragment_shape<Output, Policy>::columns;
  constexpr auto rows    = Output::axes_type::size > 1 ? extents[native_fragment_row_axis<Output>()] : 1;
  constexpr auto columns = extents[native_fragment_vector_axis<Output>()];
  std::array<std::size_t, Rank> local{};
  auto plane = [&](const auto& plane_coordinates) -> auto {
    auto row = [&]<std::size_t Count>(std::size_t row_begin) -> auto {
      for (std::size_t column = 0; column < columns / nr * nr; column += nr) {
        execute_native_stage_fragment<Count, nr, First, StageCount, Policy, ReductionAxes, InputTuple>(
          output,
          output_tile,
          caches,
          stage,
          coordinates,
          plane_coordinates,
          row_begin,
          column,
          updater
        );
      }
      if constexpr (columns % nr != 0) {
        execute_native_stage_fragment<Count, columns % nr, First, StageCount, Policy, ReductionAxes, InputTuple>(
          output,
          output_tile,
          caches,
          stage,
          coordinates,
          plane_coordinates,
          row_begin,
          columns / nr * nr,
          updater
        );
      }
    };
    for (std::size_t r = 0; r < rows / mr * mr; r += mr) {
      row.template operator()<mr>(r);
    }
    if constexpr (rows % mr != 0) {
      row.template operator()<rows % mr>(rows / mr * mr);
    }
  };
  for_each_native_fragment_plane<0, Output>(extents, local, plane);
}

template <
  bool First,
  class ReductionAxes,
  class Policy,
  class InputTuple,
  class Output,
  class OutputTile,
  class Caches,
  std::size_t Rank,
  class Updater>
auto execute_native_stage_tile(
  const Output& output,
  const OutputTile& output_tile,
  const Caches& caches,
  const native_tile_block<Rank>& stage,
  const std::array<std::size_t, Rank>& coordinates,
  Updater& updater
) -> void {
  constexpr auto order = ordered_native_reduction_axes<ReductionAxes, InputTuple>();
  auto run             = [&]<std::size_t Count>() -> auto {
    execute_native_stage_tile_impl<First, Count, ReductionAxes, Policy, InputTuple>(
      output,
      output_tile,
      caches,
      stage,
      coordinates,
      updater
    );
  };
  switch (stage.extents[order.back()]) {
  case 1:
    run.template operator()<1>();
    break;
  case 2:
    run.template operator()<2>();
    break;
  case 4:
    run.template operator()<4>();
    break;
  default:
    run.template operator()<0>();
    break;
  }
}

// Order output blocks by input reuse. An axis absent from a large input
// should vary quickly, retaining that input across adjacent owned blocks.
template <class Output, class Inputs>
consteval auto native_reuse_output_order() {
  auto order = Output::axes_type::values;
  if constexpr (std::is_same_v<typename native_mapping_traits<Output>::outer_layout_type, std::layout_left>) {
    std::reverse(order.begin(), order.end());
  }
  auto reuse = [](std::size_t axis) -> auto {
    std::size_t bytes = 0;
    [&]<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
      ((bytes += native_binding_carries_axis<std::tuple_element_t<Is, Inputs>>(axis)
                   ? 0
                   : native_binding_tile_element_count<std::tuple_element_t<Is, Inputs>>()
                       * sizeof(typename std::tuple_element_t<Is, Inputs>::value_type)),
       ...);
    }(std::make_index_sequence<std::tuple_size_v<Inputs>>());
    return bytes;
  };
  for (std::size_t i = 1; i < order.size(); ++i) {
    for (std::size_t j = i; j > 0 && reuse(order[j - 1]) > reuse(order[j]); --j) {
      std::swap(order[j - 1], order[j]);
    }
  }
  return order;
}

template <
  class ReductionAxes,
  class Policy = host_native_tiled_schedule_policy,
  class Output,
  class Inputs,
  class Updater,
  std::size_t Rank>
auto host_staged_native_fragment_reduce(
  const Output& output,
  const Inputs& inputs,
  Updater& updater,
  const native_tile_block_shape<Rank>& shape
) -> void {
  using bindings = decltype(std::tuple_cat(std::tuple{output}, inputs));
  constexpr auto extents
    = common_native_tile_extents<Rank, bindings>(std::make_index_sequence<std::tuple_size_v<Inputs> + 1>());
  const auto logical = merge_dynamic_extents<Rank>(
    std::tuple_cat(std::tuple{output}, inputs),
    std::make_index_sequence<std::tuple_size_v<Inputs> + 1>()
  );
  assert_no_aliases(output, inputs, std::make_index_sequence<std::tuple_size_v<Inputs>>());
  assert(shape.valid() && shape.tile_count() <= native_bound_tile_capacity);
  std::array<std::size_t, Rank> counts{};
  bool empty_reduction = false;
  for (std::size_t a = 0; a < Rank; ++a) {
    assert(logical[a] % extents[a] == 0);
    counts[a] = logical[a] / extents[a];
    if (axes_contain<ReductionAxes>(a) && counts[a] == 0) {
      empty_reduction = true;
    }
  }
  // No input tile can be bound in an empty reduction.
  if (empty_reduction) {
    host_scalar_native_tiled_reduce<ReductionAxes>(output, inputs, updater);
    return;
  }
  const auto block_counts        = native_tile_block_counts(counts, shape);
  constexpr auto output_order    = native_reuse_output_order<Output, Inputs>();
  constexpr auto reduction_order = ordered_native_reduction_axes<ReductionAxes, Inputs>();
  std::size_t work_count         = 1;
  for (auto axis : output_order) {
    work_count *= block_counts[axis];
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t work = 0; work < work_count; ++work) {
    std::array<std::size_t, Rank> coordinates{};
    auto linear = work;
    for (std::size_t d = output_order.size(); d > 0; --d) {
      auto axis         = output_order[d - 1];
      coordinates[axis] = linear % block_counts[axis];
      linear /= block_counts[axis];
    }
    auto output_block = make_native_tile_block(coordinates, counts, shape);
    native_bound_tile_block<Output, Rank> output_tiles(output, output_block);
    bool first = true;
    auto visit = [&] -> auto {
      auto stage  = make_native_tile_block(coordinates, counts, shape);
      auto caches = bind_native_stage(inputs, stage, std::make_index_sequence<std::tuple_size_v<Inputs>>());
      auto output_coordinates = stage.begin;
      auto tile               = [&](const auto& current) -> auto {
        if (first) {
          execute_native_stage_tile<true, ReductionAxes, Policy, Inputs>(
            output,
            output_tiles.tile(current),
            caches,
            stage,
            current,
            updater
          );
        } else {
          execute_native_stage_tile<false, ReductionAxes, Policy, Inputs>(
            output,
            output_tiles.tile(current),
            caches,
            stage,
            current,
            updater
          );
        }
      };
      for_each_native_tile_in_block<0, typename Output::axes_type>(stage, output_coordinates, tile);
      first = false;
    };
    auto traverse = [&]<std::size_t Depth>(auto&& self) -> void {
      if constexpr (Depth == ReductionAxes::size) {
        visit();
      } else {
        constexpr auto axis = reduction_order[Depth];
        for (std::size_t k = 0; k < block_counts[axis]; ++k) {
          coordinates[axis] = k;
          self.template operator()<Depth + 1>(self);
        }
      }
    };
    traverse.template operator()<0>(traverse);
  }
}

} // namespace iai::detail

#undef IAI_NATIVE_STAGE_ALWAYS_INLINE
#undef IAI_NATIVE_STAGE_INLINE_CALLBACK
#undef IAI_NATIVE_STAGE_NOINLINE
#endif
