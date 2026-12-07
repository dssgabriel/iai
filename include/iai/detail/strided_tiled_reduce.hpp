// include/iai/detail/strided_tiled_reduce.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_STRIDED_TILED_REDUCE
#define INCLUDED_IAI_DETAIL_STRIDED_TILED_REDUCE

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <layout_tiled/detail/macros.hpp>

#include "layout_tiled_mapping.hpp"
#include "md_reduce.hpp"
#include "native_tiled_reduce.hpp"

namespace iai::detail {

template <class View>
consteval auto is_exact_layout_stride_mdspan() -> bool {
  using view_type = std::remove_cvref_t<View>;
  if constexpr (!requires {
                  typename view_type::layout_type;
                  typename view_type::extents_type;
                  typename view_type::mapping_type;
                }) {
    return false;
  } else {
    return std::same_as<typename view_type::layout_type, std::layout_stride>
           && std::
             same_as<typename view_type::mapping_type, std::layout_stride::mapping<typename view_type::extents_type>>;
  }
}

template <class View>
concept strided_tiled_reduce_view = any_recognized_layout_tiled_mdspan<View> || is_exact_layout_stride_mdspan<View>();

template <class Tuple, std::size_t... Indexes>
consteval auto all_strided_tiled_reduce_views(std::index_sequence<Indexes...>) -> bool {
  return (strided_tiled_reduce_view<typename std::tuple_element_t<Indexes, Tuple>::view_type> && ...);
}

template <class Tuple, std::size_t... Indexes>
consteval auto any_strided_or_tiled_strided_view(std::index_sequence<Indexes...>) -> bool {
  return (
    (recognized_layout_tiled_strided_mdspan<typename std::tuple_element_t<Indexes, Tuple>::view_type>
     || is_exact_layout_stride_mdspan<typename std::tuple_element_t<Indexes, Tuple>::view_type>())
    || ...
  );
}

template <class ReductionAxes, class... Arguments>
consteval auto valid_strided_tiled_reduce_call() -> bool {
  if constexpr (!valid_reduce_call<ReductionAxes, Arguments...>()
                || valid_native_tiled_reduce_call<ReductionAxes, Arguments...>()) {
    return false;
  } else {
    using tuple_type                    = std::tuple<std::remove_cvref_t<Arguments>...>;
    constexpr std::size_t binding_count = sizeof...(Arguments) - 1;
    using binding_indexes               = std::make_index_sequence<binding_count>;
    return all_strided_tiled_reduce_views<tuple_type>(binding_indexes{})
           && any_strided_or_tiled_strided_view<tuple_type>(binding_indexes{});
  }
}

enum class strided_tiled_reduce_path : std::uint8_t {
  affine_strided,
  tiled_aligned,
  direct_fallback,
};

template <std::size_t ProblemRank>
struct strided_tiled_reduce_plan {
  strided_tiled_reduce_path path = strided_tiled_reduce_path::direct_fallback;
  std::array<std::size_t, ProblemRank> extents{};
  std::array<std::size_t, ProblemRank> tile_extents{};
};

template <class View>
[[nodiscard]] auto view_is_globally_strided(const View& view) noexcept -> bool {
  if constexpr (is_exact_layout_stride_mdspan<View>()) {
    return true;
  } else {
    return view.mapping().is_strided();
  }
}

template <class View>
[[nodiscard]] auto view_dim_is_strided(const View& view, const std::size_t dim) noexcept -> bool {
  if constexpr (is_exact_layout_stride_mdspan<View>()) {
    (void)view;
    (void)dim;
    return true;
  } else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_dim_strided(static_cast<typename View::rank_type>(dim));
  } else {
    if (view.mapping().is_strided()) {
      return true;
    }
    const auto t = static_cast<std::size_t>(View::mapping_type::textent(static_cast<typename View::rank_type>(dim)));
    if (t == 1) {
      return true;
    }
    const auto ext = static_cast<std::size_t>(view.extent(dim));
    if (ext <= t) {
      return true;
    }
    const auto ts = static_cast<std::size_t>(View::mapping_type::tstride(static_cast<typename View::rank_type>(dim)));
    const auto os = static_cast<std::size_t>(view.mapping().tile_grid_strides()[dim]);
    return os == t * ts;
  }
}

template <class View>
[[nodiscard]] auto view_dim_is_contiguous_tiled(const View& view, const std::size_t dim) noexcept -> bool {
  if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_dim_strided(static_cast<typename View::rank_type>(dim))
           || view.mapping().is_dim_contiguous_tiled(static_cast<typename View::rank_type>(dim));
  } else {
    (void)view;
    (void)dim;
    return true;
  }
}

template <class View>
[[nodiscard]] auto view_dim_inner_stride(const View& view, const std::size_t dim) noexcept -> std::size_t {
  const auto r = static_cast<typename View::rank_type>(dim);
  if constexpr (is_exact_layout_stride_mdspan<View>()) {
    return static_cast<std::size_t>(view.mapping().stride(r));
  } else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return static_cast<std::size_t>(view.mapping().elem_step(r));
  } else {
    if (view.mapping().is_strided()) {
      return static_cast<std::size_t>(view.mapping().stride(r));
    }
    return static_cast<std::size_t>(View::mapping_type::tstride(r));
  }
}

template <class View>
[[nodiscard]] auto view_dim_tile_extent(const View& view, const std::size_t dim) noexcept -> std::size_t {
  (void)view;
  if constexpr (any_recognized_layout_tiled_mdspan<View>) {
    return any_layout_tiled_mapping_traits<typename View::mapping_type>::tile_extents[dim];
  } else {
    return 0;
  }
}

template <class View>
[[nodiscard]] auto view_dim_tile_phase(const View& view, const std::size_t dim) noexcept -> std::size_t {
  if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return static_cast<std::size_t>(view.mapping().tile_offset(static_cast<typename View::rank_type>(dim)));
  } else {
    (void)view;
    (void)dim;
    return 0;
  }
}

template <std::size_t ProblemRank, class Binding>
[[nodiscard]] auto binding_axis_inner_strides(const Binding& binding) noexcept
  -> std::array<std::size_t, ProblemRank> {
  std::array<std::size_t, ProblemRank> strides{};
  for (std::size_t d = 0; d < Binding::axes_type::size; ++d) {
    strides[Binding::axes_type::values[d]] = view_dim_inner_stride(binding.view(), d);
  }
  return strides;
}

template <std::size_t ProblemRank, class Binding, std::size_t... Dims>
[[nodiscard]] IAI_ALWAYS_INLINE auto binding_offset_at_impl(
  const Binding& binding,
  const std::array<std::size_t, ProblemRank>& coords,
  std::index_sequence<Dims...>
) -> std::size_t {
  using index_type = typename Binding::view_type::index_type;
  return static_cast<std::size_t>(
    binding.view().mapping()(static_cast<index_type>(coords[Binding::axes_type::values[Dims]])...)
  );
}

template <std::size_t ProblemRank, class Binding>
[[nodiscard]] IAI_ALWAYS_INLINE auto
binding_offset_at(const Binding& binding, const std::array<std::size_t, ProblemRank>& coords) -> std::size_t {
  return binding_offset_at_impl<ProblemRank>(binding, coords, std::make_index_sequence<Binding::axes_type::size>{});
}

template <class ReductionAxes, class Output, class InputTuple>
[[nodiscard]] auto plan_strided_tiled_reduce(const Output& output, const InputTuple& inputs) {
  const auto all_bindings     = std::tuple_cat(std::tuple{output}, inputs);
  using all_bindings_type     = decltype(all_bindings);
  constexpr std::size_t count = std::tuple_size_v<all_bindings_type>;
  using binding_indexes       = std::make_index_sequence<count>;
  constexpr std::size_t rank  = problem_rank<ReductionAxes, all_bindings_type>(binding_indexes{});

  strided_tiled_reduce_plan<rank> plan{};
  plan.extents = merge_dynamic_extents<rank>(all_bindings, binding_indexes{});

  bool all_strided = true;
  [&]<std::size_t... Is>(std::index_sequence<Is...>) -> void {
    ((all_strided = all_strided && view_is_globally_strided(std::get<Is>(all_bindings).view())), ...);
  }(binding_indexes{});
  if (all_strided) {
    plan.path = strided_tiled_reduce_path::affine_strided;
    return plan;
  }

  std::array<bool, rank> axis_has_tile{};
  bool compatible            = true;
  const auto inspect_binding = [&]<class Binding>(const Binding& binding) -> void {
    const auto& view = binding.view();
    for (std::size_t d = 0; d < Binding::axes_type::size; ++d) {
      const std::size_t axis = Binding::axes_type::values[d];
      if (view_dim_is_strided(view, d)) {
        continue;
      }
      if (!view_dim_is_contiguous_tiled(view, d) || view_dim_tile_phase(view, d) != 0) {
        compatible = false;
        return;
      }
      const std::size_t t = view_dim_tile_extent(view, d);
      if (t == 0 || (plan.extents[axis] % t) != 0) {
        compatible = false;
        return;
      }
      if (!axis_has_tile[axis]) {
        axis_has_tile[axis]     = true;
        plan.tile_extents[axis] = t;
      } else if (plan.tile_extents[axis] != t) {
        compatible = false;
        return;
      }
    }
  };
  [&]<std::size_t... Is>(std::index_sequence<Is...>) -> void {
    (inspect_binding(std::get<Is>(all_bindings)), ...);
  }(binding_indexes{});

  if (!compatible) {
    plan.path = strided_tiled_reduce_path::direct_fallback;
    return plan;
  }

  for (std::size_t axis = 0; axis < rank; ++axis) {
    if (!axis_has_tile[axis]) {
      plan.tile_extents[axis] = std::max(std::size_t{1}, std::min(plan.extents[axis], std::size_t{32}));
    }
  }
  plan.path = strided_tiled_reduce_path::tiled_aligned;
  return plan;
}

template <class ReductionAxes, class Output, class InputTuple>
[[nodiscard]] auto inspect_strided_tiled_reduce_path(const Output& output, const InputTuple& inputs)
  -> strided_tiled_reduce_path {
  return plan_strided_tiled_reduce<ReductionAxes>(output, inputs).path;
}

template <class Binding, std::size_t ProblemRank>
struct affine_reduce_operand {
  using element_type  = typename Binding::view_type::element_type;
  using accessor_type = typename Binding::view_type::accessor_type;

  accessor_type accessor;                               // NOLINT(misc-non-private-member-variables-in-classes)
  typename Binding::view_type::data_handle_type handle; // NOLINT(misc-non-private-member-variables-in-classes)
  std::size_t origin{};                                 // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, ProblemRank> strides{};       // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] IAI_ALWAYS_INLINE auto at(const std::size_t offset) const -> decltype(auto) {
    return accessor.access(handle, origin + offset);
  }
};

template <std::size_t Depth, class OutputAxes, std::size_t ProblemRank, class Output, class OutputOp>
void init_affine_output_box(
  const Output& output,
  const OutputOp& out_op,
  const std::array<std::size_t, ProblemRank>& lengths,
  const std::size_t offset = 0
) {
  constexpr std::size_t axis = OutputAxes::values[Depth];
  const std::size_t len      = lengths[axis];
  const std::size_t stride   = out_op.strides[axis];
  if constexpr (Depth + 1 == OutputAxes::size) {
    for (std::size_t i = 0; i < len; ++i) {
      out_op.at(offset + i * stride) = static_cast<typename Output::value_type>(output.identity());
    }
  } else {
    for (std::size_t i = 0; i < len; ++i) {
      init_affine_output_box<Depth + 1, OutputAxes>(output, out_op, lengths, offset + i * stride);
    }
  }
}

template <
  std::size_t RedDepth,
  class ReductionAxes,
  std::size_t ProblemRank,
  class OutputOp,
  class InputOpTuple,
  class Updater,
  std::size_t... InputIndexes>
IAI_ALWAYS_INLINE void reduce_affine_inner_simd_row(
  const OutputOp& out_op,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, ProblemRank>& lengths,
  const std::size_t fast_out_axis,
  const std::size_t out_base,
  const std::array<std::size_t, sizeof...(InputIndexes)>& in_bases,
  Updater& updater,
  std::index_sequence<InputIndexes...>
) {
  constexpr std::size_t red_axis = ReductionAxes::values[RedDepth];
  const std::size_t red_len      = lengths[red_axis];
  if constexpr (RedDepth + 1 == ReductionAxes::size) {
    const std::size_t fast_len = lengths[fast_out_axis];
    for (std::size_t r = 0; r < red_len; ++r) {
      const std::array<std::size_t, sizeof...(InputIndexes)> row_in_bases{
        (in_bases[InputIndexes] + r * std::get<InputIndexes>(in_ops).strides[red_axis])...
      };
      const std::array<std::size_t, sizeof...(InputIndexes)> row_in_strides{
        std::get<InputIndexes>(in_ops).strides[fast_out_axis]...
      };
#if defined(_OPENMP)
#pragma omp simd
#endif
      for (std::size_t j = 0; j < fast_len; ++j) {
        auto acc = out_op.at(out_base + j);
        std::invoke(
          updater,
          acc,
          std::as_const(
            std::get<InputIndexes>(in_ops).at(row_in_bases[InputIndexes] + j * row_in_strides[InputIndexes])
          )...
        );
        out_op.at(out_base + j) = acc;
      }
    }
  } else {
    for (std::size_t r = 0; r < red_len; ++r) {
      const std::array<std::size_t, sizeof...(InputIndexes)> next_in_bases{
        (in_bases[InputIndexes] + r * std::get<InputIndexes>(in_ops).strides[red_axis])...
      };
      reduce_affine_inner_simd_row<RedDepth + 1, ReductionAxes>(
        out_op,
        in_ops,
        lengths,
        fast_out_axis,
        out_base,
        next_in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    }
  }
}

template <
  std::size_t OutDepth,
  class OutputAxes,
  class ReductionAxes,
  std::size_t ProblemRank,
  class OutputOp,
  class InputOpTuple,
  class Updater,
  std::size_t... InputIndexes>
void reduce_affine_outer_simd(
  const OutputOp& out_op,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, ProblemRank>& lengths,
  const std::size_t fast_out_axis,
  const std::size_t out_base,
  const std::array<std::size_t, sizeof...(InputIndexes)>& in_bases,
  Updater& updater,
  std::index_sequence<InputIndexes...>
) {
  constexpr std::size_t axis = OutputAxes::values[OutDepth];
  if (axis == fast_out_axis) {
    if constexpr (OutDepth + 1 == OutputAxes::size) {
      reduce_affine_inner_simd_row<0, ReductionAxes>(
        out_op,
        in_ops,
        lengths,
        fast_out_axis,
        out_base,
        in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    } else {
      reduce_affine_outer_simd<OutDepth + 1, OutputAxes, ReductionAxes>(
        out_op,
        in_ops,
        lengths,
        fast_out_axis,
        out_base,
        in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    }
  } else {
    const std::size_t len        = lengths[axis];
    const std::size_t out_stride = out_op.strides[axis];
    for (std::size_t i = 0; i < len; ++i) {
      const std::array<std::size_t, sizeof...(InputIndexes)> next_in_bases{
        (in_bases[InputIndexes] + i * std::get<InputIndexes>(in_ops).strides[axis])...
      };
      if constexpr (OutDepth + 1 == OutputAxes::size) {
        reduce_affine_inner_simd_row<0, ReductionAxes>(
          out_op,
          in_ops,
          lengths,
          fast_out_axis,
          out_base + i * out_stride,
          next_in_bases,
          updater,
          std::index_sequence<InputIndexes...>{}
        );
      } else {
        reduce_affine_outer_simd<OutDepth + 1, OutputAxes, ReductionAxes>(
          out_op,
          in_ops,
          lengths,
          fast_out_axis,
          out_base + i * out_stride,
          next_in_bases,
          updater,
          std::index_sequence<InputIndexes...>{}
        );
      }
    }
  }
}

template <
  std::size_t RedDepth,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Accumulator,
  class InputOpTuple,
  class Updater,
  std::size_t... InputIndexes>
IAI_ALWAYS_INLINE void reduce_affine_scalar_point(
  Accumulator& acc,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, ProblemRank>& lengths,
  const std::array<std::size_t, sizeof...(InputIndexes)>& in_bases,
  Updater& updater,
  std::index_sequence<InputIndexes...>
) {
  constexpr std::size_t red_axis = ReductionAxes::values[RedDepth];
  const std::size_t red_len      = lengths[red_axis];
  if constexpr (RedDepth + 1 == ReductionAxes::size) {
    const std::array<std::size_t, sizeof...(InputIndexes)> red_strides{
      std::get<InputIndexes>(in_ops).strides[red_axis]...
    };
    for (std::size_t r = 0; r < red_len; ++r) {
      std::invoke(
        updater,
        acc,
        std::as_const(std::get<InputIndexes>(in_ops).at(in_bases[InputIndexes] + r * red_strides[InputIndexes]))...
      );
    }
  } else {
    for (std::size_t r = 0; r < red_len; ++r) {
      const std::array<std::size_t, sizeof...(InputIndexes)> next_in_bases{
        (in_bases[InputIndexes] + r * std::get<InputIndexes>(in_ops).strides[red_axis])...
      };
      reduce_affine_scalar_point<RedDepth + 1, ReductionAxes>(
        acc,
        in_ops,
        lengths,
        next_in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    }
  }
}

template <
  std::size_t OutDepth,
  class OutputAxes,
  class ReductionAxes,
  std::size_t ProblemRank,
  class OutputOp,
  class InputOpTuple,
  class Updater,
  std::size_t... InputIndexes>
void reduce_affine_outer_scalar(
  const OutputOp& out_op,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, ProblemRank>& lengths,
  const std::size_t out_base,
  const std::array<std::size_t, sizeof...(InputIndexes)>& in_bases,
  Updater& updater,
  std::index_sequence<InputIndexes...>
) {
  constexpr std::size_t axis   = OutputAxes::values[OutDepth];
  const std::size_t len        = lengths[axis];
  const std::size_t out_stride = out_op.strides[axis];
  for (std::size_t i = 0; i < len; ++i) {
    const std::array<std::size_t, sizeof...(InputIndexes)> next_in_bases{
      (in_bases[InputIndexes] + i * std::get<InputIndexes>(in_ops).strides[axis])...
    };
    if constexpr (OutDepth + 1 == OutputAxes::size) {
      auto acc = out_op.at(out_base + i * out_stride);
      reduce_affine_scalar_point<0, ReductionAxes>(
        acc,
        in_ops,
        lengths,
        next_in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
      out_op.at(out_base + i * out_stride) = acc;
    } else {
      reduce_affine_outer_scalar<OutDepth + 1, OutputAxes, ReductionAxes>(
        out_op,
        in_ops,
        lengths,
        out_base + i * out_stride,
        next_in_bases,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    }
  }
}

template <class InputOpTuple, std::size_t... Is>
consteval auto all_default_affine_accessors(std::index_sequence<Is...>) -> bool {
  return (
    std::same_as<
      typename std::tuple_element_t<Is, InputOpTuple>::accessor_type,
      std::default_accessor<typename std::tuple_element_t<Is, InputOpTuple>::element_type>>
    && ...
  );
}

template <
  class ReductionAxes,
  std::size_t ProblemRank,
  class Output,
  class OutputOp,
  class InputOpTuple,
  class Updater>
void execute_affine_reduce_box(
  const OutputOp& out_op,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, ProblemRank>& lengths,
  Updater& updater
) {
  constexpr std::size_t input_count = std::tuple_size_v<InputOpTuple>;
  const std::array<std::size_t, input_count> zero_bases{};

  constexpr bool simd_candidate
    = std::is_arithmetic_v<typename Output::value_type>
      && all_default_affine_accessors<InputOpTuple>(std::make_index_sequence<input_count>{})
      && std::same_as<
        typename Output::view_type::accessor_type,
        std::default_accessor<typename Output::view_type::element_type>>;
  if constexpr (simd_candidate) {
    std::size_t fast_out_axis = ProblemRank;
    for (const std::size_t axis : Output::axes_type::values) {
      if (out_op.strides[axis] == 1 && lengths[axis] > 1) {
        fast_out_axis = axis;
        break;
      }
    }
    if (fast_out_axis != ProblemRank) {
      reduce_affine_outer_simd<0, typename Output::axes_type, ReductionAxes>(
        out_op,
        in_ops,
        lengths,
        fast_out_axis,
        0,
        zero_bases,
        updater,
        std::make_index_sequence<input_count>{}
      );
      return;
    }
  }
  reduce_affine_outer_scalar<0, typename Output::axes_type, ReductionAxes>(
    out_op,
    in_ops,
    lengths,
    0,
    zero_bases,
    updater,
    std::make_index_sequence<input_count>{}
  );
}

template <class ReductionAxes, std::size_t ProblemRank, class Output, class InputTuple, class Updater>
void host_affine_strided_reduce(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, ProblemRank>& extents,
  Updater& updater
) {
  constexpr std::size_t input_count = std::tuple_size_v<InputTuple>;
  std::size_t output_count          = 1;
  for (const std::size_t axis : Output::axes_type::values) {
    output_count *= extents[axis];
  }
  if (output_count == 0) {
    return;
  }

  const auto out_strides = binding_axis_inner_strides<ProblemRank>(output);
  const auto in_ops      = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
    return std::tuple{affine_reduce_operand<std::tuple_element_t<Is, InputTuple>, ProblemRank>{
      std::get<Is>(inputs).view().accessor(),
      std::get<Is>(inputs).view().data_handle(),
      0,
      binding_axis_inner_strides<ProblemRank>(std::get<Is>(inputs))
    }...};
  }(std::make_index_sequence<input_count>{});
  const affine_reduce_operand<Output, ProblemRank>
    out_op{output.view().accessor(), output.view().data_handle(), 0, out_strides};

  std::size_t reduction_count = 1;
  for (const std::size_t axis : ReductionAxes::values) {
    reduction_count *= extents[axis];
  }

  // Parallelize over output elements (row/slice slices when rank > 1).
  if constexpr (Output::axes_type::size == 1) {
    constexpr std::size_t out_axis = Output::axes_type::values[0];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t i = 0; i < extents[out_axis]; ++i) {
      const std::size_t out_offset = i * out_strides[out_axis];
      auto acc                     = [&] -> typename Output::value_type {
        if constexpr (Output::is_inout) {
          return static_cast<typename Output::value_type>(out_op.at(out_offset));
        } else {
          return static_cast<typename Output::value_type>(output.identity());
        }
      }();
      if (reduction_count > 0) {
        const std::array<std::size_t, input_count> in_bases
          = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> std::array<std::size_t, input_count> {
          return {(i * std::get<Is>(in_ops).strides[out_axis])...};
        }(std::make_index_sequence<input_count>{});
        reduce_affine_scalar_point<0, ReductionAxes>(
          acc,
          in_ops,
          extents,
          in_bases,
          updater,
          std::make_index_sequence<input_count>{}
        );
      }
      out_op.at(out_offset) = acc;
    }
  } else {
    constexpr std::size_t outer_axis = Output::axes_type::values[0];
    const std::size_t outer_extent   = extents[outer_axis];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t outer_idx = 0; outer_idx < outer_extent; ++outer_idx) {
      auto slice_lengths        = extents;
      slice_lengths[outer_axis] = 1;
      auto slice_out            = out_op;
      slice_out.origin          = outer_idx * out_strides[outer_axis];
      if constexpr (!Output::is_inout) {
        init_affine_output_box<0, typename Output::axes_type>(output, slice_out, slice_lengths);
      }
      if (reduction_count > 0) {
        auto slice_in = in_ops;
        [&]<std::size_t... Is>(std::index_sequence<Is...>) -> void {
          ((std::get<Is>(slice_in).origin = outer_idx * std::get<Is>(slice_in).strides[outer_axis]), ...);
        }(std::make_index_sequence<input_count>{});
        execute_affine_reduce_box<ReductionAxes, ProblemRank, Output>(slice_out, slice_in, slice_lengths, updater);
      }
    }
  }
}

template <class ReductionAxes, std::size_t ProblemRank, class Output, class InputTuple, class Updater>
void host_tiled_strided_reduce(
  const Output& output,
  const InputTuple& inputs,
  const strided_tiled_reduce_plan<ProblemRank>& plan,
  Updater& updater
) {
  constexpr std::size_t input_count = std::tuple_size_v<InputTuple>;
  for (const std::size_t axis : Output::axes_type::values) {
    if (plan.extents[axis] == 0) {
      return;
    }
  }

  std::array<std::size_t, ProblemRank> tile_counts{};
  for (std::size_t axis = 0; axis < ProblemRank; ++axis) {
    if (plan.extents[axis] == 0) {
      tile_counts[axis] = 0;
    } else {
      tile_counts[axis] = (plan.extents[axis] - 1) / plan.tile_extents[axis] + 1;
    }
  }

  std::size_t output_tile_count = 1;
  for (const std::size_t axis : Output::axes_type::values) {
    output_tile_count *= tile_counts[axis];
  }
  std::size_t reduction_tile_count = 1;
  for (const std::size_t axis : ReductionAxes::values) {
    reduction_tile_count *= tile_counts[axis];
  }

  const auto out_strides = binding_axis_inner_strides<ProblemRank>(output);
  const auto in_strides  = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
    return std::array<std::array<std::size_t, ProblemRank>, input_count>{
      binding_axis_inner_strides<ProblemRank>(std::get<Is>(inputs))...
    };
  }(std::make_index_sequence<input_count>{});

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t out_item = 0; out_item < output_tile_count; ++out_item) {
    std::array<std::size_t, ProblemRank> u_begin{};
    std::array<std::size_t, ProblemRank> box_len{};
    std::size_t residue = out_item;
    for (std::size_t pos = Output::axes_type::size; pos > 0; --pos) {
      const std::size_t axis = Output::axes_type::values[pos - 1];
      const std::size_t tid  = residue % tile_counts[axis];
      residue /= tile_counts[axis];
      const std::size_t t  = plan.tile_extents[axis];
      const std::size_t lo = tid * t;
      const std::size_t hi = std::min(plan.extents[axis], lo + t);
      u_begin[axis]        = lo;
      box_len[axis]        = hi - lo;
    }

    const affine_reduce_operand<Output, ProblemRank> out_op{
      output.view().accessor(),
      output.view().data_handle(),
      binding_offset_at<ProblemRank>(output, u_begin),
      out_strides
    };
    if constexpr (!Output::is_inout) {
      init_affine_output_box<0, typename Output::axes_type>(output, out_op, box_len);
    }

    for (std::size_t red_item = 0; red_item < reduction_tile_count; ++red_item) {
      auto red_begin    = u_begin;
      auto red_len      = box_len;
      std::size_t r_res = red_item;
      for (std::size_t pos = ReductionAxes::size; pos > 0; --pos) {
        const std::size_t axis = ReductionAxes::values[pos - 1];
        const std::size_t tid  = r_res % tile_counts[axis];
        r_res /= tile_counts[axis];
        const std::size_t t  = plan.tile_extents[axis];
        const std::size_t lo = tid * t;
        const std::size_t hi = std::min(plan.extents[axis], lo + t);
        red_begin[axis]      = lo;
        red_len[axis]        = hi - lo;
      }

      const auto in_ops = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> auto {
        return std::tuple{affine_reduce_operand<std::tuple_element_t<Is, InputTuple>, ProblemRank>{
          std::get<Is>(inputs).view().accessor(),
          std::get<Is>(inputs).view().data_handle(),
          binding_offset_at<ProblemRank>(std::get<Is>(inputs), red_begin),
          in_strides[Is]
        }...};
      }(std::make_index_sequence<input_count>{});

      execute_affine_reduce_box<ReductionAxes, ProblemRank, Output>(out_op, in_ops, red_len, updater);
    }
  }
}

template <
  std::size_t RedDepth,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Accumulator,
  class InputTuple,
  class Updater,
  std::size_t... InputIndexes>
void direct_reduce_point_loop(
  Accumulator& acc,
  const InputTuple& inputs,
  const std::array<std::size_t, ProblemRank>& extents,
  std::array<std::size_t, ProblemRank>& coords,
  Updater& updater,
  std::index_sequence<InputIndexes...>
) {
  constexpr std::size_t axis = ReductionAxes::values[RedDepth];
  for (std::size_t i = 0; i < extents[axis]; ++i) {
    coords[axis] = i;
    if constexpr (RedDepth + 1 == ReductionAxes::size) {
      std::invoke(
        updater,
        acc,
        std::as_const(
          std::get<InputIndexes>(inputs).view().accessor().access(
            std::get<InputIndexes>(inputs).view().data_handle(),
            binding_offset_at<ProblemRank>(std::get<InputIndexes>(inputs), coords)
          )
        )...
      );
    } else {
      direct_reduce_point_loop<RedDepth + 1, ReductionAxes>(
        acc,
        inputs,
        extents,
        coords,
        updater,
        std::index_sequence<InputIndexes...>{}
      );
    }
  }
}

template <class ReductionAxes, std::size_t ProblemRank, class Output, class InputTuple, class Updater>
void host_direct_strided_reduce(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, ProblemRank>& extents,
  Updater& updater
) {
  constexpr std::size_t input_count = std::tuple_size_v<InputTuple>;
  std::size_t output_count          = 1;
  for (const std::size_t axis : Output::axes_type::values) {
    output_count *= extents[axis];
  }
  if (output_count == 0) {
    return;
  }

  std::size_t reduction_count = 1;
  for (const std::size_t axis : ReductionAxes::values) {
    reduction_count *= extents[axis];
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t out_item = 0; out_item < output_count; ++out_item) {
    std::array<std::size_t, ProblemRank> coords{};
    std::size_t residue = out_item;
    for (std::size_t pos = Output::axes_type::size; pos > 0; --pos) {
      const std::size_t axis = Output::axes_type::values[pos - 1];
      coords[axis]           = residue % extents[axis];
      residue /= extents[axis];
    }
    const std::size_t out_offset = binding_offset_at<ProblemRank>(output, coords);
    auto acc                     = [&] -> typename Output::value_type {
      if constexpr (Output::is_inout) {
        return static_cast<typename Output::value_type>(
          output.view().accessor().access(output.view().data_handle(), out_offset)
        );
      } else {
        return static_cast<typename Output::value_type>(output.identity());
      }
    }();
    if (reduction_count > 0) {
      direct_reduce_point_loop<0, ReductionAxes>(
        acc,
        inputs,
        extents,
        coords,
        updater,
        std::make_index_sequence<input_count>{}
      );
    }
    output.view().accessor().access(output.view().data_handle(), out_offset) = acc;
  }
}

template <class ReductionAxes, class ArgumentTuple, std::size_t... InputIndexes>
void dispatch_strided_tiled_reduce(ArgumentTuple& arguments, std::index_sequence<InputIndexes...>) {
  constexpr std::size_t argument_count = std::tuple_size_v<std::remove_reference_t<ArgumentTuple>>;
  const auto& output                   = std::get<0>(arguments);
  const auto inputs                    = std::tuple{std::get<InputIndexes + 1>(arguments)...};
  auto&& updater                       = std::get<argument_count - 1>(arguments);

  assert_no_aliases(output, inputs, std::make_index_sequence<sizeof...(InputIndexes)>{});

  const auto plan = plan_strided_tiled_reduce<ReductionAxes>(output, inputs);
  switch (plan.path) {
  case strided_tiled_reduce_path::affine_strided:
    host_affine_strided_reduce<ReductionAxes>(output, inputs, plan.extents, updater);
    return;
  case strided_tiled_reduce_path::tiled_aligned:
    host_tiled_strided_reduce<ReductionAxes>(output, inputs, plan, updater);
    return;
  case strided_tiled_reduce_path::direct_fallback:
    host_direct_strided_reduce<ReductionAxes>(output, inputs, plan.extents, updater);
    return;
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_STRIDED_TILED_REDUCE
