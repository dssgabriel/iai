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

#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <layout_tiled/detail/macros.hpp>

#include "layout_tiled_mapping.hpp"
#include "md_reduce.hpp"
#include "native_tiled_execution_policy.hpp"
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
  tiled_peel_body_remainder,
  direct_fallback,
};

template <std::size_t ProblemRank>
struct strided_tiled_reduce_plan {
  strided_tiled_reduce_path path = strided_tiled_reduce_path::direct_fallback;
  std::array<std::size_t, ProblemRank> extents{};
  std::array<std::size_t, ProblemRank> tile_extents{};
  std::array<std::size_t, ProblemRank> phases{};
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
      if (!view_dim_is_contiguous_tiled(view, d)) {
        compatible = false;
        return;
      }
      if (view_dim_is_strided(view, d)) {
        continue;
      }
      const std::size_t t = view_dim_tile_extent(view, d);
      const std::size_t p = view_dim_tile_phase(view, d);
      if (t == 0) {
        compatible = false;
        return;
      }
      if (!axis_has_tile[axis]) {
        axis_has_tile[axis]     = true;
        plan.tile_extents[axis] = t;
        plan.phases[axis]       = p;
      } else if (plan.tile_extents[axis] != t || plan.phases[axis] != p) {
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

  bool all_aligned = true;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    if (!axis_has_tile[axis]) {
      plan.tile_extents[axis] = std::max(std::size_t{1}, std::min(plan.extents[axis], std::size_t{32}));
      plan.phases[axis]       = 0;
    } else if (plan.phases[axis] != 0 || (plan.extents[axis] % plan.tile_extents[axis]) != 0) {
      all_aligned = false;
    }
  }
  plan.path
    = all_aligned ? strided_tiled_reduce_path::tiled_aligned : strided_tiled_reduce_path::tiled_peel_body_remainder;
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
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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

template <class InputTuple, std::size_t... Is>
consteval auto all_strided_fragment_inputs(std::index_sequence<Is...>) -> bool {
  return (
    (std::is_arithmetic_v<typename std::tuple_element_t<Is, InputTuple>::value_type>
     && std::same_as<
       typename std::tuple_element_t<Is, InputTuple>::view_type::accessor_type,
       std::default_accessor<typename std::tuple_element_t<Is, InputTuple>::view_type::element_type>>)
    && ...
  );
}

template <class Output, class InputTuple>
consteval auto strided_fragment_types_eligible() -> bool {
  return std::is_arithmetic_v<typename Output::value_type>
         && std::same_as<
           typename Output::view_type::accessor_type,
           std::default_accessor<typename Output::view_type::element_type>>
         && all_strided_fragment_inputs<InputTuple>(std::make_index_sequence<std::tuple_size_v<InputTuple>>{});
}

template <class Output, class Policy = host_native_tiled_schedule_policy>
struct strided_fragment_shape {
  using policy                      = native_fragment_policy<Policy>;
  static constexpr std::size_t rows = Output::axes_type::size > 1 ? policy::FRAGMENT_ROWS : 1;
  static constexpr std::size_t lanes
    = std::max<std::size_t>(1, policy::VECTOR_BYTES / sizeof(typename Output::value_type));
  static constexpr std::size_t columns = policy::FRAGMENT_VECTORS * lanes;
};

template <class Function, std::size_t... Indexes>
IAI_ALWAYS_INLINE auto strided_static_for_impl(Function& function, std::index_sequence<Indexes...>) -> void {
  (function.template operator()<Indexes>(), ...);
}

template <std::size_t Count, class Function>
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
IAI_ALWAYS_INLINE auto strided_static_for(Function&& function) -> void {
  strided_static_for_impl(function, std::make_index_sequence<Count>{});
}

template <std::size_t SimdAxis, class InputTuple, std::size_t ProblemRank, std::size_t... Is>
[[nodiscard]] auto strided_inputs_compatible_with_simd_axis(
  const std::array<std::array<std::size_t, ProblemRank>, sizeof...(Is)>& in_strides,
  std::index_sequence<Is...>
) noexcept -> bool {
  return (
    (dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(SimdAxis)
       == std::tuple_element_t<Is, InputTuple>::axes_type::size
     || in_strides[Is][SimdAxis] == 1)
    && ...
  );
}

template <
  std::size_t RedDepth,
  std::size_t Rows,
  std::size_t Columns,
  std::size_t SimdAxis,
  std::size_t RowAxis,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Value,
  class InputTuple,
  class InPtrTuple,
  class Updater,
  std::size_t... Is>
IAI_ALWAYS_INLINE auto strided_fragment_reduce_elements(
  std::array<std::array<Value, Columns>, Rows>& fragment,
  const InPtrTuple& in_ptrs,
  const std::array<std::array<std::size_t, ProblemRank>, sizeof...(Is)>& in_strides,
  const std::array<std::size_t, ProblemRank>& red_len,
  Updater& updater,
  std::index_sequence<Is...>
) -> void {
  constexpr std::size_t red_axis = ReductionAxes::values[RedDepth];
  const std::size_t len          = red_len[red_axis];
  if constexpr (RedDepth + 1 == ReductionAxes::size) {
    const std::array<std::size_t, sizeof...(Is)> red_step{in_strides[Is][red_axis]...};
    const std::array<std::size_t, sizeof...(Is)> row_step{
      (dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(RowAxis)
           < std::tuple_element_t<Is, InputTuple>::axes_type::size
         ? in_strides[Is][RowAxis]
         : std::size_t{0})...
    };
    const auto update_step = [&](const std::size_t r) IAI_ALWAYS_INLINE_ATTR -> void {
      const auto step_ptrs = std::tuple{(std::get<Is>(in_ptrs) + r * red_step[Is])...};
      strided_static_for<Rows>([&]<std::size_t Row>() IAI_ALWAYS_INLINE_ATTR -> void {
        const auto row_ptrs = std::tuple{
          (dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(RowAxis)
               < std::tuple_element_t<Is, InputTuple>::axes_type::size
             ? std::get<Is>(step_ptrs) + Row * row_step[Is]
             : std::get<Is>(step_ptrs))...
        };
        strided_static_for<Columns>([&]<std::size_t Col>() IAI_ALWAYS_INLINE_ATTR -> void {
          std::invoke(
            updater,
            fragment[Row][Col],
            std::as_const(
              std::get<Is>(
                row_ptrs
              )[dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(SimdAxis)
                    < std::tuple_element_t<Is, InputTuple>::axes_type::size
                  ? Col
                  : std::size_t{0}]
            )...
          );
        });
      });
    };
    std::size_t r = 0;
    for (; r + 2 <= len; r += 2) {
      update_step(r);
      update_step(r + 1);
    }
    if (r < len) {
      update_step(r);
    }
  } else {
    for (std::size_t r = 0; r < len; ++r) {
      const auto next_ptrs = std::tuple{(std::get<Is>(in_ptrs) + r * in_strides[Is][red_axis])...};
      strided_fragment_reduce_elements<
        RedDepth + 1,
        Rows,
        Columns,
        SimdAxis,
        RowAxis,
        ReductionAxes,
        ProblemRank,
        Value,
        InputTuple>(fragment, next_ptrs, in_strides, red_len, updater, std::index_sequence<Is...>{});
    }
  }
}

template <
  std::size_t RedDepth,
  std::size_t Rows,
  std::size_t Columns,
  std::size_t SimdAxis,
  std::size_t RowAxis,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Value,
  class InputTuple,
  class Updater,
  std::size_t... Is>
IAI_ALWAYS_INLINE auto strided_fragment_reduce_tiles(
  std::array<std::array<Value, Columns>, Rows>& fragment,
  const InputTuple& inputs,
  const std::array<std::array<std::size_t, ProblemRank>, sizeof...(Is)>& in_strides,
  const std::array<std::size_t, ProblemRank>& tile_counts,
  const strided_tiled_reduce_plan<ProblemRank>& plan,
  std::array<std::size_t, ProblemRank>& red_begin,
  std::array<std::size_t, ProblemRank>& red_len,
  const std::size_t row_begin,
  const std::size_t col_begin,
  Updater& updater,
  std::index_sequence<Is...>
) -> void {
  constexpr std::size_t axis = ReductionAxes::values[RedDepth];
  const std::size_t count    = tile_counts[axis];
  const std::size_t t        = plan.tile_extents[axis];
  const std::size_t phase    = plan.phases[axis];
  const std::size_t ext      = plan.extents[axis];
  for (std::size_t tid = 0; tid < count; ++tid) {
    const std::size_t v_lo = std::max(phase, tid * t);
    const std::size_t v_hi = std::min(phase + ext, (tid + 1) * t);
    red_begin[axis]        = v_lo - phase;
    red_len[axis]          = v_hi - v_lo;
    if constexpr (RedDepth + 1 == ReductionAxes::size) {
      const auto in_ptrs = std::tuple{(
        std::get<Is>(inputs).view().data_handle() + binding_offset_at<ProblemRank>(std::get<Is>(inputs), red_begin)
        + (dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(RowAxis) < std::tuple_element_t<Is, InputTuple>::axes_type::size ? row_begin * in_strides[Is][RowAxis] : std::size_t{0})
        + (dimension_for_axis<std::tuple_element_t<Is, InputTuple>>(SimdAxis) < std::tuple_element_t<Is, InputTuple>::axes_type::size ? col_begin : std::size_t{0})
      )...};
      strided_fragment_reduce_elements<
        0,
        Rows,
        Columns,
        SimdAxis,
        RowAxis,
        ReductionAxes,
        ProblemRank,
        Value,
        InputTuple>(fragment, in_ptrs, in_strides, red_len, updater, std::index_sequence<Is...>{});
    } else {
      strided_fragment_reduce_tiles<RedDepth + 1, Rows, Columns, SimdAxis, RowAxis, ReductionAxes>(
        fragment,
        inputs,
        in_strides,
        tile_counts,
        plan,
        red_begin,
        red_len,
        row_begin,
        col_begin,
        updater,
        std::index_sequence<Is...>{}
      );
    }
  }
}

template <
  std::size_t Rows,
  std::size_t Columns,
  std::size_t SimdAxis,
  std::size_t RowAxis,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Output,
  class InputTuple,
  class Updater>
#if defined(__clang__)
IAI_NOINLINE
#else
IAI_ALWAYS_INLINE
#endif
  auto
  execute_strided_fragment_block(
#if defined(__GNUC__) || defined(__clang__)
    typename Output::value_type* __restrict out_ptr,
#else
    typename Output::value_type* out_ptr,
#endif
    const std::size_t out_row_stride,
    const std::size_t row_begin,
    const std::size_t col_begin,
    const Output& output,
    const InputTuple& inputs,
    const std::array<std::array<std::size_t, ProblemRank>, std::tuple_size_v<InputTuple>>& in_strides,
    const std::array<std::size_t, ProblemRank>& tile_counts,
    const strided_tiled_reduce_plan<ProblemRank>& plan,
    std::array<std::size_t, ProblemRank> plane_u_begin,
    Updater& updater
  ) -> void {
  using value_type                  = typename Output::value_type;
  constexpr std::size_t input_count = std::tuple_size_v<InputTuple>;
  std::array<std::array<value_type, Columns>, Rows> fragment;

  strided_static_for<Rows>([&]<std::size_t Row>() IAI_ALWAYS_INLINE_ATTR -> void {
    strided_static_for<Columns>([&]<std::size_t Col>() IAI_ALWAYS_INLINE_ATTR -> void {
      if constexpr (Output::is_inout) {
        fragment[Row][Col] = out_ptr[(row_begin + Row) * out_row_stride + (col_begin + Col)];
      } else {
        fragment[Row][Col] = static_cast<value_type>(output.identity());
      }
    });
  });

  std::array<std::size_t, ProblemRank> red_len{};
  strided_fragment_reduce_tiles<0, Rows, Columns, SimdAxis, RowAxis, ReductionAxes>(
    fragment,
    inputs,
    in_strides,
    tile_counts,
    plan,
    plane_u_begin,
    red_len,
    row_begin,
    col_begin,
    updater,
    std::make_index_sequence<input_count>{}
  );

  strided_static_for<Rows>([&]<std::size_t Row>() IAI_ALWAYS_INLINE_ATTR -> void {
    strided_static_for<Columns>([&]<std::size_t Col>() IAI_ALWAYS_INLINE_ATTR -> void {
      out_ptr[(row_begin + Row) * out_row_stride + (col_begin + Col)] = fragment[Row][Col];
    });
  });
}

template <
  std::size_t PlaneDepth,
  std::size_t SimdAxis,
  std::size_t RowAxis,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Output,
  class InputTuple,
  class Updater>
auto execute_strided_fragment_planes(
  typename Output::value_type* out_ptr,
  const std::array<std::size_t, ProblemRank>& out_strides,
  const std::array<std::size_t, ProblemRank>& box_len,
  std::array<std::size_t, ProblemRank>& plane_u_begin,
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::array<std::size_t, ProblemRank>, std::tuple_size_v<InputTuple>>& in_strides,
  const std::array<std::size_t, ProblemRank>& tile_counts,
  const strided_tiled_reduce_plan<ProblemRank>& plan,
  Updater& updater
) -> void {
  if constexpr (PlaneDepth == Output::axes_type::size) {
    using shape                      = strided_fragment_shape<Output>;
    constexpr std::size_t rows       = shape::rows;
    constexpr std::size_t columns    = shape::columns;
    const std::size_t col_len        = box_len[SimdAxis];
    const std::size_t row_len        = Output::axes_type::size > 1 ? box_len[RowAxis] : std::size_t{1};
    const std::size_t out_row_stride = Output::axes_type::size > 1 ? out_strides[RowAxis] : std::size_t{0};

    std::size_t row = 0;
    if constexpr (rows > 1) {
      for (; row + rows <= row_len; row += rows) {
        std::size_t col = 0;
        for (; col + columns <= col_len; col += columns) {
          execute_strided_fragment_block<rows, columns, SimdAxis, RowAxis, ReductionAxes>(
            out_ptr,
            out_row_stride,
            row,
            col,
            output,
            inputs,
            in_strides,
            tile_counts,
            plan,
            plane_u_begin,
            updater
          );
        }
        for (; col < col_len; ++col) {
          execute_strided_fragment_block<rows, 1, SimdAxis, RowAxis, ReductionAxes>(
            out_ptr,
            out_row_stride,
            row,
            col,
            output,
            inputs,
            in_strides,
            tile_counts,
            plan,
            plane_u_begin,
            updater
          );
        }
      }
    }
    for (; row < row_len; ++row) {
      std::size_t col = 0;
      for (; col + columns <= col_len; col += columns) {
        execute_strided_fragment_block<1, columns, SimdAxis, RowAxis, ReductionAxes>(
          out_ptr,
          out_row_stride,
          row,
          col,
          output,
          inputs,
          in_strides,
          tile_counts,
          plan,
          plane_u_begin,
          updater
        );
      }
      for (; col < col_len; ++col) {
        execute_strided_fragment_block<1, 1, SimdAxis, RowAxis, ReductionAxes>(
          out_ptr,
          out_row_stride,
          row,
          col,
          output,
          inputs,
          in_strides,
          tile_counts,
          plan,
          plane_u_begin,
          updater
        );
      }
    }
  } else {
    constexpr std::size_t axis = Output::axes_type::values[PlaneDepth];
    if constexpr (axis == SimdAxis || (Output::axes_type::size > 1 && axis == RowAxis)) {
      execute_strided_fragment_planes<PlaneDepth + 1, SimdAxis, RowAxis, ReductionAxes>(
        out_ptr,
        out_strides,
        box_len,
        plane_u_begin,
        output,
        inputs,
        in_strides,
        tile_counts,
        plan,
        updater
      );
    } else {
      const std::size_t base_u = plane_u_begin[axis];
      const std::size_t len    = box_len[axis];
      const std::size_t stride = out_strides[axis];
      for (std::size_t i = 0; i < len; ++i) {
        plane_u_begin[axis] = base_u + i;
        execute_strided_fragment_planes<PlaneDepth + 1, SimdAxis, RowAxis, ReductionAxes>(
          out_ptr + i * stride,
          out_strides,
          box_len,
          plane_u_begin,
          output,
          inputs,
          in_strides,
          tile_counts,
          plan,
          updater
        );
      }
      plane_u_begin[axis] = base_u;
    }
  }
}

template <
  std::size_t SimdAxis,
  std::size_t RowAxis,
  class ReductionAxes,
  std::size_t ProblemRank,
  class Output,
  class InputTuple,
  class Updater>
auto host_tiled_strided_fragment_reduce(
  const Output& output,
  const InputTuple& inputs,
  const strided_tiled_reduce_plan<ProblemRank>& plan,
  const std::array<std::size_t, ProblemRank>& tile_counts,
  const std::size_t output_tile_count,
  const std::array<std::size_t, ProblemRank>& out_strides,
  const std::array<std::array<std::size_t, ProblemRank>, std::tuple_size_v<InputTuple>>& in_strides,
  Updater& updater
) -> void {
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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
      const std::size_t t     = plan.tile_extents[axis];
      const std::size_t phase = plan.phases[axis];
      const std::size_t v_lo  = std::max(phase, tid * t);
      const std::size_t v_hi  = std::min(phase + plan.extents[axis], (tid + 1) * t);
      u_begin[axis]           = v_lo - phase;
      box_len[axis]           = v_hi - v_lo;
    }

    auto* out_ptr = output.view().data_handle() + binding_offset_at<ProblemRank>(output, u_begin);
    execute_strided_fragment_planes<0, SimdAxis, RowAxis, ReductionAxes>(
      out_ptr,
      out_strides,
      box_len,
      u_begin,
      output,
      inputs,
      in_strides,
      tile_counts,
      plan,
      updater
    );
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
      const std::size_t v_end = plan.phases[axis] + plan.extents[axis];
      tile_counts[axis]       = (v_end - 1) / plan.tile_extents[axis] + 1;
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

  if constexpr (strided_fragment_types_eligible<Output, InputTuple>()) {
    constexpr std::size_t back_simd = Output::axes_type::values.back();
    constexpr std::size_t back_row
      = Output::axes_type::size > 1 ? Output::axes_type::values[Output::axes_type::size - 2] : back_simd;
    if (out_strides[back_simd] == 1
        && strided_inputs_compatible_with_simd_axis<back_simd, InputTuple>(
          in_strides,
          std::make_index_sequence<input_count>{}
        )) {
      host_tiled_strided_fragment_reduce<back_simd, back_row, ReductionAxes>(
        output,
        inputs,
        plan,
        tile_counts,
        output_tile_count,
        out_strides,
        in_strides,
        updater
      );
      return;
    }
    if constexpr (Output::axes_type::size > 1) {
      constexpr std::size_t front_simd = Output::axes_type::values.front();
      constexpr std::size_t front_row  = Output::axes_type::values[1];
      if (out_strides[front_simd] == 1
          && strided_inputs_compatible_with_simd_axis<front_simd, InputTuple>(
            in_strides,
            std::make_index_sequence<input_count>{}
          )) {
        host_tiled_strided_fragment_reduce<front_simd, front_row, ReductionAxes>(
          output,
          inputs,
          plan,
          tile_counts,
          output_tile_count,
          out_strides,
          in_strides,
          updater
        );
        return;
      }
    }
  }

#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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
      const std::size_t t     = plan.tile_extents[axis];
      const std::size_t phase = plan.phases[axis];
      const std::size_t v_lo  = std::max(phase, tid * t);
      const std::size_t v_hi  = std::min(phase + plan.extents[axis], (tid + 1) * t);
      u_begin[axis]           = v_lo - phase;
      box_len[axis]           = v_hi - v_lo;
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
        const std::size_t t     = plan.tile_extents[axis];
        const std::size_t phase = plan.phases[axis];
        const std::size_t v_lo  = std::max(phase, tid * t);
        const std::size_t v_hi  = std::min(phase + plan.extents[axis], (tid + 1) * t);
        red_begin[axis]         = v_lo - phase;
        red_len[axis]           = v_hi - v_lo;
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

#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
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
  case strided_tiled_reduce_path::tiled_peel_body_remainder:
    host_tiled_strided_reduce<ReductionAxes>(output, inputs, plan, updater);
    return;
  case strided_tiled_reduce_path::direct_fallback:
    host_direct_strided_reduce<ReductionAxes>(output, inputs, plan.extents, updater);
    return;
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_STRIDED_TILED_REDUCE
