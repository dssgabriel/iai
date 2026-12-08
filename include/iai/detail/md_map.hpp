// include/iai/detail/md_map.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_MD_MAP
#define INCLUDED_IAI_DETAIL_MD_MAP

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <layout_tiled/detail/macros.hpp>

#include "layout_tiled_mapping.hpp"
#include "projected_view.hpp"

namespace iai::detail {

// ---------------------------------------------------------------------------
// Compile-time validation helpers (free of local generic lambdas for Clang)
// ---------------------------------------------------------------------------

template <class Tuple, std::size_t... InputIndexes>
consteval auto all_map_input_bindings(std::index_sequence<InputIndexes...>) -> bool {
  return (is_input_binding_v<std::tuple_element_t<InputIndexes + 1, Tuple>> && ...);
}

template <class Output, class Input>
consteval auto map_input_axes_valid() -> bool {
  for (std::size_t d = 0; d < Input::axes_type::size; ++d) {
    const std::size_t axis    = Input::axes_type::values[d];
    const std::size_t out_dim = dimension_for_axis<Output>(axis);
    if (out_dim == Output::axes_type::size) {
      return false;
    }
    const std::size_t out_ext = Output::view_type::static_extent(out_dim);
    const std::size_t in_ext  = Input::view_type::static_extent(d);
    if (out_ext != std::dynamic_extent && in_ext != std::dynamic_extent && out_ext != in_ext) {
      return false;
    }
  }
  return true;
}

template <class Tuple, std::size_t... InputIndexes>
consteval auto all_map_inputs_compatible(std::index_sequence<InputIndexes...>) -> bool {
  using output_type = std::tuple_element_t<0, Tuple>;
  return (map_input_axes_valid<output_type, std::tuple_element_t<InputIndexes + 1, Tuple>>() && ...);
}

template <class Tuple, std::size_t... InputIndexes>
consteval auto map_callable_is_valid(std::index_sequence<InputIndexes...>) -> bool {
  using output_type   = std::tuple_element_t<0, Tuple>;
  using callable_type = std::tuple_element_t<std::tuple_size_v<Tuple> - 1, Tuple>;
  using out_ref       = typename output_type::view_type::reference;
  using out_val       = typename output_type::value_type;

  if constexpr (output_type::is_inout) {
    if constexpr (!std::is_invocable_v<
                    callable_type&,
                    const out_val&,
                    const typename std::tuple_element_t<InputIndexes + 1, Tuple>::value_type&...>) {
      return false;
    } else {
      using result_type = std::invoke_result_t<
        callable_type&,
        const out_val&,
        const typename std::tuple_element_t<InputIndexes + 1, Tuple>::value_type&...>;
      return !std::is_void_v<result_type> && std::is_assignable_v<out_ref, result_type>;
    }
  } else {
    if constexpr (!std::is_invocable_v<
                    callable_type&,
                    const typename std::tuple_element_t<InputIndexes + 1, Tuple>::value_type&...>) {
      return false;
    } else {
      using result_type = std::
        invoke_result_t<callable_type&, const typename std::tuple_element_t<InputIndexes + 1, Tuple>::value_type&...>;
      return !std::is_void_v<result_type> && std::is_assignable_v<out_ref, result_type>;
    }
  }
}

template <class... Arguments>
consteval auto valid_md_map_call() -> bool {
  if constexpr (sizeof...(Arguments) < 2) {
    return false;
  } else {
    using tuple_type                  = std::tuple<std::remove_cvref_t<Arguments>...>;
    constexpr std::size_t arg_count   = sizeof...(Arguments);
    constexpr std::size_t input_count = arg_count - 2;
    using input_indexes               = std::make_index_sequence<input_count>;
    using output_type                 = std::tuple_element_t<0, tuple_type>;
    using callable_type               = std::tuple_element_t<arg_count - 1, tuple_type>;
    if constexpr (!is_map_output_binding_v<output_type> || is_binding_v<callable_type>
                  || !all_map_input_bindings<tuple_type>(input_indexes{})) {
      return false;
    } else {
      return all_map_inputs_compatible<tuple_type>(input_indexes{})
             && map_callable_is_valid<tuple_type>(input_indexes{});
    }
  }
}

// ---------------------------------------------------------------------------
// Execution path classification
// ---------------------------------------------------------------------------

enum class md_map_path : std::uint8_t {
  flat_dense,
  affine_strided,
  tiled_aligned,
  blocked_conversion,
  direct_fallback,
};

template <class View>
consteval auto md_map_is_standard_layout() -> bool {
  using layout_type = typename std::remove_cvref_t<View>::layout_type;
  return std::same_as<layout_type, std::layout_right> || std::same_as<layout_type, std::layout_left>
         || std::same_as<layout_type, std::layout_stride>;
}

template <class View>
consteval auto md_map_is_recognized_view() -> bool {
  return md_map_is_standard_layout<View>() || any_recognized_layout_tiled_mdspan<View>;
}

template <class View>
consteval auto md_map_has_default_accessor() -> bool {
  using view_type = std::remove_cvref_t<View>;
  return std::same_as<typename view_type::accessor_type, std::default_accessor<typename view_type::element_type>>;
}

template <class View>
[[nodiscard]] auto md_map_view_is_strided(const View& view) noexcept -> bool {
  if constexpr (md_map_is_standard_layout<View>()) {
    (void)view;
    return true;
  } else {
    return view.mapping().is_strided();
  }
}

template <class View>
[[nodiscard]] auto md_map_view_is_contiguous_tiled(const View& view) noexcept -> bool {
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    (void)view;
    return true;
  }
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_contiguous_tiled();
  }
#endif
  else {
    (void)view;
    return false;
  }
}

template <class View>
[[nodiscard]] auto md_map_view_dim_inner_stride(const View& view, const std::size_t dim) noexcept -> std::size_t {
  const auto r = static_cast<typename View::rank_type>(dim);
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return static_cast<std::size_t>(view.mapping().elem_step(r));
  } else
#endif
    if constexpr (recognized_layout_tiled_mdspan<View>) {
    if (view.mapping().is_strided()) {
      return static_cast<std::size_t>(view.mapping().stride(r));
    }
    return static_cast<std::size_t>(View::mapping_type::tstride(r));
  } else if constexpr (requires { view.mapping().stride(r); }) {
    return static_cast<std::size_t>(view.mapping().stride(r));
  } else {
    return 0;
  }
}

template <class View>
[[nodiscard]] auto md_map_view_dim_tile_extent(const View& view, const std::size_t dim) noexcept -> std::size_t {
  (void)view;
  if constexpr (any_recognized_layout_tiled_mdspan<View>) {
    return any_layout_tiled_mapping_traits<typename View::mapping_type>::tile_extents[dim];
  } else {
    return 0;
  }
}

template <class View>
[[nodiscard]] auto md_map_view_dim_tile_phase(const View& view, const std::size_t dim) noexcept -> std::size_t {
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return static_cast<std::size_t>(view.mapping().tile_offset(static_cast<typename View::rank_type>(dim)));
  }
#endif
  (void)view;
  (void)dim;
  return 0;
}

template <class View>
[[nodiscard]] auto md_map_view_dim_is_strided(const View& view, const std::size_t dim) noexcept -> bool {
  if constexpr (md_map_is_standard_layout<View>()) {
    (void)view;
    (void)dim;
    return true;
  }
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_dim_strided(static_cast<typename View::rank_type>(dim));
  }
#endif
  else if constexpr (recognized_layout_tiled_mdspan<View>) {
    if (view.mapping().is_strided()) {
      return true;
    }
    const auto r   = static_cast<typename View::rank_type>(dim);
    const auto t   = static_cast<std::size_t>(View::mapping_type::textent(r));
    const auto ext = static_cast<std::size_t>(view.extent(dim));
    if (t == 1 || ext <= t) {
      return true;
    }
    const auto ts = static_cast<std::size_t>(View::mapping_type::tstride(r));
    const auto os = static_cast<std::size_t>(view.mapping().tile_grid_strides()[dim]);
    return os == t * ts;
  } else {
    return view.mapping().is_strided();
  }
}

template <class View>
[[nodiscard]] auto md_map_view_outer_is_left(const View& view) noexcept -> bool {
  if constexpr (std::same_as<typename View::layout_type, std::layout_left>) {
    (void)view;
    return true;
  } else if constexpr (recognized_layout_tiled_mdspan<View>) {
    (void)view;
    return std::
      same_as<typename layout_tiled_mapping_traits<typename View::mapping_type>::outer_layout_type, std::layout_left>;
  }
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    if constexpr (View::rank() >= 2) {
      const auto& grid_strides = view.mapping().tile_grid_strides();
      return grid_strides[0] < grid_strides[View::rank() - 1];
    } else {
      (void)view;
      return false;
    }
  }
#endif
  else {
    (void)view;
    return false;
  }
}

template <class View>
[[nodiscard]] auto md_map_view_inner_is_left() noexcept -> bool {
  if constexpr (std::same_as<typename View::layout_type, std::layout_left>) {
    return true;
  } else if constexpr (recognized_layout_tiled_mdspan<View>) {
    return std::
      same_as<typename layout_tiled_mapping_traits<typename View::mapping_type>::inner_layout_type, std::layout_left>;
  } else {
    return false;
  }
}

// Compute inner strides of Binding indexed by output dimension (0 .. OutRank - 1).
// Dimensions not present in Binding have stride 0 (broadcast).
template <class Output, class Binding>
[[nodiscard]] auto md_map_binding_strides(const Binding& binding) noexcept
  -> std::array<std::size_t, Output::axes_type::size> {
  std::array<std::size_t, Output::axes_type::size> strides{};
  for (std::size_t d = 0; d < Binding::axes_type::size; ++d) {
    const std::size_t out_dim = dimension_for_axis<Output>(Binding::axes_type::values[d]);
    strides[out_dim]          = md_map_view_dim_inner_stride(binding.view(), d);
  }
  return strides;
}

// Evaluate Binding's mapping at output-ordered logical coordinates.
template <class Output, class Binding, std::size_t OutRank>
[[nodiscard]] IAI_ALWAYS_INLINE auto
md_map_binding_offset(const Binding& binding, const std::array<std::size_t, OutRank>& out_coords) noexcept
  -> std::size_t {
  using index_type = typename Binding::view_type::index_type;
  return [&]<std::size_t... Ds>(std::index_sequence<Ds...>) IAI_ALWAYS_INLINE_ATTR -> std::size_t {
    return static_cast<std::size_t>(binding.view().mapping()(
      static_cast<index_type>(out_coords[dimension_for_axis<Output>(Binding::axes_type::values[Ds])])...
    ));
  }(std::make_index_sequence<Binding::axes_type::size>{});
}

// Check if Output and Input have identical mappings and projections (allowing flat 1-D traversal).
template <class Output, class Input>
[[nodiscard]] auto md_map_identical_dense_mapping(const Output& output, const Input& input) noexcept -> bool {
  if constexpr (std::same_as<typename Output::axes_type, typename Input::axes_type>
                && std::same_as<typename Output::view_type::layout_type, typename Input::view_type::layout_type>
                && requires {
                     { output.view().mapping() == input.view().mapping() } -> std::convertible_to<bool>;
                   }) {
    return static_cast<bool>(output.view().mapping() == input.view().mapping());
  } else {
    (void)output;
    (void)input;
    return false;
  }
}

template <class Output, class InputTuple, std::size_t... Is>
[[nodiscard]] auto
md_map_all_identical_dense(const Output& output, const InputTuple& inputs, std::index_sequence<Is...>) noexcept
  -> bool {
  if (!output.view().is_exhaustive() || !output.view().is_unique()) {
    return false;
  }
  if constexpr (!md_map_has_default_accessor<typename Output::view_type>()
                || !(
                  md_map_has_default_accessor<
                    typename std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>::view_type>()
                  && ...
                )) {
    return false;
  } else {
    return (md_map_identical_dense_mapping(output, std::get<Is>(inputs)) && ...);
  }
}

template <class Output, class Input>
[[nodiscard]] auto md_map_same_pointer_and_mapping(const Output& output, const Input& input) noexcept -> bool {
  using out_handle = typename Output::view_type::data_handle_type;
  using in_handle  = typename Input::view_type::data_handle_type;
  if constexpr (std::is_pointer_v<out_handle> && std::is_pointer_v<in_handle>) {
    return static_cast<const void*>(output.view().data_handle())
             == static_cast<const void*>(input.view().data_handle())
           && md_map_identical_dense_mapping(output, input);
  } else {
    (void)output;
    (void)input;
    return false;
  }
}

template <class Output, class Input>
[[nodiscard]] auto md_map_pointers_disjoint(const Output& output, const Input& input) noexcept -> bool {
  using out_handle = typename Output::view_type::data_handle_type;
  using in_handle  = typename Input::view_type::data_handle_type;
  if constexpr (std::is_pointer_v<out_handle> && std::is_pointer_v<in_handle>) {
    const void* const out_begin = static_cast<const void*>(output.view().data_handle());
    const void* const in_begin  = static_cast<const void*>(input.view().data_handle());
    const void* const out_end
      = static_cast<const void*>(output.view().data_handle() + output.view().mapping().required_span_size());
    const void* const in_end
      = static_cast<const void*>(input.view().data_handle() + input.view().mapping().required_span_size());
    return std::less_equal<const void*>{}(out_end, in_begin) || std::less_equal<const void*>{}(in_end, out_begin);
  } else {
    (void)output;
    (void)input;
    return false;
  }
}

template <class Output, class Input>
auto assert_md_map_overlap(const Output& output, const Input& input) noexcept -> void {
#ifndef NDEBUG
  using out_handle = typename Output::view_type::data_handle_type;
  using in_handle  = typename Input::view_type::data_handle_type;
  if constexpr (std::is_pointer_v<out_handle> && std::is_pointer_v<in_handle>) {
    assert(
      (md_map_pointers_disjoint(output, input) || md_map_same_pointer_and_mapping(output, input))
      && "iai::md_map: overlapping output and input require identical mappings and axis projections"
    );
  }
#else
  (void)output;
  (void)input;
#endif
}

template <class Output, class InputTuple, std::size_t... Is>
auto validate_md_map_runtime(const Output& output, const InputTuple& inputs, std::index_sequence<Is...>) noexcept
  -> std::array<std::size_t, Output::axes_type::size> {
  constexpr std::size_t out_rank = Output::axes_type::size;
  std::array<std::size_t, out_rank> extents{};
  for (std::size_t d = 0; d < out_rank; ++d) {
    extents[d] = static_cast<std::size_t>(output.view().extent(d));
  }
#ifndef NDEBUG
  if constexpr (sizeof...(Is) > 0) {
    const auto check_input = [&]<class Input>(const Input& input) -> void {
      for (std::size_t d = 0; d < Input::axes_type::size; ++d) {
        const std::size_t out_dim = dimension_for_axis<Output>(Input::axes_type::values[d]);
        assert(
          static_cast<std::size_t>(input.view().extent(d)) == extents[out_dim]
          && "iai::md_map: incompatible logical extents"
        );
      }
      assert_md_map_overlap(output, input);
    };
    (check_input(std::get<Is>(inputs)), ...);
  } else {
    (void)inputs;
  }
#else
  (void)inputs;
#endif
  return extents;
}

template <class Output, class InputTuple, std::size_t... Is>
[[nodiscard]] auto
md_map_all_disjoint(const Output& output, const InputTuple& inputs, std::index_sequence<Is...>) noexcept -> bool {
  return (md_map_pointers_disjoint(output, std::get<Is>(inputs)) && ...);
}

template <class Output, class InputTuple, std::size_t... Is>
consteval auto md_map_all_arithmetic_default_accessors(std::index_sequence<Is...>) -> bool {
  return std::is_arithmetic_v<typename Output::value_type> && md_map_has_default_accessor<typename Output::view_type>()
         && ((std::is_arithmetic_v<typename std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>::value_type> && md_map_has_default_accessor<typename std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>::view_type>()) && ...);
}

template <class Output, class InputTuple, std::size_t... Is>
[[nodiscard]] auto
md_map_plan_path(const Output& output, const InputTuple& inputs, std::index_sequence<Is...> indexes) noexcept
  -> md_map_path {
  constexpr std::size_t out_rank = Output::axes_type::size;

  // 1. Flat 1-D dense streaming for identical exhaustive/unique mappings.
  if (md_map_all_identical_dense(output, inputs, indexes)) {
    return md_map_path::flat_dense;
  }

  // Check if all views are recognized affine or contiguous-tiled views.
  const auto view_is_affine_or_contiguous_tiled = []<class View>(const View& view) noexcept -> bool {
    if constexpr (!md_map_is_recognized_view<View>()) {
      (void)view;
      return false;
    } else {
      return md_map_view_is_strided(view) || md_map_view_is_contiguous_tiled(view);
    }
  };
  const bool all_supported = view_is_affine_or_contiguous_tiled(output.view())
                             && (view_is_affine_or_contiguous_tiled(std::get<Is>(inputs).view()) && ...);
  if (!all_supported) {
    return md_map_path::direct_fallback;
  }

  const auto out_strides = md_map_binding_strides<Output>(output);
  std::size_t out_fast   = out_rank;
  for (std::size_t d = 0; d < out_rank; ++d) {
    if (out_strides[d] == 1) {
      out_fast = d;
      break;
    }
  }

  // Detect whether any input has a transposed unit-stride axis relative to output.
  bool any_transposed = false;
  if constexpr (sizeof...(Is) > 0) {
    const auto has_transposed_input = [&]<class Input>(const Input& input) noexcept -> bool {
      if constexpr (out_rank < 2 || Input::axes_type::size < 2) {
        (void)input;
        return false;
      } else {
        const auto in_strides = md_map_binding_strides<Output>(input);
        std::size_t in_fast   = out_rank;
        for (std::size_t d = 0; d < out_rank; ++d) {
          if (in_strides[d] == 1 && static_cast<std::size_t>(output.view().extent(d)) > 1) {
            in_fast = d;
            break;
          }
        }
        if (in_fast == out_rank || out_fast == out_rank) {
          return false;
        }
        return in_fast != out_fast && in_strides[out_fast] > 1;
      }
    };
    any_transposed = (has_transposed_input(std::get<Is>(inputs)) || ...);
  }

  // 2. All operands globally strided.
  const bool all_strided
    = md_map_view_is_strided(output.view()) && (md_map_view_is_strided(std::get<Is>(inputs).view()) && ...);
  if (all_strided) {
    return any_transposed ? md_map_path::blocked_conversion : md_map_path::affine_strided;
  }

  // 3. Compatible tiled output with strided or matching-tile/phase inputs (and no transpose).
  if (!any_transposed && md_map_view_is_contiguous_tiled(output.view()) && !md_map_view_is_strided(output.view())) {
    if constexpr (sizeof...(Is) == 0) {
      return md_map_path::tiled_aligned;
    } else {
      const auto input_tile_compatible = [&]<class Input>(const Input& input) noexcept -> bool {
        if (md_map_view_is_strided(input.view())) {
          return true;
        }
        for (std::size_t d = 0; d < Input::axes_type::size; ++d) {
          if (md_map_view_dim_is_strided(input.view(), d)) {
            continue;
          }
          const std::size_t out_dim = dimension_for_axis<Output>(Input::axes_type::values[d]);
          if (md_map_view_dim_is_strided(output.view(), out_dim)) {
            return false;
          }
          if (md_map_view_dim_tile_extent(input.view(), d) != md_map_view_dim_tile_extent(output.view(), out_dim)) {
            return false;
          }
          if (md_map_view_dim_tile_phase(input.view(), d) != md_map_view_dim_tile_phase(output.view(), out_dim)) {
            return false;
          }
        }
        return true;
      };
      if ((input_tile_compatible(std::get<Is>(inputs)) && ...)) {
        return md_map_path::tiled_aligned;
      }
    }
  }

  // 4. Mismatched layouts (affine <-> tiled, retiling, transpose, mismatched phases).
  return md_map_path::blocked_conversion;
}

// ---------------------------------------------------------------------------
// Path 1: Flat 1-D dense streaming
// ---------------------------------------------------------------------------

template <class Output, class Fn, class InputPtrTuple, std::size_t... Is>
IAI_ALWAYS_INLINE auto md_map_eval_flat(
  typename Output::value_type& dst,
  Fn& fn,
  const InputPtrTuple& in_ptrs,
  const std::size_t idx,
  std::index_sequence<Is...>
) -> void {
  if constexpr (Output::is_inout) {
    dst = std::invoke(fn, std::as_const(dst), std::as_const(std::get<Is>(in_ptrs)[idx])...);
  } else {
    dst = std::invoke(fn, std::as_const(std::get<Is>(in_ptrs)[idx])...);
  }
}

template <class Output, class InputTuple, class Fn, std::size_t... Is>
auto execute_md_map_flat_dense(
  const Output& output,
  const InputTuple& inputs,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  const auto total = static_cast<std::size_t>(output.view().size());
  if (total == 0) {
    return;
  }
  auto* const out_ptr = output.view().data_handle();
  const auto in_ptrs  = std::tuple{std::get<Is>(inputs).view().data_handle()...};
  const bool disjoint = md_map_all_disjoint(output, inputs, indexes);

  if constexpr (md_map_all_arithmetic_default_accessors<Output, InputTuple>(indexes)) {
    if (disjoint) {
      auto run_restricted = [&]<class OutPtr>(OutPtr* __restrict dst) -> void {
#if defined(_OPENMP)
#pragma omp parallel for simd schedule(static)
#endif
        for (std::size_t i = 0; i < total; ++i) {
          md_map_eval_flat<Output>(dst[i], fn, in_ptrs, i, indexes);
        }
      };
      run_restricted(out_ptr);
      return;
    }
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < total; ++i) {
    md_map_eval_flat<Output>(out_ptr[i], fn, in_ptrs, i, indexes);
  }
}

// ---------------------------------------------------------------------------
// Shared affine leaf box executor (used by affine_strided, tiled_aligned,
// and blocked_conversion — zero per-element divisions!)
// ---------------------------------------------------------------------------

template <class Binding, std::size_t OutRank>
struct md_map_affine_operand {
  using view_type     = typename Binding::view_type;
  using accessor_type = typename view_type::accessor_type;
  using handle_type   = typename view_type::data_handle_type;
  using element_type  = typename view_type::element_type;

  accessor_type accessor;
  handle_type handle;
  std::size_t origin;
  std::array<std::size_t, OutRank> strides;
};

template <class Operand>
[[nodiscard]] IAI_ALWAYS_INLINE auto md_map_operand_at(const Operand& op, const std::size_t offset) noexcept
  -> decltype(auto) {
  return op.accessor.access(op.handle, op.origin + offset);
}

template <class Output, class OutputOp, class InputOpTuple, class Fn, std::size_t... Is>
IAI_ALWAYS_INLINE auto md_map_eval_affine_point(
  const OutputOp& out_op,
  const std::size_t out_off,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, sizeof...(Is)>& in_offs,
  Fn& fn,
  std::index_sequence<Is...>
) -> void {
  if constexpr (Output::is_inout) {
    const auto cur = md_map_operand_at(out_op, out_off);
    md_map_operand_at(out_op, out_off)
      = std::invoke(fn, std::as_const(cur), std::as_const(md_map_operand_at(std::get<Is>(in_ops), in_offs[Is]))...);
  } else {
    md_map_operand_at(out_op, out_off)
      = std::invoke(fn, std::as_const(md_map_operand_at(std::get<Is>(in_ops), in_offs[Is]))...);
  }
}

template <class Output, class InputTuple, class Fn, class OutPtr, class InPtrTuple, std::size_t... Is>
IAI_ALWAYS_INLINE auto md_map_affine_simd_row_restricted(
  OutPtr* __restrict dst,
  const InPtrTuple& in_ptrs,
  const std::array<std::size_t, sizeof...(Is)>& in_fast_strides,
  const std::size_t len,
  Fn& fn,
  std::index_sequence<Is...>
) -> void {
#if defined(_OPENMP)
#pragma omp simd
#endif
  for (std::size_t i = 0; i < len; ++i) {
    if constexpr (Output::is_inout) {
      dst[i]
        = std::invoke(fn, std::as_const(dst[i]), std::as_const(std::get<Is>(in_ptrs)[i * in_fast_strides[Is]])...);
    } else {
      dst[i] = std::invoke(fn, std::as_const(std::get<Is>(in_ptrs)[i * in_fast_strides[Is]])...);
    }
  }
}

template <class Output, class OutPtr, class InPtr, class Fn>
IAI_ALWAYS_INLINE auto md_map_affine_transpose_2d_micro(
  OutPtr* __restrict dst,
  const InPtr* __restrict src,
  const std::size_t len_v,
  const std::size_t len_u,
  const std::size_t out_stride_v,
  const std::size_t in_stride_u,
  Fn& fn
) -> void {
  std::size_t v0 = 0;
  for (; v0 + 4 <= len_v; v0 += 4) {
    auto* const d0 = dst + (v0 + 0) * out_stride_v;
    auto* const d1 = dst + (v0 + 1) * out_stride_v;
    auto* const d2 = dst + (v0 + 2) * out_stride_v;
    auto* const d3 = dst + (v0 + 3) * out_stride_v;
    std::size_t u0 = 0;
    for (; u0 + 4 <= len_u; u0 += 4) {
      const auto* const s0 = src + (u0 + 0) * in_stride_u + v0;
      const auto* const s1 = src + (u0 + 1) * in_stride_u + v0;
      const auto* const s2 = src + (u0 + 2) * in_stride_u + v0;
      const auto* const s3 = src + (u0 + 3) * in_stride_u + v0;

      const auto a00 = std::invoke(fn, s0[0]);
      const auto a01 = std::invoke(fn, s0[1]);
      const auto a02 = std::invoke(fn, s0[2]);
      const auto a03 = std::invoke(fn, s0[3]);
      const auto a10 = std::invoke(fn, s1[0]);
      const auto a11 = std::invoke(fn, s1[1]);
      const auto a12 = std::invoke(fn, s1[2]);
      const auto a13 = std::invoke(fn, s1[3]);
      const auto a20 = std::invoke(fn, s2[0]);
      const auto a21 = std::invoke(fn, s2[1]);
      const auto a22 = std::invoke(fn, s2[2]);
      const auto a23 = std::invoke(fn, s2[3]);
      const auto a30 = std::invoke(fn, s3[0]);
      const auto a31 = std::invoke(fn, s3[1]);
      const auto a32 = std::invoke(fn, s3[2]);
      const auto a33 = std::invoke(fn, s3[3]);

      d0[u0 + 0] = a00;
      d0[u0 + 1] = a10;
      d0[u0 + 2] = a20;
      d0[u0 + 3] = a30;
      d1[u0 + 0] = a01;
      d1[u0 + 1] = a11;
      d1[u0 + 2] = a21;
      d1[u0 + 3] = a31;
      d2[u0 + 0] = a02;
      d2[u0 + 1] = a12;
      d2[u0 + 2] = a22;
      d2[u0 + 3] = a32;
      d3[u0 + 0] = a03;
      d3[u0 + 1] = a13;
      d3[u0 + 2] = a23;
      d3[u0 + 3] = a33;
    }
    for (; u0 < len_u; ++u0) {
      const auto* const s = src + u0 * in_stride_u + v0;
      d0[u0]              = std::invoke(fn, s[0]);
      d1[u0]              = std::invoke(fn, s[1]);
      d2[u0]              = std::invoke(fn, s[2]);
      d3[u0]              = std::invoke(fn, s[3]);
    }
  }
  for (; v0 + 2 <= len_v; v0 += 2) {
    auto* const d0 = dst + (v0 + 0) * out_stride_v;
    auto* const d1 = dst + (v0 + 1) * out_stride_v;
    std::size_t u0 = 0;
    for (; u0 + 2 <= len_u; u0 += 2) {
      const auto* const s0 = src + (u0 + 0) * in_stride_u + v0;
      const auto* const s1 = src + (u0 + 1) * in_stride_u + v0;
      const auto a00       = std::invoke(fn, s0[0]);
      const auto a01       = std::invoke(fn, s0[1]);
      const auto a10       = std::invoke(fn, s1[0]);
      const auto a11       = std::invoke(fn, s1[1]);
      d0[u0 + 0]           = a00;
      d0[u0 + 1]           = a10;
      d1[u0 + 0]           = a01;
      d1[u0 + 1]           = a11;
    }
    for (; u0 < len_u; ++u0) {
      const auto* const s = src + u0 * in_stride_u + v0;
      d0[u0]              = std::invoke(fn, s[0]);
      d1[u0]              = std::invoke(fn, s[1]);
    }
  }
  for (; v0 < len_v; ++v0) {
    auto* const d0 = dst + v0 * out_stride_v;
    for (std::size_t u0 = 0; u0 < len_u; ++u0) {
      d0[u0] = std::invoke(fn, src[u0 * in_stride_u + v0]);
    }
  }
}

template <
  std::size_t Depth,
  std::size_t OutRank,
  class Output,
  class OutputOp,
  class InputTuple,
  class InputOpTuple,
  class Fn,
  std::size_t... Is>
IAI_ALWAYS_INLINE auto md_map_execute_affine_box_impl(
  const OutputOp& out_op,
  const InputOpTuple& in_ops,
  const std::array<std::size_t, OutRank>& lengths,
  const std::array<std::size_t, OutRank>& order,
  const std::size_t out_base,
  const std::array<std::size_t, sizeof...(Is)>& in_bases,
  const bool simd_disjoint,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  if constexpr (Depth + 2 == OutRank && sizeof...(Is) == 1 && !Output::is_inout) {
    if constexpr (md_map_all_arithmetic_default_accessors<Output, InputTuple>(indexes)) {
      const std::size_t dim_v = order[Depth];
      const std::size_t dim_u = order[Depth + 1];
      const auto& in_op       = std::get<0>(in_ops);
      if (simd_disjoint && out_op.strides[dim_u] == 1 && in_op.strides[dim_v] == 1 && in_op.strides[dim_u] > 1
          && lengths[dim_v] >= 2 && lengths[dim_u] >= 2) {
        md_map_affine_transpose_2d_micro<Output>(
          out_op.handle + out_op.origin + out_base,
          in_op.handle + in_op.origin + in_bases[0],
          lengths[dim_v],
          lengths[dim_u],
          out_op.strides[dim_v],
          in_op.strides[dim_u],
          fn
        );
        return;
      }
    }
  }

  const std::size_t dim = order[Depth];
  const std::size_t len = lengths[dim];
  if constexpr (Depth + 1 == OutRank) {
    const std::size_t out_step = out_op.strides[dim];
    const std::array<std::size_t, sizeof...(Is)> in_steps{std::get<Is>(in_ops).strides[dim]...};
    if constexpr (md_map_all_arithmetic_default_accessors<Output, InputTuple>(indexes)) {
      if (out_step == 1 && simd_disjoint) {
        auto* const dst    = out_op.handle + out_op.origin + out_base;
        const auto in_ptrs = std::tuple{(std::get<Is>(in_ops).handle + std::get<Is>(in_ops).origin + in_bases[Is])...};
        md_map_affine_simd_row_restricted<Output, InputTuple>(dst, in_ptrs, in_steps, len, fn, indexes);
        return;
      }
    }
    for (std::size_t i = 0; i < len; ++i) {
      const std::array<std::size_t, sizeof...(Is)> cur_in{(in_bases[Is] + i * in_steps[Is])...};
      md_map_eval_affine_point<Output>(out_op, out_base + i * out_step, in_ops, cur_in, fn, indexes);
    }
  } else {
    const std::size_t out_step = out_op.strides[dim];
    for (std::size_t i = 0; i < len; ++i) {
      const std::array<std::size_t, sizeof...(Is)> next_in{(in_bases[Is] + i * std::get<Is>(in_ops).strides[dim])...};
      md_map_execute_affine_box_impl<Depth + 1, OutRank, Output, OutputOp, InputTuple>(
        out_op,
        in_ops,
        lengths,
        order,
        out_base + i * out_step,
        next_in,
        simd_disjoint,
        fn,
        indexes
      );
    }
  }
}

template <std::size_t OutRank>
[[nodiscard]] auto md_map_choose_inner_order(
  const std::array<std::size_t, OutRank>& out_strides,
  const bool inner_is_left,
  const std::size_t preferred_second_dim = OutRank
) noexcept -> std::array<std::size_t, OutRank> {
  std::array<std::size_t, OutRank> order{};
  if (inner_is_left) {
    for (std::size_t i = 0; i < OutRank; ++i) {
      order[i] = OutRank - 1 - i;
    }
  } else {
    for (std::size_t i = 0; i < OutRank; ++i) {
      order[i] = i;
    }
  }
  // Ensure any unit-stride output dimension is innermost so SIMD vectorizes cleanly.
  for (std::size_t i = 0; i < OutRank; ++i) {
    if (out_strides[order[i]] == 1) {
      std::swap(order[i], order[OutRank - 1]);
      break;
    }
  }
  // When transposing, place the input's unit-stride dimension immediately outside
  // the output's unit-stride dimension so the 2D stack micro-transpose engages.
  if constexpr (OutRank >= 2) {
    if (preferred_second_dim < OutRank && preferred_second_dim != order[OutRank - 1]) {
      for (std::size_t i = 0; i + 1 < OutRank; ++i) {
        if (order[i] == preferred_second_dim) {
          std::swap(order[i], order[OutRank - 2]);
          break;
        }
      }
    }
  }
  return order;
}

// ---------------------------------------------------------------------------
// Path 2: Globally strided affine streaming
// ---------------------------------------------------------------------------

template <class Output, class InputTuple, class Fn, std::size_t... Is>
auto execute_md_map_affine_strided(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, Output::axes_type::size>& extents,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  constexpr std::size_t out_rank = Output::axes_type::size;
  const auto out_strides         = md_map_binding_strides<Output>(output);
  const auto in_strides          = std::array<std::array<std::size_t, out_rank>, sizeof...(Is)>{
    md_map_binding_strides<Output>(std::get<Is>(inputs))...
  };
  (void)in_strides;
  const auto order
    = md_map_choose_inner_order<out_rank>(out_strides, md_map_view_inner_is_left<typename Output::view_type>());
  const bool disjoint = md_map_all_disjoint(output, inputs, indexes);

  const md_map_affine_operand<Output, out_rank>
    out_op{output.view().accessor(), output.view().data_handle(), 0, out_strides};
  const auto in_ops
    = std::tuple{md_map_affine_operand<std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>, out_rank>{
      std::get<Is>(inputs).view().accessor(),
      std::get<Is>(inputs).view().data_handle(),
      0,
      in_strides[Is]
    }...};

  if constexpr (out_rank == 1) {
    const std::size_t len = extents[0];
    if constexpr (md_map_all_arithmetic_default_accessors<Output, InputTuple>(indexes)) {
      if (out_strides[0] == 1 && disjoint) {
        auto* const dst    = out_op.handle;
        const auto in_ptrs = std::tuple{std::get<Is>(in_ops).handle...};
        const std::array<std::size_t, sizeof...(Is)> steps{in_strides[Is][0]...};
        auto run_1d = [&]<class OutPtr>(OutPtr* __restrict out_p) -> void {
#if defined(_OPENMP)
#pragma omp parallel for simd schedule(static)
#endif
          for (std::size_t i = 0; i < len; ++i) {
            if constexpr (Output::is_inout) {
              out_p[i]
                = std::invoke(fn, std::as_const(out_p[i]), std::as_const(std::get<Is>(in_ptrs)[i * steps[Is]])...);
            } else {
              out_p[i] = std::invoke(fn, std::as_const(std::get<Is>(in_ptrs)[i * steps[Is]])...);
            }
          }
        };
        run_1d(dst);
        return;
      }
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t i = 0; i < len; ++i) {
      const std::array<std::size_t, sizeof...(Is)> cur_in{(i * in_strides[Is][0])...};
      md_map_eval_affine_point<Output>(out_op, i * out_strides[0], in_ops, cur_in, fn, indexes);
    }
  } else {
    const std::size_t outer_dim = order[0];
    const std::size_t outer_len = extents[outer_dim];
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t outer = 0; outer < outer_len; ++outer) {
      auto slice_len       = extents;
      slice_len[outer_dim] = 1;
      const std::array<std::size_t, sizeof...(Is)> in_bases{(outer * in_strides[Is][outer_dim])...};
      md_map_execute_affine_box_impl<1, out_rank, Output, decltype(out_op), InputTuple>(
        out_op,
        in_ops,
        slice_len,
        order,
        outer * out_strides[outer_dim],
        in_bases,
        disjoint,
        fn,
        indexes
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Path 3: Compatible tiled / broadcast execution (base & layout_tiled_strided)
// ---------------------------------------------------------------------------

template <class Output, class InputTuple, class Fn, std::size_t... Is>
auto execute_md_map_tiled_aligned(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, Output::axes_type::size>& extents,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  constexpr std::size_t out_rank = Output::axes_type::size;
  const auto out_strides         = md_map_binding_strides<Output>(output);
  const auto in_strides          = std::array<std::array<std::size_t, out_rank>, sizeof...(Is)>{
    md_map_binding_strides<Output>(std::get<Is>(inputs))...
  };
  (void)in_strides;
  const auto order
    = md_map_choose_inner_order<out_rank>(out_strides, md_map_view_inner_is_left<typename Output::view_type>());
  const bool outer_l  = md_map_view_outer_is_left(output.view());
  const bool disjoint = md_map_all_disjoint(output, inputs, indexes);

  std::array<std::size_t, out_rank> tile_extents{};
  std::array<std::size_t, out_rank> phases{};
  std::array<std::size_t, out_rank> tile_counts{};
  std::size_t total_tiles = 1;
  for (std::size_t d = 0; d < out_rank; ++d) {
    const std::size_t t = md_map_view_dim_tile_extent(output.view(), d);
    const std::size_t p = md_map_view_dim_tile_phase(output.view(), d);
    tile_extents[d]     = t > 0 ? t : extents[d];
    phases[d]           = p;
    const std::size_t v = p + extents[d];
    tile_counts[d]      = (v - 1) / tile_extents[d] + 1;
    total_tiles *= tile_counts[d];
  }

  const std::array<std::size_t, sizeof...(Is)> zero_in{};

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t item = 0; item < total_tiles; ++item) {
    std::array<std::size_t, out_rank> u_begin{};
    std::array<std::size_t, out_rank> box_len{};
    std::size_t residue = item;
    if (outer_l) {
      for (std::size_t d = 0; d < out_rank; ++d) {
        const std::size_t tid = residue % tile_counts[d];
        residue /= tile_counts[d];
        const std::size_t v_lo = std::max(phases[d], tid * tile_extents[d]);
        const std::size_t v_hi = std::min(phases[d] + extents[d], (tid + 1) * tile_extents[d]);
        u_begin[d]             = v_lo - phases[d];
        box_len[d]             = v_hi - v_lo;
      }
    } else {
      for (std::size_t pos = out_rank; pos > 0; --pos) {
        const std::size_t d   = pos - 1;
        const std::size_t tid = residue % tile_counts[d];
        residue /= tile_counts[d];
        const std::size_t v_lo = std::max(phases[d], tid * tile_extents[d]);
        const std::size_t v_hi = std::min(phases[d] + extents[d], (tid + 1) * tile_extents[d]);
        u_begin[d]             = v_lo - phases[d];
        box_len[d]             = v_hi - v_lo;
      }
    }

    const md_map_affine_operand<Output, out_rank> out_op{
      output.view().accessor(),
      output.view().data_handle(),
      md_map_binding_offset<Output>(output, u_begin),
      out_strides
    };
    const auto in_ops
      = std::tuple{md_map_affine_operand<std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>, out_rank>{
        std::get<Is>(inputs).view().accessor(),
        std::get<Is>(inputs).view().data_handle(),
        md_map_binding_offset<Output>(std::get<Is>(inputs), u_begin),
        in_strides[Is]
      }...};

    md_map_execute_affine_box_impl<0, out_rank, Output, decltype(out_op), InputTuple>(
      out_op,
      in_ops,
      box_len,
      order,
      0,
      zero_in,
      disjoint,
      fn,
      indexes
    );
  }
}

// ---------------------------------------------------------------------------
// Path 4: Cache-blocked conversion / retiling / transpose
// Partitions each cache block at every tiled operand's physical tile boundary
// so every leaf sub-box is 100% pure affine (zero per-element divisions!).
// ---------------------------------------------------------------------------

template <class Output, class Binding>
[[nodiscard]] auto md_map_next_binding_tile_cut(
  const Binding& binding,
  const std::size_t out_dim,
  const std::size_t cur,
  const std::size_t hi
) noexcept -> std::size_t {
  if constexpr (!any_recognized_layout_tiled_mdspan<typename Binding::view_type>) {
    (void)binding;
    (void)out_dim;
    (void)cur;
    return hi;
  } else {
    const std::size_t in_dim = dimension_for_axis<Binding>(Output::axes_type::values[out_dim]);
    if (in_dim == Binding::axes_type::size) {
      return hi;
    }
    if (md_map_view_dim_is_strided(binding.view(), in_dim)) {
      return hi;
    }
    const std::size_t t = md_map_view_dim_tile_extent(binding.view(), in_dim);
    if (t == 0) {
      return hi;
    }
    const std::size_t p   = md_map_view_dim_tile_phase(binding.view(), in_dim);
    const std::size_t cut = (((p + cur) / t) + 1) * t - p;
    return std::min(hi, cut);
  }
}

template <std::size_t Dim, std::size_t OutRank, class Output, class InputTuple, class Fn, std::size_t... Is>
auto md_map_split_and_execute_block(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, OutRank>& block_lo,
  const std::array<std::size_t, OutRank>& block_hi,
  std::array<std::size_t, OutRank>& sub_lo,
  std::array<std::size_t, OutRank>& sub_len,
  const std::array<std::size_t, OutRank>& out_strides,
  const std::array<std::array<std::size_t, OutRank>, sizeof...(Is)>& in_strides,
  const std::array<std::size_t, OutRank>& order,
  const bool disjoint,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  if constexpr (Dim == OutRank) {
    const std::array<std::size_t, sizeof...(Is)> zero_in{};
    const md_map_affine_operand<Output, OutRank> out_op{
      output.view().accessor(),
      output.view().data_handle(),
      md_map_binding_offset<Output>(output, sub_lo),
      out_strides
    };
    const auto in_ops
      = std::tuple{md_map_affine_operand<std::remove_cvref_t<std::tuple_element_t<Is, InputTuple>>, OutRank>{
        std::get<Is>(inputs).view().accessor(),
        std::get<Is>(inputs).view().data_handle(),
        md_map_binding_offset<Output>(std::get<Is>(inputs), sub_lo),
        in_strides[Is]
      }...};
    md_map_execute_affine_box_impl<0, OutRank, Output, decltype(out_op), InputTuple>(
      out_op,
      in_ops,
      sub_len,
      order,
      0,
      zero_in,
      disjoint,
      fn,
      indexes
    );
  } else {
    std::size_t cur = block_lo[Dim];
    while (cur < block_hi[Dim]) {
      std::size_t next = md_map_next_binding_tile_cut<Output>(output, Dim, cur, block_hi[Dim]);
      ((next = std::min(next, md_map_next_binding_tile_cut<Output>(std::get<Is>(inputs), Dim, cur, next))), ...);
      sub_lo[Dim]  = cur;
      sub_len[Dim] = next - cur;
      md_map_split_and_execute_block<Dim + 1, OutRank>(
        output,
        inputs,
        block_lo,
        block_hi,
        sub_lo,
        sub_len,
        out_strides,
        in_strides,
        order,
        disjoint,
        fn,
        indexes
      );
      cur = next;
    }
  }
}

template <class Output, class Binding>
[[nodiscard]] auto md_map_binding_tile_extent_for_out_dim(const Binding& binding, const std::size_t out_dim) noexcept
  -> std::size_t {
  const std::size_t axis = Output::axes_type::values[out_dim];
  if (!axes_contain<typename Binding::axes_type>(axis)) {
    return 0;
  }
  const std::size_t in_dim = dimension_for_axis<Binding>(axis);
  return md_map_view_dim_tile_extent(binding.view(), in_dim);
}

[[nodiscard]] inline auto
md_map_coalesce_tile_extent(const std::size_t tile, const std::size_t target, const std::size_t cap) noexcept
  -> std::size_t {
  if (tile == 0) {
    return target;
  }
  if (tile >= target) {
    return std::min(tile, cap);
  }
  const std::size_t mult = ((target + tile - 1) / tile) * tile;
  return std::min(mult, cap);
}

template <class Output, class InputTuple, class Fn, std::size_t... Is>
auto execute_md_map_blocked_conversion(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, Output::axes_type::size>& extents,
  Fn& fn,
  std::index_sequence<Is...> indexes
) -> void {
  constexpr std::size_t out_rank          = Output::axes_type::size;
  constexpr std::size_t default_tile_size = 32;
  const auto out_strides                  = md_map_binding_strides<Output>(output);
  const auto in_strides                   = std::array<std::array<std::size_t, out_rank>, sizeof...(Is)>{
    md_map_binding_strides<Output>(std::get<Is>(inputs))...
  };
  (void)in_strides;

  // Identify fast output/input axes so inner traversal places (in_fast, out_fast) innermost.
  std::size_t out_fast = out_rank;
  for (std::size_t d = 0; d < out_rank; ++d) {
    if (out_strides[d] == 1) {
      out_fast = d;
      break;
    }
  }
  std::size_t in_fast = out_rank;
  if constexpr (sizeof...(Is) == 1) {
    for (std::size_t d = 0; d < out_rank; ++d) {
      if (in_strides[0][d] == 1 && d != out_fast) {
        in_fast = d;
        break;
      }
    }
  }

  const auto order = md_map_choose_inner_order<out_rank>(
    out_strides,
    md_map_view_inner_is_left<typename Output::view_type>(),
    in_fast
  );
  const bool outer_l  = md_map_view_outer_is_left(output.view());
  const bool disjoint = md_map_all_disjoint(output, inputs, indexes);

  // Gather tile extents across output and all inputs per output dimension.
  std::array<std::size_t, out_rank> t_out{};
  std::array<std::size_t, out_rank> t_in{};
  std::array<std::size_t, out_rank> t_align{};
  bool any_tiled = false;
  for (std::size_t d = 0; d < out_rank; ++d) {
    t_out[d]         = md_map_view_dim_tile_extent(output.view(), d);
    std::size_t in_t = 0;
    if constexpr (sizeof...(Is) > 0) {
      ((in_t = std::max(in_t, md_map_binding_tile_extent_for_out_dim<Output>(std::get<Is>(inputs), d))), ...);
    }
    t_in[d] = in_t;
    if (t_out[d] > 0 || t_in[d] > 0) {
      any_tiled = true;
    }
    if (t_out[d] > 0 && t_in[d] > 0) {
      const std::size_t g = std::lcm(t_out[d], t_in[d]);
      t_align[d]          = (g <= 64) ? g : std::max(t_out[d], t_in[d]);
    } else {
      t_align[d] = std::max(t_out[d], t_in[d]);
    }
  }

  // Pick L1-resident macro-block extents that align to both output and input tiles
  // (preventing cross-block tile re-reads and small-tile OpenMP scheduling overhead).
  std::array<std::size_t, out_rank> block_extents{};
  if constexpr (out_rank <= 2) {
    for (std::size_t d = 0; d < out_rank; ++d) {
      const std::size_t b = md_map_coalesce_tile_extent(t_align[d], default_tile_size, 64);
      block_extents[d]    = std::min(b, extents[d]);
    }
  } else if (!any_tiled) {
    for (std::size_t d = 0; d < out_rank; ++d) {
      const bool is_fast  = (out_strides[d] == 1) || ((in_strides[Is][d] == 1) || ...);
      const std::size_t b = is_fast ? default_tile_size : std::size_t{1};
      block_extents[d]    = std::min(b, extents[d]);
    }
  } else {
    constexpr std::size_t max_block_elems = 2048;
    std::size_t block_elems               = 1;
    for (std::size_t d = 0; d < out_rank; ++d) {
      const bool is_fast  = (out_strides[d] == 1) || ((in_strides[Is][d] == 1) || ...);
      const std::size_t b = (t_align[d] > 0) ? t_align[d] : (is_fast ? default_tile_size : std::size_t{1});
      block_extents[d]    = std::min(b, extents[d]);
      block_elems *= block_extents[d];
    }
    // Coalesce fast/innermost tiled dimensions up to L1-friendly lengths so
    // affine output/input rows fill complete cache lines inside each macro-block.
    const auto try_grow = [&](const std::size_t dim, const std::size_t target) -> void {
      if (dim >= out_rank || t_align[dim] == 0) {
        return;
      }
      const std::size_t cur_b = block_extents[dim];
      const std::size_t cand  = std::min(extents[dim], md_map_coalesce_tile_extent(t_align[dim], target, 64));
      if (cand > cur_b && (block_elems / cur_b) * cand <= max_block_elems) {
        block_elems        = (block_elems / cur_b) * cand;
        block_extents[dim] = cand;
      }
    };
    const std::size_t fast_target = (in_fast == out_rank) ? std::size_t{64} : std::size_t{16};
    try_grow(out_fast, fast_target);
    try_grow(in_fast, std::size_t{16});
  }

  std::array<std::size_t, out_rank> block_counts{};
  std::size_t total_blocks = 1;
  for (std::size_t d = 0; d < out_rank; ++d) {
    block_counts[d] = (extents[d] + block_extents[d] - 1) / block_extents[d];
    total_blocks *= block_counts[d];
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t item = 0; item < total_blocks; ++item) {
    std::array<std::size_t, out_rank> block_lo{};
    std::array<std::size_t, out_rank> block_hi{};
    std::size_t residue = item;
    if (outer_l) {
      for (std::size_t d = 0; d < out_rank; ++d) {
        const std::size_t bid = residue % block_counts[d];
        residue /= block_counts[d];
        block_lo[d] = bid * block_extents[d];
        block_hi[d] = std::min(extents[d], block_lo[d] + block_extents[d]);
      }
    } else {
      for (std::size_t pos = out_rank; pos > 0; --pos) {
        const std::size_t d   = pos - 1;
        const std::size_t bid = residue % block_counts[d];
        residue /= block_counts[d];
        block_lo[d] = bid * block_extents[d];
        block_hi[d] = std::min(extents[d], block_lo[d] + block_extents[d]);
      }
    }
    std::array<std::size_t, out_rank> sub_lo{};
    std::array<std::size_t, out_rank> sub_len{};
    md_map_split_and_execute_block<0, out_rank>(
      output,
      inputs,
      block_lo,
      block_hi,
      sub_lo,
      sub_len,
      out_strides,
      in_strides,
      order,
      disjoint,
      fn,
      indexes
    );
  }
}

// ---------------------------------------------------------------------------
// Path 5: Direct parallel fallback (arbitrary/custom/non-unit-stride layouts)
// ---------------------------------------------------------------------------

template <class Output, class InputTuple, class Fn, std::size_t... Is>
auto execute_md_map_direct_fallback(
  const Output& output,
  const InputTuple& inputs,
  const std::array<std::size_t, Output::axes_type::size>& extents,
  Fn& fn,
  std::index_sequence<Is...>
) -> void {
  constexpr std::size_t out_rank = Output::axes_type::size;
  std::size_t total              = 1;
  for (std::size_t d = 0; d < out_rank; ++d) {
    total *= extents[d];
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t item = 0; item < total; ++item) {
    std::array<std::size_t, out_rank> coords{};
    std::size_t residue = item;
    for (std::size_t pos = out_rank; pos > 0; --pos) {
      const std::size_t d = pos - 1;
      coords[d]           = residue % extents[d];
      residue /= extents[d];
    }
    const std::size_t out_off = md_map_binding_offset<Output>(output, coords);
    if constexpr (Output::is_inout) {
      const auto cur = output.view().accessor().access(output.view().data_handle(), out_off);
      output.view().accessor().access(output.view().data_handle(), out_off) = std::invoke(
        fn,
        std::as_const(cur),
        std::as_const(
          std::get<Is>(inputs).view().accessor().access(
            std::get<Is>(inputs).view().data_handle(),
            md_map_binding_offset<Output>(std::get<Is>(inputs), coords)
          )
        )...
      );
    } else {
      output.view().accessor().access(output.view().data_handle(), out_off) = std::invoke(
        fn,
        std::as_const(
          std::get<Is>(inputs).view().accessor().access(
            std::get<Is>(inputs).view().data_handle(),
            md_map_binding_offset<Output>(std::get<Is>(inputs), coords)
          )
        )...
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Public-facing inspection & dispatch entry points
// ---------------------------------------------------------------------------

template <class Output, class... Inputs>
[[nodiscard]] auto inspect_md_map_path(const Output& output, const Inputs&... inputs) noexcept -> md_map_path {
  const auto input_tuple = std::forward_as_tuple(inputs...);
  return md_map_plan_path(output, input_tuple, std::make_index_sequence<sizeof...(Inputs)>{});
}

template <class ArgumentTuple, std::size_t... InputIndexes>
auto dispatch_md_map(ArgumentTuple& arguments, std::index_sequence<InputIndexes...> indexes) -> void {
  constexpr std::size_t arg_count = std::tuple_size_v<std::remove_reference_t<ArgumentTuple>>;
  const auto& output              = std::get<0>(arguments);
  const auto inputs               = std::tuple{std::get<InputIndexes + 1>(arguments)...};
  auto&& fn                       = std::get<arg_count - 1>(arguments);

  const auto extents = validate_md_map_runtime(output, inputs, indexes);
  for (const std::size_t ext : extents) {
    if (ext == 0) {
      return;
    }
  }

  const md_map_path path = md_map_plan_path(output, inputs, indexes);
  switch (path) {
  case md_map_path::flat_dense:
    execute_md_map_flat_dense(output, inputs, fn, indexes);
    return;
  case md_map_path::affine_strided:
    execute_md_map_affine_strided(output, inputs, extents, fn, indexes);
    return;
  case md_map_path::tiled_aligned:
    execute_md_map_tiled_aligned(output, inputs, extents, fn, indexes);
    return;
  case md_map_path::blocked_conversion:
    execute_md_map_blocked_conversion(output, inputs, extents, fn, indexes);
    return;
  case md_map_path::direct_fallback:
    execute_md_map_direct_fallback(output, inputs, extents, fn, indexes);
    return;
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_MD_MAP
