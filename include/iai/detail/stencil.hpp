// include/iai/detail/stencil.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_STENCIL
#define INCLUDED_IAI_DETAIL_STENCIL

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include "../neighborhood.hpp"
#include "native_tiled_execution_policy.hpp"
#include "native_tiled_view.hpp"
#include <layout_tiled/detail/macros.hpp>

#include "projected_view.hpp"

namespace iai::detail {

inline constexpr std::size_t stencil_default_cache_budget = 1024UL * 1024UL;

inline auto parse_stencil_cache_budget(std::string_view value) noexcept -> std::size_t {
  if (value.empty()) {
    return 0;
  }
  std::size_t amount               = 0;
  const auto* begin                = value.data();
  const auto* end                  = begin + value.size();
  const auto [suffix_begin, error] = std::from_chars(begin, end, amount);
  if (error != std::errc{}) {
    return 0;
  }
  const std::string_view suffix(suffix_begin, end);
  std::size_t unit = 1;
  if (suffix == "KiB") {
    unit = 1024;
  } else if (suffix == "MiB") {
    unit = 1024UL * 1024UL;
  } else if (suffix == "GiB") {
    unit = 1024UL * 1024UL * 1024UL;
  } else if (!suffix.empty() && suffix != "B") {
    return 0;
  }
  return amount <= std::numeric_limits<std::size_t>::max() / unit ? amount * unit : 0;
}

inline auto stencil_cache_budget_from_environment(const char* name) noexcept -> std::size_t {
  const auto* value = std::getenv(name);
  return value == nullptr ? 0 : parse_stencil_cache_budget(value);
}

struct stencil_cache_budgets {
  // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes)
  std::size_t private_bytes{}, shared_bytes{};

  [[nodiscard]] constexpr auto per_worker(std::size_t workers, std::size_t fallback) const noexcept -> std::size_t {
    if (shared_bytes == 0) {
      return private_bytes == 0 ? fallback : private_bytes;
    }
    const auto share = std::max(std::size_t{1}, shared_bytes / std::max(std::size_t{1}, workers));
    return private_bytes == 0 ? share : std::min(private_bytes, share);
  }
};

inline auto
stencil_host_cache_budget(std::size_t workers, std::size_t fallback = stencil_default_cache_budget) noexcept
  -> std::size_t {
  static const stencil_cache_budgets budgets{
    stencil_cache_budget_from_environment("IAI_PLC_BUDGET"),
    stencil_cache_budget_from_environment("IAI_SLC_BUDGET")
  };
  return budgets.per_worker(workers, fallback);
}

// Offline experiments only. Specialize before instantiating a stencil; normal
// calls retain the deterministic policy below. A nonzero shape uses the same
// zero-aligned logical work grid for affine and native storage. Storage pieces
// remain independent of these worker partitions.
template <std::size_t Rank>
struct stencil_experiment_policy {
  static constexpr std::array<std::size_t, Rank> work_shape{};
  static constexpr int work_left            = -1; // -1: storage order, 0: right, 1: left
  static constexpr int inner_left           = -1;
  static constexpr bool ordinary_access     = true;
  static constexpr std::size_t packet_bytes = 0; // zero: compiled backend
};

template <std::size_t Rank>
inline constexpr bool stencil_experiment_shape = [] -> auto {
  for (auto extent : stencil_experiment_policy<Rank>::work_shape) {
    if (extent == 0) {
      return false;
    }
  }
  return true;
}();

template <class View>
consteval auto stencil_mapping_supported() -> bool {
  if constexpr (!mdspan_view<View>) {
    return false;
  } else {
    using mapping         = typename View::mapping_type;
    using layout          = typename View::layout_type;
    constexpr bool affine = std::same_as<layout, std::layout_right> || std::same_as<layout, std::layout_left>
                            || std::same_as<layout, std::layout_stride>;
    return any_recognized_layout_tiled_mapping<mapping>
           || (affine && std::same_as<mapping, typename layout::template mapping<typename View::extents_type>>);
  }
}

template <class Axes, class Output, class Input, class Points, class Updater>
consteval auto valid_stencil_call() -> bool {
  if constexpr (!valid_stencil_axes<Axes>()
                || !mdspan_view<Output> || !mdspan_view<Input> || !is_neighborhood<Points>) {
    return false;
  } else {
    if constexpr (Output::rank() != Axes::size || Input::rank() != Axes::size
                  || !std::same_as<Axes, typename Points::axes_type> || !stencil_mapping_supported<Output>()
                  || !stencil_mapping_supported<Input>() || std::is_const_v<typename Output::element_type>
                  || !std::is_constructible_v<typename Input::value_type, typename Input::reference>) {
      return false;
    } else {
      for (std::size_t d = 0; d < Axes::size; ++d) {
        if (Output::static_extent(d) != std::dynamic_extent && Input::static_extent(d) != std::dynamic_extent
            && Output::static_extent(d) != Input::static_extent(d)) {
          return false;
        }
      }
      if constexpr (recognized_layout_tiled_mdspan<Output> && recognized_layout_tiled_mdspan<Input>) {
        if (layout_tiled_mapping_traits<typename Output::mapping_type>::tile_extents
            != layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents) {
          return false;
        }
      }
      using neighbors = std::array<typename Input::value_type, Points::size>;
      if constexpr (!std::is_invocable_v<Updater&, neighbors>) {
        return false;
      } else {
        using result_t = std::invoke_result_t<Updater&, neighbors>;
        return std::is_assignable_v<typename Output::reference, result_t>;
      }
    }
  }
}

// Unsigned magnitude is defined even for PTRDIFF_MIN.
constexpr auto stencil_magnitude(std::ptrdiff_t value) noexcept -> std::size_t {
  return value >= 0 ? static_cast<std::size_t>(value) : static_cast<std::size_t>(-(value + 1)) + 1;
}

constexpr auto stencil_shift(std::size_t coordinate, std::ptrdiff_t displacement) noexcept -> std::size_t {
  return displacement >= 0 ? coordinate + stencil_magnitude(displacement)
                           : coordinate - stencil_magnitude(displacement);
}

template <std::size_t Rank>
struct stencil_box {
  std::array<std::size_t, Rank> begin{};
  std::array<std::size_t, Rank> end{};
};

template <class Output, class Input, class Points>
auto stencil_interior(const Output& output, [[maybe_unused]] const Input& input, const Points& points) {
  stencil_box<Points::rank> box;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    assert(output.extent(d) == input.extent(d) && "iai::stencil: incompatible logical extents");
    const auto extent = static_cast<std::size_t>(output.extent(d));
    std::size_t lower = 0;
    std::size_t upper = 0;
    for (std::size_t p = 0; p < Points::size; ++p) {
      const auto displacement = points[p][d];
      if (displacement < 0) {
        lower = std::max(lower, stencil_magnitude(displacement));
      } else {
        upper = std::max(upper, stencil_magnitude(displacement));
      }
    }
    // Avoid underflow and make every empty interval canonical.
    if (lower >= extent || upper >= extent - lower) {
      box.begin[d] = box.end[d] = 0;
    } else {
      box.begin[d] = lower;
      box.end[d]   = extent - upper;
    }
  }
  return box;
}

template <class Output, class Input>
void stencil_assert_no_overlap(const Output& output, const Input& input) {
#ifndef NDEBUG
  if constexpr (std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
                && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>) {
    const auto output_span         = static_cast<std::size_t>(output.mapping().required_span_size());
    const auto input_span          = static_cast<std::size_t>(input.mapping().required_span_size());
    const void* const output_begin = static_cast<const void*>(output.data_handle());
    const void* const input_begin  = static_cast<const void*>(input.data_handle());
    const void* const output_end   = static_cast<const void*>(output.data_handle() + output_span);
    const void* const input_end    = static_cast<const void*>(input.data_handle() + input_span);
    assert(
      (output_span == 0 || input_span == 0 || std::less_equal<const void*>{}(output_end, input_begin)
       || std::less_equal<const void*>{}(input_end, output_begin))
      && "iai::stencil: output overlaps input"
    );
  }
#else
  (void)output;
  (void)input;
#endif
}

template <class View>
consteval auto stencil_inner_left() -> bool {
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    return std::
      same_as<typename layout_tiled_mapping_traits<typename View::mapping_type>::inner_layout_type, std::layout_left>;
  } else {
    return std::same_as<typename View::layout_type, std::layout_left>;
  }
}

template <class View>
consteval auto stencil_outer_left() -> bool {
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    return std::
      same_as<typename layout_tiled_mapping_traits<typename View::mapping_type>::outer_layout_type, std::layout_left>;
  } else {
    return stencil_inner_left<View>();
  }
}

template <class Output, class Input, bool Left = stencil_inner_left<Output>()>
consteval auto stencil_block_shape() {
  if constexpr (recognized_layout_tiled_mdspan<Output>) {
    return layout_tiled_mapping_traits<typename Output::mapping_type>::tile_extents;
  } else if constexpr (recognized_layout_tiled_mdspan<Input>) {
    return layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  } else {
    // A logical block over unchanged affine storage; bound its nominal input
    // plus output footprint, independently of physical native tile geometry.
    std::array<std::size_t, Output::rank()> shape{};
    shape.fill(1);
    constexpr auto bytes = sizeof(typename Output::value_type) + sizeof(typename Input::value_type);
    // Longer contiguous segments amortize region setup and sustain streaming
    // bandwidth. The host work planner applies the configured budget to this seed.
    constexpr std::size_t inner_limit = Output::rank() == 1 ? 128 : 1024;
    std::size_t remaining             = std::max(std::size_t{1}, stencil_default_cache_budget / bytes);
    for (std::size_t position = 0; position < Output::rank(); ++position) {
      const auto d = Left ? position : Output::rank() - 1 - position;
      shape[d]     = std::min(remaining, position == 0 ? inner_limit : std::size_t{16});
      remaining /= shape[d];
    }
    return shape;
  }
}

template <class View, std::size_t... Dimensions>
IAI_ALWAYS_INLINE auto stencil_mapping_offset(
  const View& view,
  const std::array<std::size_t, View::rank()>& coordinates,
  std::index_sequence<Dimensions...>
) -> std::size_t {
  return static_cast<std::size_t>(view.mapping()(static_cast<typename View::index_type>(coordinates[Dimensions])...));
}

template <class View>
IAI_ALWAYS_INLINE auto stencil_strides(const View& view) {
  std::array<std::size_t, View::rank()> result{};
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    for (std::size_t d = 0; d < View::rank(); ++d) {
      result[d] = static_cast<std::size_t>(View::mapping_type::tstride(static_cast<typename View::rank_type>(d)));
    }
  } else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    for (std::size_t d = 0; d < View::rank(); ++d) {
      result[d] = static_cast<std::size_t>(view.mapping().elem_step(static_cast<typename View::rank_type>(d)));
    }
  } else {
    for (std::size_t d = 0; d < View::rank(); ++d) {
      result[d] = static_cast<std::size_t>(view.mapping().stride(d));
    }
  }
  return result;
}

// Binding keeps the original accessor and handle even when offset_policy has a
// different handle type. The fixed origin is an access offset, never a pointer
// before the allocation; ordinary pointer arithmetic is folded by the compiler.
template <class View, std::size_t Count = 1>
struct stencil_affine_access {
  typename View::accessor_type accessor;         // NOLINT(misc-non-private-member-variables-in-classes)
  typename View::data_handle_type handle;        // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, Count> origins;        // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, View::rank()> strides; // NOLINT(misc-non-private-member-variables-in-classes)

  template <std::size_t Point = 0>
  IAI_ALWAYS_INLINE auto at(std::size_t relative) const -> decltype(auto) {
    return accessor.access(handle, origins[Point] + relative);
  }
};

template <class View>
IAI_ALWAYS_INLINE auto
bind_stencil_origin(const View& view, const std::array<std::size_t, View::rank()>& coordinates) {
  return stencil_affine_access<View>{
    view.accessor(),
    view.data_handle(),
    {stencil_mapping_offset(view, coordinates, std::make_index_sequence<View::rank()>{})},
    stencil_strides(view)
  };
}

template <std::size_t Point, class Input, class Points>
IAI_ALWAYS_INLINE auto
stencil_point_origin(const Input& input, const Points& points, const std::array<std::size_t, Points::rank>& begin) {
  auto shifted = begin;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    shifted[d] = stencil_shift(begin[d], points[Point][d]);
  }
  return stencil_mapping_offset(input, shifted, std::make_index_sequence<Input::rank()>{});
}

template <class Input, class Points, std::size_t... P>
IAI_ALWAYS_INLINE auto bind_stencil_inputs(
  const Input& input,
  const Points& points,
  const std::array<std::size_t, Points::rank>& begin,
  std::index_sequence<P...>
) {
  return stencil_affine_access<Input, Points::size>{
    input.accessor(),
    input.data_handle(),
    {stencil_point_origin<P>(input, points, begin)...},
    stencil_strides(input)
  };
}

// Keep access and conversion in the assignment expression for proxy references
// and callable results whose lifetime is tied to the neighbor array.
template <class Updater, class Destination, class Neighbors>
IAI_ALWAYS_INLINE void stencil_apply(Updater& updater, Destination destination, Neighbors neighbors) {
  destination() = std::invoke(updater, neighbors());
}

template <class Output, class Input, class Updater, std::size_t Count, std::size_t... P>
IAI_ALWAYS_INLINE void stencil_update(
  const stencil_affine_access<Output>& output,
  const stencil_affine_access<Input, Count>& inputs,
  std::size_t output_offset,
  std::size_t input_offset,
  Updater& updater,
  std::index_sequence<P...>
) {
  stencil_apply(
    updater,
    [&]() IAI_ALWAYS_INLINE_ATTR -> decltype(auto) { return output.at(output_offset); },
    [&] IAI_ALWAYS_INLINE_ATTR -> auto {
      return std::array<typename Input::value_type, Count>{inputs.template at<P>(input_offset)...};
    }
  );
}

template <std::size_t Length = 0, bool Simd = false, class Output, class Input, std::size_t Count, class Updater>
IAI_ALWAYS_INLINE void stencil_segment_loop(
  const stencil_affine_access<Output>& output,
  const stencil_affine_access<Input, Count>& inputs,
  std::size_t begin,
  std::size_t end,
  std::size_t output_stride,
  std::size_t input_stride,
  Updater& updater,
  std::size_t output_base = 0,
  std::size_t input_base  = 0
) {
  const auto length = Length == 0 ? end - begin : Length;
  if constexpr (Simd) {
    // This executor is selected only after both inner strides compare equal to one.
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#pragma omp simd
#endif
    for (std::size_t i = 0; i < length; ++i) {
      stencil_update(
        output,
        inputs,
        output_base + begin + i,
        input_base + begin + i,
        updater,
        std::make_index_sequence<Count>{}
      );
    }
  } else {
    for (std::size_t i = 0; i < length; ++i) {
      stencil_update(
        output,
        inputs,
        output_base + (begin + i) * output_stride,
        input_base + (begin + i) * input_stride,
        updater,
        std::make_index_sequence<Count>{}
      );
    }
  }
}

template <bool Left, bool Simd, std::size_t Depth = 0, class Output, class Input, std::size_t Count, class Updater>
IAI_ALWAYS_INLINE void stencil_affine_loop(
  const stencil_affine_access<Output>& output,
  const stencil_affine_access<Input, Count>& inputs,
  const std::array<std::size_t, Output::rank()>& extents,
  Updater& updater,
  std::size_t output_offset = 0,
  std::size_t input_offset  = 0
) {
  constexpr auto dimension = Left ? Output::rank() - 1 - Depth : Depth;
  const auto count         = extents[dimension];
  const auto output_stride = output.strides[dimension];
  const auto input_stride  = inputs.strides[dimension];
  if constexpr (Depth + 1 == Output::rank()) {
    stencil_segment_loop<0, Simd>(
      output,
      inputs,
      0,
      count,
      output_stride,
      input_stride,
      updater,
      output_offset,
      input_offset
    );
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      stencil_affine_loop<Left, Simd, Depth + 1>(
        output,
        inputs,
        extents,
        updater,
        output_offset + i * output_stride,
        input_offset + i * input_stride
      );
    }
  }
}

template <class Output, class Input>
inline constexpr bool stencil_ordinary_access
  = stencil_experiment_policy<Output::rank()>::ordinary_access
    && std::is_arithmetic_v<typename Output::value_type> && std::is_arithmetic_v<typename Input::value_type>
    && !std::is_volatile_v<typename Output::element_type> && !std::is_volatile_v<typename Input::element_type>
    && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
    && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>;

template <class Output, class Input>
inline constexpr bool stencil_select_affine_inner
  = std::same_as<typename Output::layout_type, std::layout_stride> && !any_recognized_layout_tiled_mdspan<Input>
    && stencil_ordinary_access<Output, Input>;

template <class Output, class Input>
inline constexpr bool stencil_ordinary_affine
  = stencil_ordinary_access<Output, Input> && !any_recognized_layout_tiled_mdspan<Output>
    && !any_recognized_layout_tiled_mdspan<Input>;

// Keep the disjoint handles on the actual kernel boundary. Tap origins and
// strides are offsets from these handles, even for cropped or padded views.
template <bool Left, class Output, class Input, std::size_t Count, class Updater>
IAI_NOINLINE void stencil_restricted_affine_block(
  typename Output::element_type* IAI_RESTRICT destination,
  typename Input::element_type* IAI_RESTRICT source,
  stencil_affine_access<Output> output,
  stencil_affine_access<Input, Count> inputs,
  const std::array<std::size_t, Output::rank()>& extents,
  Updater& updater
) {
  constexpr auto inner  = Left ? 0 : Output::rank() - 1;
  output.handle         = destination;
  inputs.handle         = source;
  output.strides[inner] = 1;
  inputs.strides[inner] = 1;
  // Let the compiler vectorize the restricted loop when the updater permits it.
  stencil_affine_loop<Left, false>(output, inputs, extents, updater);
}

template <bool Left, class Output, class Input, class Points, class Updater>
IAI_ALWAYS_INLINE void execute_stencil_region(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& box,
  Updater& updater,
  std::size_t inner = Left ? 0 : Points::rank - 1
) {
  auto bound_output = bind_stencil_origin(output, box.begin);
  auto bound_inputs = bind_stencil_inputs(input, points, box.begin, std::make_index_sequence<Points::size>{});
  std::array<std::size_t, Points::rank> extents{};
  for (std::size_t d = 0; d < Points::rank; ++d) {
    extents[d] = box.end[d] - box.begin[d];
  }
  if constexpr (stencil_ordinary_access<Output, Input>) {
    constexpr auto default_inner = Left ? 0 : Points::rank - 1;
    const auto axis              = stencil_select_affine_inner<Output, Input> ? inner : default_inner;
    if (bound_output.strides[axis] == 1 && bound_inputs.strides[axis] == 1) {
      if constexpr (stencil_select_affine_inner<Output, Input>) {
        // Tap origins keep their logical coordinates and descriptor order.
        std::swap(extents[default_inner], extents[axis]);
        std::swap(bound_output.strides[default_inner], bound_output.strides[axis]);
        std::swap(bound_inputs.strides[default_inner], bound_inputs.strides[axis]);
      }
      if constexpr (stencil_ordinary_affine<Output, Input>) {
        stencil_restricted_affine_block<Left>(
          output.data_handle(),
          input.data_handle(),
          bound_output,
          bound_inputs,
          extents,
          updater
        );
      } else {
        stencil_affine_loop<Left, true>(bound_output, bound_inputs, extents, updater);
      }
      return;
    }
  }
  stencil_affine_loop<Left, false>(bound_output, bound_inputs, extents, updater);
}

// Worker partitions are independent of physical tiles. Native pieces below
// still stop at storage boundaries before constructing affine row accesses.
template <std::size_t Rank>
struct stencil_halo {
  std::array<std::size_t, Rank> lower{}, upper{};
  bool axial = true;
};

template <class Points>
constexpr auto stencil_halo_shape(const Points& points) {
  stencil_halo<Points::rank> result;
  for (std::size_t p = 0; p < Points::size; ++p) {
    std::size_t shifted_axes = 0;
    for (std::size_t d = 0; d < Points::rank; ++d) {
      const auto offset = points[p][d];
      shifted_axes += offset != 0;
      auto& side = offset < 0 ? result.lower[d] : result.upper[d];
      side       = std::max(side, stencil_magnitude(offset));
    }
    result.axial = result.axial && shifted_axes <= 1;
  }
  return result;
}

constexpr auto stencil_saturated_add(std::size_t a, std::size_t b) -> std::size_t {
  return b > std::numeric_limits<std::size_t>::max() - a ? std::numeric_limits<std::size_t>::max() : a + b;
}

constexpr auto stencil_saturated_multiply(std::size_t a, std::size_t b) -> std::size_t {
  return a != 0 && b > std::numeric_limits<std::size_t>::max() / a ? std::numeric_limits<std::size_t>::max() : a * b;
}

template <class Output, class Input, std::size_t Rank>
constexpr auto stencil_partition_bytes(const std::array<std::size_t, Rank>& shape, const stencil_halo<Rank>& halo)
  -> std::size_t {
  std::size_t volume = 1;
  for (const auto extent : shape) {
    volume = stencil_saturated_multiply(volume, extent);
  }
  std::size_t input_volume = volume;
  if (halo.axial) {
    // Union bound for axis-aligned shifted boxes: count halo strips rather
    // than complete neighbor tiles or the empty corners of a dense halo box.
    for (std::size_t d = 0; d < Rank; ++d) {
      auto strip = stencil_saturated_add(halo.lower[d], halo.upper[d]);
      for (std::size_t other = 0; other < Rank; ++other) {
        if (other != d) {
          strip = stencil_saturated_multiply(strip, shape[other]);
        }
      }
      input_volume = stencil_saturated_add(input_volume, strip);
    }
  } else {
    input_volume = 1;
    for (std::size_t d = 0; d < Rank; ++d) {
      const auto extent = stencil_saturated_add(shape[d], stencil_saturated_add(halo.lower[d], halo.upper[d]));
      input_volume      = stencil_saturated_multiply(input_volume, extent);
    }
  }
  return stencil_saturated_add(
    stencil_saturated_multiply(volume, sizeof(typename Output::value_type)),
    stencil_saturated_multiply(input_volume, sizeof(typename Input::value_type))
  );
}

// Native and mixed operands keep a zero-aligned physical grid. Pure affine
// blocks start at the admitted interior, avoiding an artificial cropped slab.
template <bool Aligned>
constexpr auto stencil_axis_work_count(std::size_t extent, std::size_t begin, std::size_t end) -> std::size_t {
  if constexpr (Aligned) {
    return (end - 1) / extent - begin / extent + 1;
  } else {
    return (end - begin - 1) / extent + 1;
  }
}

template <bool Aligned = true, std::size_t Rank>
auto stencil_work_count(const std::array<std::size_t, Rank>& shape, const stencil_box<Rank>& interior) -> std::size_t {
  std::size_t result = 1;
  for (std::size_t d = 0; d < Rank; ++d) {
    const auto count = stencil_axis_work_count<Aligned>(shape[d], interior.begin[d], interior.end[d]);
    result           = stencil_saturated_multiply(result, count);
  }
  return result;
}

template <bool Left, class Output, class Input, class Points>
auto stencil_execution_shape(
  [[maybe_unused]] const Output& output,
  const Input&,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  std::size_t workers,
  std::size_t selected_inner = Left ? 0 : Points::rank - 1,
  bool within_worker         = false
) {
  if constexpr (stencil_experiment_shape<Points::rank>) {
    return stencil_experiment_policy<Points::rank>::work_shape;
  }
  auto shape            = stencil_block_shape<Output, Input, Left>();
  constexpr bool native = recognized_layout_tiled_mdspan<Output> || recognized_layout_tiled_mdspan<Input>;
  constexpr bool work_left
    = std::same_as<typename Output::layout_type, std::layout_stride> ? Left : stencil_outer_left<Output>();
  const auto budget            = stencil_host_cache_budget(workers);
  const auto minimum_work      = within_worker ? std::size_t{1} : workers;
  const auto halo              = stencil_halo_shape(points);
  constexpr auto default_inner = Left ? 0 : Points::rank - 1;
  const auto inner             = stencil_select_affine_inner<Output, Input> ? selected_inner : default_inner;
  const auto axis              = [&](std::size_t d) -> std::size_t {
    return d == default_inner ? inner : (d == inner ? default_inner : d);
  };
  if constexpr (!native) {
    std::swap(shape[default_inner], shape[inner]);
    for (std::size_t d = 0; d < Points::rank; ++d) {
      shape[d] = std::min(shape[d], interior.end[d] - interior.begin[d]);
    }
  }
  // Split slow inner dimensions first; a split remains a divisor of a native
  // extent. Contiguous output rows stay whole whenever other axes suffice.
  const auto shrink = [&](auto& candidate) -> auto {
    for (std::size_t position = 0; position < Points::rank; ++position) {
      const auto d = axis(Left ? Points::rank - 1 - position : position);
      if (candidate[d] > 1) {
        const auto half = candidate[d] / 2;
        candidate[d]    = candidate[d] % half == 0 ? half : 1;
        return true;
      }
    }
    return false;
  };
  while (stencil_partition_bytes<Output, Input>(shape, halo) > budget && shrink(shape)) {}
  while (stencil_work_count<native>(shape, interior) < minimum_work && shrink(shape)) {}
  if constexpr (!native && Points::rank > 1) {
    // A dense stencil needs the neighboring planes as well as the current
    // row. Let balanced blocks compete on volume when even one plane's live
    // footprint needs more cache than this worker has available.
    bool prefer_rows = within_worker;
    if (within_worker && !halo.axial) {
      std::array<std::size_t, Points::rank> plane{};
      for (std::size_t d = 0; d < Points::rank; ++d) {
        plane[d] = interior.end[d] - interior.begin[d];
      }
      plane[axis(Left ? Points::rank - 1 : 0)] = 1;
      prefer_rows                              = stencil_partition_bytes<Output, Input>(plane, halo) <= budget;
    }
    // Retain the streaming candidate, then grow four bounded aspect ratios.
    // Footprint per useful output chooses the next axis; final selection first
    // maximizes useful volume, then contiguous length, then minimizes bytes.
    const auto volume = [](const auto& candidate) -> auto {
      std::size_t result = 1;
      for (const auto extent : candidate) {
        result = stencil_saturated_multiply(result, extent);
      }
      return result;
    };
    auto best_volume       = volume(shape);
    auto best_bytes        = stencil_partition_bytes<Output, Input>(shape, halo);
    const auto longest_run = within_worker ? interior.end[inner] - interior.begin[inner] : std::size_t{1024};
    for (const std::size_t run : {std::size_t{8}, std::size_t{32}, std::size_t{128}, longest_run}) {
      std::array<std::size_t, Points::rank> candidate;
      candidate.fill(1);
      candidate[inner] = std::min(run, interior.end[inner] - interior.begin[inner]);
      if (stencil_partition_bytes<Output, Input>(candidate, halo) > budget
          || stencil_work_count<native>(candidate, interior) < minimum_work) {
        continue;
      }
      // Each successful step doubles one extent, so this bound is independent
      // of object dimensions and no unbounded search is performed.
      for (std::size_t step = 0; step < Points::rank * 10; ++step) {
        auto next        = candidate;
        auto next_volume = volume(candidate);
        auto next_bytes  = stencil_partition_bytes<Output, Input>(candidate, halo);
        bool grew        = false;
        for (std::size_t position = 0; position < Points::rank; ++position) {
          const auto d     = axis(Left ? position : Points::rank - 1 - position);
          auto trial       = candidate;
          const auto limit = std::min(interior.end[d] - interior.begin[d], d == inner ? run : std::size_t{64});
          if (trial[d] >= limit) {
            continue;
          }
          trial[d]         = std::min(limit, trial[d] * 2);
          const auto bytes = stencil_partition_bytes<Output, Input>(trial, halo);
          if (bytes > budget || stencil_work_count<native>(trial, interior) < minimum_work) {
            continue;
          }
          const auto useful = volume(trial);
          if (!grew
              || static_cast<double>(useful) * static_cast<double>(next_bytes)
                   > static_cast<double>(next_volume) * static_cast<double>(bytes)) {
            next        = trial;
            next_volume = useful;
            next_bytes  = bytes;
            grew        = true;
          }
        }
        if (!grew) {
          break;
        }
        candidate = next;
      }
      const auto useful      = volume(candidate);
      const auto bytes       = stencil_partition_bytes<Output, Input>(candidate, halo);
      const auto wider       = candidate[inner] > shape[inner];
      const auto equal_width = candidate[inner] == shape[inner];
      const auto better_footprint
        = useful > best_volume || (useful == best_volume && (wider || (equal_width && bytes < best_bytes)));
      // Worker ownership is already fixed. Favor a longer vectorizable run
      // before useful volume so each row is restarted as rarely as possible.
      if (prefer_rows && !equal_width ? wider : better_footprint) {
        shape       = candidate;
        best_volume = useful;
        best_bytes  = bytes;
      }
    }
  }
  if constexpr (native) {
    constexpr auto tile = stencil_block_shape<Output, Input, Left>();
    // Group neighboring complete small tiles, bounded by the footprint and
    // sufficient independent work. Split dimensions are never re-expanded.
    for (std::size_t position = 0; position < Points::rank; ++position) {
      const auto d = work_left ? position : Points::rank - 1 - position;
      while (shape[d] >= tile[d] && shape[d] <= std::numeric_limits<std::size_t>::max() / 2) {
        auto candidate = shape;
        candidate[d] *= 2;
        if (candidate[d] > interior.end[d] || stencil_partition_bytes<Output, Input>(candidate, halo) > budget
            || stencil_work_count<native>(candidate, interior) < workers) {
          break;
        }
        shape = candidate;
      }
    }
  }
  return shape;
}

template <bool Left, class Output>
consteval auto stencil_work_left() -> bool {
  constexpr auto order = stencil_experiment_policy<Output::rank()>::work_left;
  return order < 0
           ? (std::same_as<typename Output::layout_type, std::layout_stride> ? Left : stencil_outer_left<Output>())
           : order == 1;
}

template <class Output, class Input, std::size_t Rank>
auto stencil_affine_inner_axis(
  const Output& output,
  const Input& input,
  const stencil_box<Rank>& interior,
  std::size_t preferred
) -> std::size_t {
  const auto contiguous = [&](std::size_t axis) -> bool {
    return output.mapping().stride(axis) == 1 && input.mapping().stride(axis) == 1
           && interior.end[axis] - interior.begin[axis] > 1;
  };
  if (!contiguous(preferred)) {
    for (std::size_t axis = 0; axis < Rank; ++axis) {
      if (contiguous(axis)) {
        return axis;
      }
    }
  }
  return preferred;
}

// Inspect outside timing. These are planner bounds, not measured cache traffic
// or residency. Empty interiors produce no work and never enter grid decoding.
template <std::size_t Rank>
struct stencil_work_plan {
  std::array<std::size_t, Rank> shape{}, first{}, counts{}, origin{};
  std::size_t work_count      = 0;
  std::size_t footprint_bytes = 0;
  std::size_t inner           = 0;
  bool zero_aligned           = false;
  bool left                   = false;
};

template <bool Left, bool ModelFootprint = true, class Output, class Input, class Points>
auto inspect_stencil_work_plan(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  std::size_t workers
) {
  using experiment = stencil_experiment_policy<Points::rank>;
  static_assert(experiment::work_left >= -1 && experiment::work_left <= 1);
  static_assert(experiment::inner_left >= -1 && experiment::inner_left <= 1);
  static_assert(experiment::packet_bytes == 0 || experiment::packet_bytes == 16 || experiment::packet_bytes == 32);
  static_assert(
    stencil_experiment_shape<Points::rank> || [] -> auto {
      for (auto extent : experiment::work_shape) {
        if (extent != 0) {
          return false;
        }
      }
      return true;
    }(),
    "experiment work shape must be entirely zero or entirely positive"
  );
  constexpr bool native  = recognized_layout_tiled_mdspan<Output> || recognized_layout_tiled_mdspan<Input>;
  constexpr bool aligned = native || stencil_experiment_shape<Points::rank>;
  stencil_work_plan<Points::rank> result;
  result.zero_aligned = aligned;
  result.left         = stencil_work_left<Left, Output>();
  result.inner        = Left ? 0 : Points::rank - 1;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    if (interior.begin[d] >= interior.end[d]) {
      return result;
    }
  }
  if constexpr (experiment::inner_left < 0 && stencil_select_affine_inner<Output, Input>) {
    result.inner = stencil_affine_inner_axis(output, input, interior, result.inner);
  }
  result.shape = stencil_execution_shape<Left>(output, input, points, interior, workers, result.inner);
  if constexpr (ModelFootprint) {
    result.footprint_bytes = stencil_partition_bytes<Output, Input>(result.shape, stencil_halo_shape(points));
  }
  result.work_count = 1;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    result.first[d]   = aligned ? interior.begin[d] / result.shape[d] : 0;
    result.origin[d]  = aligned ? 0 : interior.begin[d];
    result.counts[d]  = stencil_axis_work_count<aligned>(result.shape[d], interior.begin[d], interior.end[d]);
    result.work_count = stencil_saturated_multiply(result.work_count, result.counts[d]);
  }
  return result;
}

template <bool Left, std::size_t Rank>
auto stencil_work_box(const stencil_work_plan<Rank>& plan, const stencil_box<Rank>& interior, std::size_t index) {
  stencil_box<Rank> box;
  for (std::size_t position = 0; position < Rank; ++position) {
    const auto d      = Left ? position : Rank - 1 - position;
    const auto origin = (plan.first[d] + index % plan.counts[d]) * plan.shape[d] + plan.origin[d];
    index /= plan.counts[d];
    box.begin[d] = std::max(origin, interior.begin[d]);
    box.end[d]   = origin + std::min(plan.shape[d], interior.end[d] - origin);
  }
  return box;
}

// A bounded native adjacency description. Per-point combination tables cover
// only dimensions in which that point can cross a tile, not a Cartesian
// product of all footprint cuts. A radius-eight axial star needs seven sources.
inline constexpr std::size_t stencil_source_capacity = 128;

template <std::size_t Rank, std::size_t Count>
struct stencil_native_plan {
  static constexpr std::size_t combinations = std::size_t{1} << std::min(Rank, std::size_t{7});
  using tile_delta                          = std::array<std::ptrdiff_t, Rank>;
  std::array<tile_delta, Count> base_tiles{};
  std::array<std::array<std::size_t, Rank>, Count> residues{};
  std::array<std::array<std::size_t, combinations>, Count> sources{};
  std::array<tile_delta, stencil_source_capacity> source_tiles{};
  std::size_t source_count = 0;
  bool cacheable           = true;
};

constexpr auto stencil_floor_tile(std::ptrdiff_t displacement, std::size_t extent) -> std::ptrdiff_t {
  const auto magnitude = stencil_magnitude(displacement);
  auto quotient        = magnitude / extent;
  if (displacement >= 0) {
    return static_cast<std::ptrdiff_t>(quotient);
  }
  quotient += magnitude % extent != 0;
  return -static_cast<std::ptrdiff_t>(quotient - 1) - 1;
}

template <class Input, class Points>
constexpr auto make_stencil_native_plan(const Points& points) {
  constexpr auto tile = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  stencil_native_plan<Points::rank, Points::size> plan;
  for (std::size_t p = 0; p < Points::size; ++p) {
    std::size_t variables = 0;
    for (std::size_t d = 0; d < Points::rank; ++d) {
      const auto offset     = points[p][d];
      const auto remainder  = stencil_magnitude(offset) % tile[d];
      plan.base_tiles[p][d] = stencil_floor_tile(offset, tile[d]);
      plan.residues[p][d]   = offset >= 0 || remainder == 0 ? remainder : tile[d] - remainder;
      variables += remainder != 0;
    }
    if (variables > 7) {
      plan.cacheable = false;
      continue;
    }
    for (std::size_t combination = 0; combination < (std::size_t{1} << variables); ++combination) {
      auto delta      = plan.base_tiles[p];
      std::size_t bit = 0;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        if (plan.residues[p][d] != 0) {
          delta[d] += static_cast<std::ptrdiff_t>((combination >> bit++) & 1UL);
        }
      }
      std::size_t source = 0;
      while (source < plan.source_count && plan.source_tiles[source] != delta) {
        ++source;
      }
      if (source == stencil_source_capacity) {
        plan.cacheable = false;
      } else if (source == plan.source_count) {
        plan.source_tiles[plan.source_count++] = delta;
      }
      plan.sources[p][combination] = source;
    }
  }
  return plan;
}

template <class Input, class Points>
inline constexpr auto static_stencil_native_plan = make_stencil_native_plan<Input>(Points{});

template <class View>
IAI_ALWAYS_INLINE auto stencil_outer_strides(const View& view) {
  std::array<std::size_t, View::rank()> result{};
  if constexpr (any_recognized_layout_tiled_mdspan<View>) {
    const auto strides = view.mapping().tile_grid_strides();
    for (std::size_t d = 0; d < View::rank(); ++d) {
      result[d] = static_cast<std::size_t>(strides[d]);
    }
  }
  return result;
}

template <std::size_t Capacity = stencil_source_capacity>
struct stencil_source_cache {
  std::array<std::size_t, Capacity> origins{};
  std::array<bool, Capacity> valid{};
};

template <bool Full, std::size_t Capacity = stencil_source_capacity, std::size_t Rank, std::size_t Count>
auto bind_stencil_source_tiles(
  const stencil_native_plan<Rank, Count>& plan,
  const std::array<std::size_t, Rank>& tile,
  const std::array<std::size_t, Rank>& grid,
  const std::array<std::size_t, Rank>& outer_strides
) {
  stencil_source_cache<Capacity> cache;
  if (!plan.cacheable) {
    return cache;
  }
  assert(plan.source_count <= Capacity);
  for (std::size_t source = 0; source < plan.source_count; ++source) {
    std::size_t origin = 0;
    bool valid         = true;
    for (std::size_t d = 0; d < Rank; ++d) {
      const auto delta     = plan.source_tiles[source][d];
      const auto magnitude = stencil_magnitude(delta);
      if constexpr (!Full) {
        if (delta < 0 ? magnitude > tile[d] : magnitude >= grid[d] - tile[d]) {
          valid = false;
          break;
        }
      }
      origin += stencil_shift(tile[d], delta) * outer_strides[d];
    }
    cache.origins[source] = origin;
    cache.valid[source]   = valid;
  }
  return cache;
}

template <std::size_t Point, class Input, class Points, class Cache>
IAI_ALWAYS_INLINE auto stencil_native_row_origin(
  const stencil_native_plan<Points::rank, Points::size>& plan,
  const Cache& cache,
  const std::array<std::size_t, Points::rank>& tile,
  const std::array<std::size_t, Points::rank>& local,
  const std::array<std::size_t, Points::rank>& outer_strides,
  const std::array<std::size_t, Points::rank>& inner_strides
) -> std::size_t {
  // Recover typed metadata here: this helper may be inlined into an outlined
  // origin constructor whose runtime plan reference hides compile-time facts.
  const auto& active_plan = [&]() -> const stencil_native_plan<Points::rank, Points::size>& {
    if constexpr (Points::is_static) {
      return static_stencil_native_plan<Input, Points>;
    } else {
      return plan;
    }
  }();
  constexpr auto shape = layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  std::size_t inner = 0, origin = 0, combination = 0, bit = 0;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    const auto residue    = active_plan.residues[Point][d];
    const bool crossing   = residue != 0 && local[d] >= shape[d] - residue;
    const auto coordinate = crossing ? local[d] - (shape[d] - residue) : local[d] + residue;
    inner += coordinate * inner_strides[d];
    if (active_plan.cacheable) {
      if (residue != 0) {
        combination |= static_cast<std::size_t>(crossing) << bit++;
      }
    } else {
      origin += stencil_shift(tile[d], active_plan.base_tiles[Point][d] + crossing) * outer_strides[d];
    }
  }
  if (active_plan.cacheable) {
    const auto source = active_plan.sources[Point][combination];
    assert(cache.valid[source]);
    origin = cache.origins[source];
  }
  return origin + inner;
}

// Event ranges index point IDs, preserving duplicate offsets independently.
template <std::size_t Count>
struct stencil_axis_events {
  std::array<std::size_t, Count + 2> first{};
  std::size_t second = 0;
  std::array<std::size_t, Count + 3> ranges{};
  std::array<std::size_t, Count> points{};
};

template <std::size_t Axis, class Input, class Points>
constexpr auto stencil_axis_cuts(const stencil_native_plan<Points::rank, Points::size>& plan) {
  using mapping_traits = any_layout_tiled_mapping_traits<typename Input::mapping_type>;
  constexpr auto shape = mapping_traits::tile_extents;
  constexpr auto axis  = Axis;
  stencil_axis_events<Points::size> events;
  events.first[0] = 0;
  events.first[1] = shape[axis];
  events.second   = 2;
  if constexpr (mapping_traits::template is_axis_boundary_continuous<axis>) {
    return events;
  }
  std::array<std::size_t, Points::size + 2> cuts{};
  cuts[0]           = 0;
  cuts[1]           = shape[axis];
  std::size_t count = 2;
  for (std::size_t p = 0; p < Points::size; ++p) {
    const auto residue = plan.residues[p][axis];
    if (residue == 0) {
      continue;
    }
    const auto cut       = shape[axis] - residue;
    std::size_t position = 0;
    while (position < count && cuts[position] < cut) {
      ++position;
    }
    if (cuts[position] != cut) {
      for (std::size_t i = count; i > position; --i) {
        cuts[i] = cuts[i - 1];
      }
      cuts[position] = cut;
      ++count;
    }
  }
  events.first     = cuts;
  events.second    = count;
  std::size_t next = 0;
  for (std::size_t event = 0; event < count; ++event) {
    events.ranges[event] = next;
    for (std::size_t p = 0; p < Points::size; ++p) {
      const auto residue = plan.residues[p][axis];
      if (residue != 0 && shape[axis] - residue == cuts[event]) {
        events.points[next++] = p;
      }
    }
  }
  events.ranges[count] = next;
  return events;
}

template <bool Left, class Input, class Points>
constexpr auto stencil_row_cuts(const stencil_native_plan<Points::rank, Points::size>& plan) {
  return stencil_axis_cuts<Left ? 0 : Points::rank - 1, Input, Points>(plan);
}

template <class Input, class Points, std::size_t... D>
constexpr auto
stencil_all_cuts(const stencil_native_plan<Points::rank, Points::size>& plan, std::index_sequence<D...>) {
  return std::array{stencil_axis_cuts<D, Input, Points>(plan)...};
}

template <class Input, class Points>
inline constexpr auto static_stencil_all_cuts = stencil_all_cuts<Input, Points>(
  static_stencil_native_plan<Input, Points>,
  std::make_index_sequence<Points::rank>{}
);

template <bool Simd, class Output, class Input, class Points, class Updater>
IAI_ALWAYS_INLINE void stencil_runtime_row(
  const stencil_affine_access<Output>& output,
  stencil_affine_access<Input, Points::size>& inputs,
  const stencil_axis_events<Points::size>& cuts,
  std::size_t first,
  std::size_t last,
  std::size_t out_stride,
  std::size_t in_stride,
  std::size_t increment,
  Updater& updater,
  std::size_t output_base,
  std::size_t input_base
) {
  auto begin = first;
  for (std::size_t segment = 1; segment < cuts.second && begin < last; ++segment) {
    const auto cut = cuts.first[segment];
    if (cut <= first) {
      continue;
    }
    const auto end = std::min(cut, last);
    stencil_segment_loop<0, Simd>(
      output,
      inputs,
      begin - first,
      end - first,
      out_stride,
      in_stride,
      updater,
      output_base,
      input_base
    );
    if (end < last) {
      for (auto i = cuts.ranges[segment]; i < cuts.ranges[segment + 1]; ++i) {
        inputs.origins[cuts.points[i]] += increment;
      }
    }
    begin = end;
  }
}

template <bool Restore, class Input, std::size_t Count>
IAI_ALWAYS_INLINE void stencil_apply_event(
  stencil_affine_access<Input, Count>& inputs,
  const stencil_axis_events<Count>& events,
  std::size_t event,
  std::size_t increment
) {
  for (auto i = events.ranges[event]; i < events.ranges[event + 1]; ++i) {
    if constexpr (Restore) {
      inputs.origins[events.points[i]] -= increment;
    } else {
      inputs.origins[events.points[i]] += increment;
    }
  }
}

// Each tap has one contiguous interval, or two separated by its one row cut.
// Width denotes a single interval; otherwise the result is the left length.
// The packet bounds are static so this decision survives outlined leaves.
template <std::size_t Begin, std::size_t Width, std::size_t Point, std::size_t Axis, class Input, class Points>
consteval auto stencil_packet_split() -> std::size_t {
  constexpr auto residue = static_stencil_native_plan<Input, Points>.residues[Point][Axis];
  constexpr auto extent  = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents[Axis];
  constexpr auto cut     = extent - residue;
  return residue != 0 && cut > Begin && cut - Begin < Width ? cut - Begin : Width;
}

template <class Output, class Input>
inline constexpr bool stencil_raw_packet_access =
#if defined(__GNUC__) || defined(__clang__)
  std::is_arithmetic_v<typename Output::value_type> && std::is_arithmetic_v<typename Input::value_type>
  && !std::is_volatile_v<typename Output::element_type> && !std::is_volatile_v<typename Input::element_type>
  && (sizeof(typename Output::value_type) == 4 || sizeof(typename Output::value_type) == 8)
  && (sizeof(typename Input::value_type) == 4 || sizeof(typename Input::value_type) == 8)
  && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
  && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>;
#else
  false;
#endif

template <
  std::size_t Begin,
  std::size_t Width,
  std::size_t Axis,
  class Output,
  class Input,
  class Points,
  class Updater,
  std::size_t... P>
IAI_ALWAYS_INLINE void stencil_packet_loop(
  const stencil_affine_access<Output>& output,
  const stencil_affine_access<Input, Points::size>& inputs,
  std::size_t increment,
  Updater& updater,
  std::size_t output_base,
  std::size_t input_base,
  std::index_sequence<P...>
) {
  if constexpr (stencil_raw_packet_access<Output, Input> && Width <= 8) {
    // Constant lanes expose two ordinary source intervals to SLP. The outlined
    // raw row leaf supplies the non-aliasing scope needed to combine outputs.
    [&]<std::size_t... Lane>(std::index_sequence<Lane...>) -> auto {
      auto lane = [&]<std::size_t L>() -> auto {
        stencil_apply(
          updater,
          [&]() -> decltype(auto) { return output.at(output_base + Begin + L); },
          [&] -> auto {
            auto read = [&]<std::size_t Point>() -> auto {
              constexpr auto split = stencil_packet_split<Begin, Width, Point, Axis, Input, Points>();
              return inputs.template at<Point>(input_base + Begin + L + (L >= split ? increment : 0));
            };
            return std::array<typename Input::value_type, Points::size> { read.template operator()<P>()... };
          }
        );
      };
      (lane.template operator()<Lane>(), ...);
    }(std::make_index_sequence<Width>{});
  } else {
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#pragma omp simd
#endif
    for (std::size_t lane = 0; lane < Width; ++lane) {
      const auto coordinate = Begin + lane;
      stencil_apply(
        updater,
        [&]() -> decltype(auto) { return output.at(output_base + coordinate); },
        [&] -> auto {
          auto read = [&]<std::size_t Point>() -> auto {
            constexpr auto split = stencil_packet_split<Begin, Width, Point, Axis, Input, Points>();
            return inputs.template at<Point>(input_base + coordinate + (lane >= split ? increment : 0));
          };
          return std::array<typename Input::value_type, Points::size> { read.template operator()<P>()... };
        }
      );
    }
  }
}

template <class Output, class Input>
consteval auto stencil_packet_width() -> std::size_t {
  if constexpr (stencil_experiment_policy<Output::rank()>::packet_bytes != 0) {
    return stencil_experiment_policy<Output::rank()>::packet_bytes
           / std::max(sizeof(typename Input::value_type), sizeof(typename Output::value_type));
  }
#if defined(__AVX2__) || defined(__AVX512F__)
  constexpr std::size_t bytes = 32;
#elif defined(__SSE2__) || defined(__ARM_NEON)
  constexpr std::size_t bytes = 16;
#else
  constexpr std::size_t bytes = 0;
#endif
  return bytes / std::max(sizeof(typename Input::value_type), sizeof(typename Output::value_type));
}

template <std::size_t Width, std::size_t Count>
constexpr auto stencil_clustered_events(const stencil_axis_events<Count>& events) -> bool {
  for (std::size_t i = 2; i + 1 < events.second; ++i) {
    if (events.first[i] - events.first[i - 1] < Width) {
      return true;
    }
  }
  return false;
}

template <std::size_t Count>
struct stencil_row_schedule {
  std::array<std::size_t, 2 * Count + 3> begins{}, ends{};
  std::array<bool, 2 * Count + 3> packets{};
  std::size_t size = 0;
};

template <std::size_t Width, bool Packets, std::size_t Count>
constexpr auto make_stencil_row_schedule(const stencil_axis_events<Count>& events) {
  stencil_row_schedule<Count> result;
  const auto last   = events.first[events.second - 1];
  std::size_t begin = 0, event = 1;
  while (begin < last) {
    auto end    = events.first[event];
    bool packet = false;
    if constexpr (Packets) {
      const auto length = end - begin;
      if (length >= Width && end != last) {
        end = begin + length / Width * Width;
      } else if (length < Width && last - begin >= Width && end != last) {
        end    = begin + Width;
        packet = true;
      }
    }
    result.begins[result.size]    = begin;
    result.ends[result.size]      = end;
    result.packets[result.size++] = packet;
    begin                         = end;
    while (events.first[event] <= begin && begin < last) {
      ++event;
    }
  }
  return result;
}

template <bool Left, bool Simd, class Output, class Input, class Points>
inline constexpr auto static_stencil_row_schedule = [] -> auto {
  constexpr auto width   = stencil_packet_width<Output, Input>();
  constexpr auto events  = stencil_row_cuts<Left, Input, Points>(static_stencil_native_plan<Input, Points>);
  constexpr bool packets = Simd && width > 1 && Points::size <= 64 && Points::size * width <= 512
                           && stencil_clustered_events<width>(events);
  return make_stencil_row_schedule<width, packets>(events);
}();

struct stencil_address_plan_summary {
  std::size_t points{}, source_groups{}, source_bindings{}, point_origins{};
  std::size_t spans{}, packet_spans{}, short_spans{}, cut_events{};
  std::size_t tile_outputs{}, fully_local_outputs{};
  bool cacheable = false;
};

// A zero source-group count with !cacheable means the union is unavailable.
// Full-tile structural counts only: clipping changes the executed spans. The
// volume ratio bounds fringe density; source_bindings includes unused boundary
// sources and is a setup bound, never a count of accesses made by the callback.
template <bool Left, bool Simd, class Output, class Input, class Points>
consteval auto inspect_stencil_address_plan() {
  static_assert(Points::is_static && any_recognized_layout_tiled_mdspan<Input>);
  constexpr auto& plan    = static_stencil_native_plan<Input, Points>;
  constexpr auto& cuts    = static_stencil_all_cuts<Input, Points>;
  constexpr auto schedule = static_stencil_row_schedule<Left, Simd, Output, Input, Points>;
  constexpr auto shape    = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  constexpr auto halo     = stencil_halo_shape(Points{});
  constexpr auto width    = stencil_packet_width<Output, Input>();
  stencil_address_plan_summary result;
  result.points = result.point_origins = Points::size;
  result.source_groups                 = plan.cacheable ? plan.source_count : 0;
  result.source_bindings               = plan.cacheable ? plan.source_count : 0;
  result.cacheable                     = plan.cacheable;
  result.spans                         = schedule.size;
  result.tile_outputs = result.fully_local_outputs = 1;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    result.cut_events += cuts[d].second - 2;
    result.tile_outputs = stencil_saturated_multiply(result.tile_outputs, shape[d]);
    const auto reach    = stencil_saturated_add(halo.lower[d], halo.upper[d]);
    result.fully_local_outputs
      = stencil_saturated_multiply(result.fully_local_outputs, reach < shape[d] ? shape[d] - reach : 0);
  }
  for (std::size_t span = 0; span < schedule.size; ++span) {
    result.packet_spans += schedule.packets[span];
    result.short_spans += !schedule.packets[span] && schedule.ends[span] - schedule.begins[span] < width;
  }
  return result;
}

template <
  auto Schedule,
  std::size_t Span,
  bool Left,
  bool Simd,
  class Output,
  class Input,
  class Points,
  class Updater,
  std::size_t... P>
IAI_ALWAYS_INLINE void stencil_static_span(
  const stencil_affine_access<Output>& output,
  stencil_affine_access<Input, Points::size>& inputs,
  std::size_t increment,
  Updater& updater,
  std::size_t output_base,
  std::size_t input_base,
  std::index_sequence<P...>
) {
  constexpr auto axis  = Left ? 0 : Points::rank - 1;
  constexpr auto begin = Schedule.begins[Span], end = Schedule.ends[Span];
  constexpr auto previous               = Span == 0 ? 0 : Schedule.begins[Span - 1];
  [[maybe_unused]] constexpr auto shape = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  constexpr auto& plan                  = static_stencil_native_plan<Input, Points>;
  (
    [&] -> auto {
      constexpr auto residue = plan.residues[P][axis];
      constexpr auto cut     = shape[axis] - residue;
      if constexpr (residue != 0 && cut > previous && cut <= begin) {
        inputs.origins[P] += increment;
      }
    }(),
    ...
  );
  if constexpr (Schedule.packets[Span]) {
    stencil_packet_loop<begin, end - begin, axis, Output, Input, Points>(
      output,
      inputs,
      increment,
      updater,
      output_base,
      input_base,
      std::make_index_sequence<Points::size>{}
    );
  } else {
    stencil_segment_loop<end - begin, Simd>(
      output,
      inputs,
      begin,
      end,
      output.strides[axis],
      inputs.strides[axis],
      updater,
      output_base,
      input_base
    );
  }
}

template <bool Left, bool Simd, class Output, class Input, class Points, class Updater, std::size_t... Spans>
IAI_ALWAYS_INLINE void stencil_static_row(
  const stencil_affine_access<Output>& output,
  stencil_affine_access<Input, Points::size>& inputs,
  std::size_t increment,
  Updater& updater,
  std::size_t output_base,
  std::size_t input_base,
  std::index_sequence<Spans...>
) {
  constexpr auto schedule = static_stencil_row_schedule<Left, Simd, Output, Input, Points>;
  (stencil_static_span<schedule, Spans, Left, Simd, Output, Input, Points>(
     output,
     inputs,
     increment,
     updater,
     output_base,
     input_base,
     std::make_index_sequence<Points::size>{}
   ),
   ...);
  // A final packet can cross interior cuts without a following span. Bring
  // those bases to the common row-exit state expected by sparse restoration.
  constexpr auto last_begin             = schedule.begins[schedule.size - 1];
  constexpr auto axis                   = Left ? 0 : Points::rank - 1;
  [[maybe_unused]] constexpr auto shape = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  constexpr auto& plan                  = static_stencil_native_plan<Input, Points>;
  [&]<std::size_t... P>(std::index_sequence<P...>) -> auto {
    (
      [&] -> auto {
        constexpr auto residue = plan.residues[P][axis];
        if constexpr (residue != 0 && shape[axis] - residue > last_begin) {
          inputs.origins[P] += increment;
        }
      }(),
      ...
    );
  }(std::make_index_sequence<Points::size>{});
}

template <
  bool Left,
  bool Simd,
  std::size_t Depth = 0,
  class Output,
  class Input,
  class Points,
  class Cuts,
  class Updater>
IAI_ALWAYS_INLINE void stencil_native_rows(
  const stencil_affine_access<Output>& output,
  stencil_affine_access<Input, Points::size>& inputs,
  const stencil_box<Points::rank>& box,
  const std::array<std::size_t, Points::rank>& in_outer_strides,
  const Cuts& cuts,
  Updater& updater,
  std::size_t output_offset = 0,
  std::size_t input_offset  = 0
) {
  constexpr auto axis                = Left ? Points::rank - 1 - Depth : Depth;
  using mapping_traits               = any_layout_tiled_mapping_traits<typename Input::mapping_type>;
  constexpr auto shape               = mapping_traits::tile_extents;
  constexpr bool boundary_continuous = mapping_traits::template is_axis_boundary_continuous<axis>;
  const auto first = box.begin[axis], last = box.end[axis];
  if constexpr (boundary_continuous) {
    // Along a boundary-continuous axis, tile_grid_stride[axis] == shape[axis] * tstride(axis),
    // so tile-boundary crossings introduce zero address discontinuity (increment == 0).
    if constexpr (Depth + 1 == Points::rank) {
      if (first == 0 && last == shape[axis]) {
        stencil_segment_loop<shape[axis], Simd>(
          output,
          inputs,
          0,
          shape[axis],
          output.strides[axis],
          inputs.strides[axis],
          updater,
          output_offset,
          input_offset
        );
      } else {
        stencil_segment_loop<0, Simd>(
          output,
          inputs,
          0,
          last - first,
          output.strides[axis],
          inputs.strides[axis],
          updater,
          output_offset,
          input_offset
        );
      }
    } else {
      for (auto coordinate = first; coordinate < last; ++coordinate) {
        stencil_native_rows<Left, Simd, Depth + 1, Output, Input, Points>(
          output,
          inputs,
          box,
          in_outer_strides,
          cuts,
          updater,
          output_offset,
          input_offset
        );
        output_offset += output.strides[axis];
        input_offset += inputs.strides[axis];
      }
    }
    return;
  }
  const auto& active_cuts = [&]() -> const Cuts& {
    if constexpr (Points::is_static) {
      return static_stencil_all_cuts<Input, Points>;
    } else {
      return cuts;
    }
  }();
  const auto increment = in_outer_strides[axis] - shape[axis] * inputs.strides[axis];
  if constexpr (Depth + 1 == Points::rank) {
    bool used_static = false;
    if constexpr (Points::is_static) {
      constexpr auto schedule = static_stencil_row_schedule<Left, Simd, Output, Input, Points>;
      if constexpr (schedule.size <= 32 && Points::size <= 1024 / schedule.size) {
        if (first == 0 && last == shape[axis]) {
          stencil_static_row<Left, Simd, Output, Input, Points>(
            output,
            inputs,
            increment,
            updater,
            output_offset,
            input_offset,
            std::make_index_sequence<schedule.size>{}
          );
          used_static = true;
        }
      }
    }
    // Dynamic and clipped rows retain segmented loops: runtime packet cuts
    // obscure contiguous loads and can prevent SIMD in larger neighborhoods.
    if (!used_static) {
      stencil_runtime_row<Simd, Output, Input, Points>(
        output,
        inputs,
        active_cuts[axis],
        first,
        last,
        output.strides[axis],
        inputs.strides[axis],
        increment,
        updater,
        output_offset,
        input_offset
      );
    }
  } else {
    std::size_t event = 1;
    while (event < active_cuts[axis].second && active_cuts[axis].first[event] <= first) {
      ++event;
    }
    for (auto coordinate = first; coordinate < last; ++coordinate) {
      stencil_native_rows<Left, Simd, Depth + 1, Output, Input, Points>(
        output,
        inputs,
        box,
        in_outer_strides,
        cuts,
        updater,
        output_offset,
        input_offset
      );
      if (coordinate + 1 < last && active_cuts[axis].first[event] == coordinate + 1) {
        stencil_apply_event<false>(inputs, active_cuts[axis], event, increment);
        ++event;
      }
      output_offset += output.strides[axis];
      input_offset += inputs.strides[axis];
    }
  }
  // Each recursive axis returns its base corrections to the entry state;
  // common affine advances live only in the scalar offsets above.
  const auto& events = active_cuts[axis];
  for (std::size_t event = 1; event + 1 < events.second; ++event) {
    if (events.first[event] > first && events.first[event] < last) {
      stencil_apply_event<true>(inputs, events, event, increment);
    }
  }
}

template <bool Left, class Output, class Input, class Points>
consteval auto stencil_raw_packet_rows() -> bool {
  if constexpr (!Points::is_static || !stencil_raw_packet_access<Output, Input>) {
    return false;
  } else {
    constexpr auto schedule = static_stencil_row_schedule<Left, true, Output, Input, Points>;
    if constexpr (schedule.size <= 32 && Points::size <= 1024 / schedule.size) {
      for (std::size_t span = 0; span < schedule.size; ++span) {
        if (schedule.packets[span]) {
          return true;
        }
      }
    }
    return false;
  }
}

// Keep restrict on the actual outlined ABI boundary. Inlining a pointer shim
// into the view-based piece loses the alias information needed for packet SLP.
// The extra boundary is per physical piece, never per output or packet.
template <bool Left, class Output, class Input, class Points, class Cuts, class Updater>
IAI_NOINLINE void stencil_native_packet_rows(
  typename Output::element_type* IAI_RESTRICT destination,
  typename Input::element_type* IAI_RESTRICT source,
  const Output& output,
  const Input& input,
  const stencil_affine_access<Output>& bound_output,
  const stencil_affine_access<Input, Points::size>& bound_inputs,
  const stencil_box<Points::rank>& box,
  const std::array<std::size_t, Points::rank>& in_outer_strides,
  const Cuts& cuts,
  Updater& updater
) {
  auto raw_output    = bound_output;
  raw_output.handle  = destination;
  raw_output.strides = stencil_strides(output);
  auto raw_inputs    = bound_inputs;
  raw_inputs.handle  = source;
  raw_inputs.strides = stencil_strides(input);
  stencil_native_rows<Left, true, 0, Output, Input, Points>(
    raw_output,
    raw_inputs,
    box,
    in_outer_strides,
    cuts,
    updater
  );
}

template <bool Full, bool Left, class Output, class Input, class Points, class Cuts, class Updater>
void execute_native_stencil_piece(
  const Output& output,
  const Input& input,
  const stencil_native_plan<Points::rank, Points::size>& plan,
  const std::array<std::size_t, Points::rank>& tile,
  const stencil_box<Points::rank>& box,
  const std::array<std::size_t, Points::rank>& affine_out_strides,
  const std::array<std::size_t, Points::rank>& out_outer_strides,
  const std::array<std::size_t, Points::rank>& in_outer_strides,
  const std::array<std::size_t, Points::rank>& grid,
  const Cuts& cuts,
  Updater& updater
) {
  // Outlined leaves must recover native local strides from their mapping
  // types; passing them through runtime arrays hides unit-stride accesses.
  const auto in_strides  = stencil_strides(input);
  const auto out_strides = [&] -> auto {
    if constexpr (recognized_layout_tiled_mdspan<Output>) {
      return stencil_strides(output);
    } else {
      return affine_out_strides;
    }
  }();
  constexpr auto shape          = layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
  constexpr auto cache_capacity = [] -> auto {
    if constexpr (Points::is_static) {
      constexpr auto& static_plan = static_stencil_native_plan<Input, Points>;
      return static_plan.cacheable ? static_plan.source_count : std::size_t{0};
    } else {
      return stencil_source_capacity;
    }
  }();
  const auto cache          = bind_stencil_source_tiles<Full, cache_capacity>(plan, tile, grid, in_outer_strides);
  std::size_t output_origin = 0;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    if constexpr (recognized_layout_tiled_mdspan<Output>) {
      output_origin += tile[d] * out_outer_strides[d];
    } else {
      output_origin += tile[d] * shape[d] * out_strides[d];
    }
    output_origin += box.begin[d] * out_strides[d];
  }
  const auto bound_output
    = stencil_affine_access<Output>{output.accessor(), output.data_handle(), {output_origin}, out_strides};
  auto bound_inputs = [&]<std::size_t... P>(std::index_sequence<P...>) -> auto {
    return stencil_affine_access<Input, Points::size>{
      input.accessor(),
      input.data_handle(),
      {stencil_native_row_origin<P, Input, Points>(plan, cache, tile, box.begin, in_outer_strides, in_strides)...},
      in_strides
    };
  }(std::make_index_sequence<Points::size>{});
  constexpr bool ordinary
    = stencil_experiment_policy<Output::rank()>::ordinary_access
      && std::is_arithmetic_v<typename Output::value_type> && std::is_arithmetic_v<typename Input::value_type>
      && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
      && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>;
  constexpr auto axis = Left ? 0 : Points::rank - 1;
  if constexpr (ordinary) {
    if (out_strides[axis] == 1 && in_strides[axis] == 1) {
      if constexpr (stencil_raw_packet_rows<Left, Output, Input, Points>()) {
        stencil_native_packet_rows<Left, Output, Input, Points>(
          output.data_handle(),
          input.data_handle(),
          output,
          input,
          bound_output,
          bound_inputs,
          box,
          in_outer_strides,
          cuts,
          updater
        );
      } else {
        stencil_native_rows<Left, true, 0, Output, Input, Points>(
          bound_output,
          bound_inputs,
          box,
          in_outer_strides,
          cuts,
          updater
        );
      }
      return;
    }
  }
  stencil_native_rows<Left, false, 0, Output, Input, Points>(
    bound_output,
    bound_inputs,
    box,
    in_outer_strides,
    cuts,
    updater
  );
}

// Host distribution owns no address arithmetic or stencil computation.
template <class Block>
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil_distribute(std::size_t count, Block&& block) {
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t index = 0; index < count; ++index) {
    block(index);
  }
}

// Bindings carry references only; preparation never invokes the opaque updater.
template <class Output, class Input, class Points, class Updater>
struct stencil_operation {
  const Output& output; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const Input& input;   // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  const Points& points; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  Updater& updater;     // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
};

template <bool Left, std::size_t Rank>
constexpr auto stencil_affine_axis(std::size_t position, std::size_t inner) noexcept -> std::size_t {
  constexpr auto default_inner = Left ? 0 : Rank - 1;
  const auto axis              = Left ? Rank - 1 - position : position;
  return axis == default_inner ? inner : (axis == inner ? default_inner : axis);
}

template <bool Left, std::size_t Depth = 0, std::size_t Rank, class Visit>
IAI_ALWAYS_INLINE void stencil_visit_affine_blocks(
  const stencil_box<Rank>& slab,
  const std::array<std::size_t, Rank>& shape,
  std::size_t inner,
  stencil_box<Rank>& block,
  const Visit& visit
) {
  const auto d   = stencil_affine_axis<Left, Rank>(Depth, inner);
  const auto end = slab.end[d];
  for (auto begin = slab.begin[d]; begin < end;) {
    const auto next = begin + std::min(shape[d], end - begin);
    block.begin[d]  = begin;
    block.end[d]    = next;
    if constexpr (Depth + 1 == Rank) {
      visit(block);
    } else {
      stencil_visit_affine_blocks<Left, Depth + 1>(slab, shape, inner, block, visit);
    }
    begin = next;
  }
}

template <bool Left, class Output, class Input, class Points, class Updater>
void execute_stencil_affine_host(
  const stencil_operation<Output, Input, Points, Updater>& operation,
  const stencil_box<Points::rank>& interior,
  std::size_t workers,
  std::size_t inner
) {
  constexpr auto rank                          = Points::rank;
  const auto& [output, input, points, updater] = operation;
  std::array<std::size_t, rank> counts{};
  auto largest_slab      = interior;
  std::size_t slab_count = 1;

  // Split slow axes first. Divide each axis evenly so a short edge slab
  // cannot leave one worker with substantially less work than its peers.
  for (std::size_t position = 0; position < rank; ++position) {
    const auto d      = stencil_affine_axis<Left, rank>(position, inner);
    const auto extent = interior.end[d] - interior.begin[d];
    counts[d]         = std::min(extent, (workers - 1) / slab_count + 1);
    slab_count *= counts[d];
    largest_slab.end[d] = interior.begin[d] + (extent - 1) / counts[d] + 1;
  }
  const auto shape = stencil_execution_shape<Left>(output, input, points, largest_slab, workers, inner, true);
  stencil_distribute(slab_count, [&](std::size_t item) -> void {
    stencil_box<rank> slab;
    for (std::size_t position = rank; position != 0; --position) {
      const auto d    = stencil_affine_axis<Left, rank>(position - 1, inner);
      const auto part = item % counts[d];
      item /= counts[d];
      const auto extent = interior.end[d] - interior.begin[d];
      const auto base   = extent / counts[d];
      const auto extra  = extent % counts[d];
      slab.begin[d]     = interior.begin[d] + part * base + std::min(part, extra);
      slab.end[d]       = slab.begin[d] + base + (part < extra);
    }
    stencil_box<rank> block;
    stencil_visit_affine_blocks<Left>(slab, shape, inner, block, [&](const auto& region) -> void {
      execute_stencil_region<Left>(output, input, points, region, updater, inner);
    });
  });
}

template <
  class Input,
  class Points,
  bool Native = recognized_layout_tiled_mdspan<Input>,
  bool Static = Points::is_static>
struct stencil_prepared_sources {
  explicit stencil_prepared_sources(const Points&) {}
};

template <class Input, class Points>
struct stencil_prepared_sources<Input, Points, true, true> {
  static constexpr auto& plan = static_stencil_native_plan<Input, Points>;
  static constexpr auto& cuts = static_stencil_all_cuts<Input, Points>;
  explicit stencil_prepared_sources(const Points&) {}
};

template <class Input, class Points>
struct stencil_prepared_sources<Input, Points, true, false> {
  stencil_native_plan<Points::rank, Points::size> plan; // NOLINT(misc-non-private-member-variables-in-classes)
  decltype(stencil_all_cuts<Input, Points>(
    plan,
    std::make_index_sequence<Points::rank>{}
  )) cuts; // NOLINT(misc-non-private-member-variables-in-classes)
  explicit stencil_prepared_sources(const Points& points) :
      plan(make_stencil_native_plan<Input>(points)),
      cuts(stencil_all_cuts<Input, Points>(plan, std::make_index_sequence<Points::rank>{})) {}
};

template <bool Left, class Output, class Input, class Points, class Updater>
struct stencil_prepared_host {
  stencil_operation<Output, Input, Points, Updater> operation;
  stencil_box<Points::rank> interior;
  stencil_work_plan<Points::rank> work;
  [[no_unique_address]] stencil_prepared_sources<Input, Points> sources;
  std::array<std::size_t, Points::rank> out_strides, in_outer_strides, out_outer_strides, grid{};
};

template <bool Left, class Output, class Input, class Points, class Updater>
auto prepare_stencil_host(
  stencil_operation<Output, Input, Points, Updater> operation,
  const stencil_box<Points::rank>& interior,
  std::size_t workers
) {
  const auto& [output, input, points, updater] = operation;
  stencil_prepared_host<Left, Output, Input, Points, Updater> prepared{
    operation,
    interior,
    inspect_stencil_work_plan<Left, false>(output, input, points, interior, workers),
    stencil_prepared_sources<Input, Points>{points},
    stencil_strides(output),
    stencil_outer_strides(input),
    stencil_outer_strides(output)
  };
  if constexpr (recognized_layout_tiled_mdspan<Output>) {
    const auto grid_extents = output.mapping().tile_grid_extents();
    for (std::size_t d = 0; d < Points::rank; ++d) {
      prepared.grid[d] = static_cast<std::size_t>(grid_extents[d]);
    }
  } else if constexpr (recognized_layout_tiled_mdspan<Input>) {
    const auto grid_extents = input.mapping().tile_grid_extents();
    for (std::size_t d = 0; d < Points::rank; ++d) {
      prepared.grid[d] = static_cast<std::size_t>(grid_extents[d]);
    }
  }
  return prepared;
}

template <bool Left, class Output, class Input, class Points, class Updater>
void execute_stencil_host(const stencil_prepared_host<Left, Output, Input, Points, Updater>& prepared) {
  const auto& [output, input, points, updater] = prepared.operation;
  const auto& [operation, interior, work_plan, sources, out_strides, in_outer_strides, out_outer_strides, grid]
    = prepared;
  constexpr bool native    = recognized_layout_tiled_mdspan<Output> || recognized_layout_tiled_mdspan<Input>;
  constexpr auto work_left = stencil_work_left<Left, Output>();
  auto block               = [&](std::size_t work) -> auto {
    const auto work_box = stencil_work_box<work_left>(work_plan, interior, work);
    if constexpr (!native) {
      execute_stencil_region<Left>(output, input, points, work_box, updater, work_plan.inner);
    } else {
      constexpr auto shape = stencil_block_shape<Output, Input, Left>();
      std::array<std::size_t, Points::rank> tile_first{}, tile_counts{};
      std::size_t tile_count = 1;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        tile_first[d]  = work_box.begin[d] / shape[d];
        tile_counts[d] = (work_box.end[d] - 1) / shape[d] - tile_first[d] + 1;
        tile_count *= tile_counts[d];
      }
      for (std::size_t item = 0; item < tile_count; ++item) {
        auto residue = item;
        std::array<std::size_t, Points::rank> tile{}, origin{};
        stencil_box<Points::rank> local;
        bool full = true;
        for (std::size_t position = 0; position < Points::rank; ++position) {
          const auto d = work_left ? position : Points::rank - 1 - position;
          tile[d]      = tile_first[d] + residue % tile_counts[d];
          residue /= tile_counts[d];
          origin[d]      = tile[d] * shape[d];
          full           = full && origin[d] >= interior.begin[d] && shape[d] <= interior.end[d] - origin[d];
          local.begin[d] = std::max(work_box.begin[d], origin[d]) - origin[d];
          local.end[d]   = std::min(work_box.end[d] - origin[d], shape[d]);
        }
        if constexpr (recognized_layout_tiled_mdspan<Input>) {
          auto execute = [&]<bool Full>() -> auto {
            execute_native_stencil_piece<Full, Left, Output, Input, Points>(
              output,
              input,
              sources.plan,
              tile,
              local,
              out_strides,
              out_outer_strides,
              in_outer_strides,
              grid,
              sources.cuts,
              updater
            );
          };
          if (full) {
            execute.template operator()<true>();
          } else {
            execute.template operator()<false>();
          }
        } else {
          stencil_box<Points::rank> box;
          for (std::size_t d = 0; d < Points::rank; ++d) {
            box.begin[d] = origin[d] + local.begin[d];
            box.end[d]   = origin[d] + local.end[d];
          }
          execute_stencil_region<Left>(output, input, points, box, updater);
        }
      }
    }
  };
  stencil_distribute(work_plan.work_count, block);
}

template <std::size_t Depth = 0, class Output, class Input, class Points, class Updater>
void stencil_reference_loop(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& box,
  std::array<std::size_t, Points::rank>& coordinate,
  Updater& updater
) {
  for (coordinate[Depth] = box.begin[Depth]; coordinate[Depth] < box.end[Depth]; ++coordinate[Depth]) {
    if constexpr (Depth + 1 == Points::rank) {
      auto values = [&]<std::size_t... P>(std::index_sequence<P...>) -> auto {
        const auto read = [&](std::size_t p) -> typename Input::value_type {
          auto shifted = coordinate;
          for (std::size_t d = 0; d < Points::rank; ++d) {
            shifted[d] = stencil_shift(shifted[d], points[p][d]);
          }
          return input.accessor().access(
            input.data_handle(),
            stencil_mapping_offset(input, shifted, std::make_index_sequence<Points::rank>{})
          );
        };
        return std::array<typename Input::value_type, Points::size>{read(P)...};
      }(std::make_index_sequence<Points::size>{});
      stencil_apply(
        updater,
        [&]() -> decltype(auto) {
          return output.accessor().access(
            output.data_handle(),
            stencil_mapping_offset(output, coordinate, std::make_index_sequence<Points::rank>{})
          );
        },
        [&] -> auto { return std::move(values); }
      );
    } else {
      stencil_reference_loop<Depth + 1>(output, input, points, box, coordinate, updater);
    }
  }
}

#include "stencil_microtile.hpp"

template <recognized_layout_tiled_strided_mdspan View, std::size_t... Dimensions>
IAI_ALWAYS_INLINE auto rebind_strided_tiled_view_impl(const View& view, std::index_sequence<Dimensions...>) {
  using extents_type = typename View::extents_type;
  using index_type   = typename View::index_type;
  using rank_type    = typename View::rank_type;
  using mapping_type = std::layout_stride::mapping<extents_type>;
  using rebound_type
    = std::mdspan<typename View::element_type, extents_type, std::layout_stride, typename View::accessor_type>;
  const std::array<index_type, View::rank()> strides{view.mapping().stride(static_cast<rank_type>(Dimensions))...};
  return rebound_type(view.data_handle(), mapping_type(view.extents(), strides), view.accessor());
}

template <recognized_layout_tiled_strided_mdspan View>
IAI_ALWAYS_INLINE auto rebind_strided_tiled_view(const View& view) {
  return rebind_strided_tiled_view_impl(view, std::make_index_sequence<View::rank()>{});
}

enum class stencil_tiled_strided_path : std::uint8_t {
  affine_strided,
  tiled_aligned,
  tiled_peel_body_remainder,
  reference_fallback,
};

template <class View>
auto stencil_view_is_contiguous_tiled(const View& view) -> bool {
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    return true;
  } else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_contiguous_tiled();
  } else {
    return false;
  }
}

template <class View>
auto stencil_view_is_tile_aligned(const View& view) -> bool {
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    return true;
  } else if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    return view.mapping().is_tile_aligned();
  } else {
    return false;
  }
}

template <class View>
auto stencil_view_tile_phase(const View& view) -> std::array<std::size_t, View::rank()> {
  std::array<std::size_t, View::rank()> phase{};
  if constexpr (recognized_layout_tiled_strided_mdspan<View>) {
    for (std::size_t d = 0; d < View::rank(); ++d) {
      phase[d] = static_cast<std::size_t>(view.mapping().tile_offset(static_cast<typename View::rank_type>(d)));
    }
  }
  return phase;
}

template <class Output, class Input>
auto stencil_tiled_strided_compatible_with_input(const Output& output, const Input& input) -> bool {
  if (!stencil_view_is_contiguous_tiled(input)) {
    return false;
  }
  if constexpr (!any_recognized_layout_tiled_mdspan<Output>) {
    return true;
  } else {
    if (!stencil_view_is_contiguous_tiled(output)) {
      return false;
    }
    constexpr auto in_shape  = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
    constexpr auto out_shape = any_layout_tiled_mapping_traits<typename Output::mapping_type>::tile_extents;
    const auto in_phase      = stencil_view_tile_phase(input);
    const auto out_phase     = stencil_view_tile_phase(output);
    for (std::size_t d = 0; d < Input::rank(); ++d) {
      if constexpr (recognized_layout_tiled_strided_mdspan<Output>) {
        if (output.mapping().is_dim_strided(static_cast<typename Output::rank_type>(d))) {
          continue;
        }
      }
      if (out_shape[d] != in_shape[d] || out_phase[d] != in_phase[d]) {
        return false;
      }
    }
    return true;
  }
}

template <class Output, class Input>
[[nodiscard]] auto inspect_stencil_tiled_strided_path(const Output& output, const Input& input)
  -> stencil_tiled_strided_path {
  const bool out_strided = [&] -> bool {
    if constexpr (recognized_layout_tiled_strided_mdspan<Output>) {
      return output.mapping().is_strided();
    } else {
      return !recognized_layout_tiled_mdspan<Output>;
    }
  }();
  const bool in_strided = [&] -> bool {
    if constexpr (recognized_layout_tiled_strided_mdspan<Input>) {
      return input.mapping().is_strided();
    } else {
      return !recognized_layout_tiled_mdspan<Input>;
    }
  }();
  if (out_strided && in_strided) {
    return stencil_tiled_strided_path::affine_strided;
  }
  if (!in_strided) {
    if constexpr (any_recognized_layout_tiled_mdspan<Input>) {
      if (stencil_tiled_strided_compatible_with_input(output, input)) {
        const bool aligned
          = stencil_view_is_tile_aligned(input) && (out_strided || stencil_view_is_tile_aligned(output));
        return aligned ? stencil_tiled_strided_path::tiled_aligned
                       : stencil_tiled_strided_path::tiled_peel_body_remainder;
      }
    }
    return stencil_tiled_strided_path::reference_fallback;
  }
  if constexpr (recognized_layout_tiled_strided_mdspan<Output>) {
    if (output.mapping().is_contiguous_tiled()) {
      return output.mapping().is_tile_aligned() ? stencil_tiled_strided_path::tiled_aligned
                                                : stencil_tiled_strided_path::tiled_peel_body_remainder;
    }
  }
  return stencil_tiled_strided_path::reference_fallback;
}

template <bool Left, class Output, class Input, class Points, class Cuts, class Updater>
void execute_tiled_strided_stencil_piece(
  const Output& output,
  const Input& input,
  const Points& points,
  const std::array<std::size_t, Points::rank>& u_begin,
  const stencil_box<Points::rank>& local,
  const std::array<std::size_t, Points::rank>& out_strides,
  const std::array<std::size_t, Points::rank>& in_strides,
  const std::array<std::size_t, Points::rank>& in_outer_strides,
  const Cuts& cuts,
  Updater& updater
) {
  const auto output_origin = stencil_mapping_offset(output, u_begin, std::make_index_sequence<Points::rank>{});
  const auto bound_output
    = stencil_affine_access<Output>{output.accessor(), output.data_handle(), {output_origin}, out_strides};
  auto bound_inputs = [&]<std::size_t... P>(std::index_sequence<P...>) -> auto {
    const auto point_origin = [&](std::size_t p) -> std::size_t {
      auto shifted = u_begin;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        shifted[d] = stencil_shift(shifted[d], points[p][d]);
      }
      return stencil_mapping_offset(input, shifted, std::make_index_sequence<Points::rank>{});
    };
    return stencil_affine_access<Input, Points::size>{
      input.accessor(),
      input.data_handle(),
      {point_origin(P)...},
      in_strides
    };
  }(std::make_index_sequence<Points::size>{});
  constexpr bool ordinary
    = stencil_experiment_policy<Output::rank()>::ordinary_access
      && std::is_arithmetic_v<typename Output::value_type> && std::is_arithmetic_v<typename Input::value_type>
      && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
      && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>;
  constexpr auto axis = Left ? 0 : Points::rank - 1;
  if constexpr (ordinary) {
    if (out_strides[axis] == 1 && in_strides[axis] == 1) {
      if constexpr (stencil_raw_packet_rows<Left, Output, Input, Points>()) {
        stencil_native_packet_rows<Left, Output, Input, Points>(
          output.data_handle(),
          input.data_handle(),
          output,
          input,
          bound_output,
          bound_inputs,
          local,
          in_outer_strides,
          cuts,
          updater
        );
      } else {
        stencil_native_rows<Left, true, 0, Output, Input, Points>(
          bound_output,
          bound_inputs,
          local,
          in_outer_strides,
          cuts,
          updater
        );
      }
      return;
    }
  }
  stencil_native_rows<Left, false, 0, Output, Input, Points>(
    bound_output,
    bound_inputs,
    local,
    in_outer_strides,
    cuts,
    updater
  );
}

template <class Output, class Input, class Points, class Updater>
void execute_stencil_reference_parallel(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  Updater& updater
) {
  const auto outer_count = interior.end[0] - interior.begin[0];
  stencil_distribute(outer_count, [&](std::size_t index) -> void {
    auto slice     = interior;
    slice.begin[0] = interior.begin[0] + index;
    slice.end[0]   = slice.begin[0] + 1;
    std::array<std::size_t, Points::rank> coordinate{};
    stencil_reference_loop(output, input, points, slice, coordinate, updater);
  });
}

template <bool Left, class Output, class Input, class Points, class Updater>
void execute_tiled_strided_stencil_host(
  const stencil_operation<Output, Input, Points, Updater>& operation,
  const stencil_box<Points::rank>& interior
) {
  const auto& [output, input, points, updater] = operation;
  if constexpr (any_recognized_layout_tiled_mdspan<Input>) {
    if (stencil_tiled_strided_compatible_with_input(output, input)) {
      constexpr auto shape        = any_layout_tiled_mapping_traits<typename Input::mapping_type>::tile_extents;
      const auto phase            = stencil_view_tile_phase(input);
      const auto out_strides      = stencil_strides(output);
      const auto in_strides       = stencil_strides(input);
      const auto in_outer_strides = stencil_outer_strides(input);
      const auto cuts             = [&] -> auto {
        if constexpr (Points::is_static) {
          return static_stencil_all_cuts<Input, Points>;
        } else {
          const auto plan = make_stencil_native_plan<Input>(points);
          return stencil_all_cuts<Input, Points>(plan, std::make_index_sequence<Points::rank>{});
        }
      }();
      std::array<std::size_t, Points::rank> v_begin{}, v_end{}, tile_first{}, tile_counts{};
      std::size_t total_tiles = 1;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        v_begin[d]     = phase[d] + interior.begin[d];
        v_end[d]       = phase[d] + interior.end[d];
        tile_first[d]  = v_begin[d] / shape[d];
        tile_counts[d] = (v_end[d] - 1) / shape[d] - tile_first[d] + 1;
        total_tiles *= tile_counts[d];
      }
      stencil_distribute(total_tiles, [&](std::size_t item) -> void {
        auto residue = item;
        std::array<std::size_t, Points::rank> u_begin{};
        stencil_box<Points::rank> local{};
        for (std::size_t position = 0; position < Points::rank; ++position) {
          const auto d       = Left ? position : Points::rank - 1 - position;
          const auto tile_id = tile_first[d] + residue % tile_counts[d];
          residue /= tile_counts[d];
          const auto v_tile_lo = tile_id * shape[d];
          const auto v_tile_hi = v_tile_lo + shape[d];
          const auto v_lo      = std::max(v_begin[d], v_tile_lo);
          const auto v_hi      = std::min(v_end[d], v_tile_hi);
          local.begin[d]       = v_lo - v_tile_lo;
          local.end[d]         = v_hi - v_tile_lo;
          u_begin[d]           = v_lo - phase[d];
        }
        execute_tiled_strided_stencil_piece<
          Left>(output, input, points, u_begin, local, out_strides, in_strides, in_outer_strides, cuts, updater);
      });
      return;
    }
  } else if constexpr (recognized_layout_tiled_strided_mdspan<Output>) {
    if (output.mapping().is_contiguous_tiled()) {
      constexpr auto shape = layout_tiled_strided_mapping_traits<typename Output::mapping_type>::tile_extents;
      const auto phase     = stencil_view_tile_phase(output);
      std::array<std::size_t, Points::rank> v_begin{}, v_end{}, tile_first{}, tile_counts{};
      std::size_t total_tiles = 1;
      for (std::size_t d = 0; d < Points::rank; ++d) {
        v_begin[d]     = phase[d] + interior.begin[d];
        v_end[d]       = phase[d] + interior.end[d];
        tile_first[d]  = v_begin[d] / shape[d];
        tile_counts[d] = (v_end[d] - 1) / shape[d] - tile_first[d] + 1;
        total_tiles *= tile_counts[d];
      }
      stencil_distribute(total_tiles, [&](std::size_t item) -> void {
        auto residue = item;
        stencil_box<Points::rank> box{};
        for (std::size_t position = 0; position < Points::rank; ++position) {
          const auto d       = Left ? position : Points::rank - 1 - position;
          const auto tile_id = tile_first[d] + residue % tile_counts[d];
          residue /= tile_counts[d];
          const auto v_tile_lo = tile_id * shape[d];
          const auto v_tile_hi = v_tile_lo + shape[d];
          const auto v_lo      = std::max(v_begin[d], v_tile_lo);
          const auto v_hi      = std::min(v_end[d], v_tile_hi);
          box.begin[d]         = v_lo - phase[d];
          box.end[d]           = v_hi - phase[d];
        }
        execute_stencil_region<Left>(output, input, points, box, updater);
      });
      return;
    }
  }
  execute_stencil_reference_parallel(output, input, points, interior, updater);
}

template <class Output, class Input, class Points, class Updater>
void dispatch_tiled_strided_stencil(
  const stencil_operation<Output, Input, Points, Updater>& operation,
  const stencil_box<Points::rank>& interior
) {
  const auto out_strides = stencil_strides(operation.output);
  if constexpr (stencil_experiment_policy<Points::rank>::inner_left >= 0) {
    execute_tiled_strided_stencil_host<stencil_experiment_policy<Points::rank>::inner_left == 1>(operation, interior);
  } else if (out_strides[0] == 1 && (Points::rank == 1 || out_strides[Points::rank - 1] != 1)) {
    execute_tiled_strided_stencil_host<true>(operation, interior);
  } else {
    execute_tiled_strided_stencil_host<false>(operation, interior);
  }
}

template <class Value, class InputValue, class Updater>
void execute_stencil_dense_center(
  Value* IAI_RESTRICT destination,
  const InputValue* IAI_RESTRICT source,
  std::size_t count,
  Updater& updater
) {
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (std::size_t i = 0; i < count; ++i) {
    destination[i] = std::invoke(updater, std::array<InputValue, 1>{source[i]});
  }
}

template <bool Reference = false, class Output, class Input, class Points, class Updater>
void dispatch_stencil(const Output& output, const Input& input, const Points& points, Updater& updater) {
  if constexpr (recognized_layout_tiled_strided_mdspan<Output>) {
    if (output.mapping().is_strided()) {
      dispatch_stencil<Reference>(rebind_strided_tiled_view(output), input, points, updater);
      return;
    }
  }
  if constexpr (recognized_layout_tiled_strided_mdspan<Input>) {
    if (input.mapping().is_strided()) {
      dispatch_stencil<Reference>(output, rebind_strided_tiled_view(input), points, updater);
      return;
    }
  }
  const auto interior = stencil_interior(output, input, points);
  for (std::size_t d = 0; d < Points::rank; ++d) {
    if (interior.begin[d] == interior.end[d]) {
      return;
    }
  }
  stencil_assert_no_overlap(output, input);
  if constexpr (!Reference && Points::size == 1 && stencil_ordinary_access<Output, Input>) {
    if (points[0] == std::array<std::ptrdiff_t, Points::rank>{} && output.is_unique() && output.is_exhaustive()
        && same_view_mapping(output, input)) {
      execute_stencil_dense_center(output.data_handle(), input.data_handle(), output.size(), updater);
      return;
    }
  }
  auto operation = stencil_operation{output, input, points, updater};
  if constexpr (recognized_layout_tiled_strided_mdspan<Output> || recognized_layout_tiled_strided_mdspan<Input>) {
    if constexpr (Reference) {
      std::array<std::size_t, Points::rank> coordinate{};
      stencil_reference_loop(output, input, points, interior, coordinate, updater);
    } else {
      dispatch_tiled_strided_stencil(operation, interior);
    }
    return;
  }
  if constexpr (!Reference && stencil_use_microtiles<Output, Input, Points>()) {
    if (stencil_complete_microtiles<Input, Points>(input)) {
      std::size_t workers = 1;
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
      workers = static_cast<std::size_t>(omp_get_max_threads());
#endif
      const auto work = inspect_stencil_microtile_work_plan(output, input, points, interior, workers);
      execute_stencil_microtiles(operation, work);
      return;
    }
  }
  auto host = [&]<bool Left>() -> auto {
    std::size_t workers = 1;
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
    workers = static_cast<std::size_t>(omp_get_max_threads());
#endif
    if constexpr (stencil_ordinary_affine<Output, Input> && !stencil_experiment_shape<Points::rank>
                  && stencil_experiment_policy<Points::rank>::work_left < 0) {
      auto inner = Left ? std::size_t{0} : Points::rank - 1;
      if constexpr (stencil_experiment_policy<Points::rank>::inner_left < 0
                    && stencil_select_affine_inner<Output, Input>) {
        inner = stencil_affine_inner_axis(output, input, interior, inner);
      }
      if (stencil_strides(output)[inner] == 1 && stencil_strides(input)[inner] == 1) {
        execute_stencil_affine_host<Left>(operation, interior, workers, inner);
        return;
      }
    }
    const auto prepared = prepare_stencil_host<Left>(operation, interior, workers);
    execute_stencil_host(prepared);
  };
  if constexpr (Reference) {
    std::array<std::size_t, Points::rank> coordinate{};
    stencil_reference_loop(output, input, points, interior, coordinate, updater);
  } else if constexpr (stencil_experiment_policy<Points::rank>::inner_left >= 0) {
    host.template operator()<stencil_experiment_policy<Points::rank>::inner_left == 1>();
  } else if constexpr (std::same_as<typename Output::layout_type, std::layout_stride>) {
    if (output.mapping().stride(0) == 1) {
      host.template operator()<true>();
    } else {
      host.template operator()<false>();
    }
  } else {
    host.template operator()<stencil_inner_left<Output>()>();
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_STENCIL
