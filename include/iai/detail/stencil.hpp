// include/iai/detail/stencil.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_STENCIL
#define INCLUDED_IAI_DETAIL_STENCIL

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

#include "../neighborhood.hpp"
#include "native_tiled_view.hpp"
#include "projected_view.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define IAI_STENCIL_INLINE inline __attribute__((always_inline))
#else
#define IAI_STENCIL_INLINE inline
#endif

namespace iai::detail {

template <class View>
consteval auto stencil_mapping_supported() -> bool {
  if constexpr (!mdspan_view<View>) {
    return false;
  } else {
    using mapping         = typename View::mapping_type;
    using layout          = typename View::layout_type;
    constexpr bool affine = std::same_as<layout, std::layout_right> || std::same_as<layout, std::layout_left>
                            || std::same_as<layout, std::layout_stride>;
    return recognized_layout_tiled_mapping<mapping>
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
                  || !std::is_default_constructible_v<typename Output::value_type>
                  || !std::is_assignable_v<typename Output::reference, typename Output::value_type>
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
      if constexpr (!std::is_invocable_v<Updater&, typename Output::value_type&, neighbors>) {
        return false;
      } else {
        return std::is_void_v<std::invoke_result_t<Updater&, typename Output::value_type&, neighbors>>;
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
  if constexpr (std::is_pointer_v<typename Output::data_handle_type>
                && std::is_pointer_v<typename Input::data_handle_type>) {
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

template <class Output, class Input>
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
    constexpr auto bytes  = sizeof(typename Output::value_type) + sizeof(typename Input::value_type);
    std::size_t remaining = std::max(std::size_t{1}, std::size_t{32768} / bytes);
    for (std::size_t position = 0; position < Output::rank(); ++position) {
      const auto d = stencil_inner_left<Output>() ? position : Output::rank() - 1 - position;
      shape[d]     = std::min(remaining, position == 0 ? std::size_t{128} : std::size_t{16});
      remaining /= shape[d];
    }
    return shape;
  }
}

template <class View, std::size_t... Dimensions>
IAI_STENCIL_INLINE auto stencil_mapping_offset(
  const View& view,
  const std::array<std::size_t, View::rank()>& coordinates,
  std::index_sequence<Dimensions...>
) -> std::size_t {
  return static_cast<std::size_t>(view.mapping()(static_cast<typename View::index_type>(coordinates[Dimensions])...));
}

template <class View>
IAI_STENCIL_INLINE auto stencil_strides(const View& view) {
  std::array<std::size_t, View::rank()> result{};
  if constexpr (recognized_layout_tiled_mdspan<View>) {
    using decomposition = native_tile_decomposition<typename View::mapping_type>;
    constexpr typename decomposition::local_mapping_type mapping{};
    for (std::size_t d = 0; d < View::rank(); ++d) {
      result[d] = static_cast<std::size_t>(mapping.stride(d));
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
template <class View>
struct stencil_affine_access {
  typename View::accessor_type accessor;         // NOLINT(misc-non-private-member-variables-in-classes)
  typename View::data_handle_type handle;        // NOLINT(misc-non-private-member-variables-in-classes)
  std::size_t origin;                            // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, View::rank()> strides; // NOLINT(misc-non-private-member-variables-in-classes)

  IAI_STENCIL_INLINE auto at(std::size_t relative) const -> decltype(auto) {
    return accessor.access(handle, origin + relative);
  }
};

template <class View>
IAI_STENCIL_INLINE auto
bind_stencil_origin(const View& view, const std::array<std::size_t, View::rank()>& coordinates) {
  return stencil_affine_access<View>{
    view.accessor(),
    view.data_handle(),
    stencil_mapping_offset(view, coordinates, std::make_index_sequence<View::rank()>{}),
    stencil_strides(view)
  };
}

template <std::size_t Point, class Input, class Points>
IAI_STENCIL_INLINE auto
bind_stencil_point(const Input& input, const Points& points, const std::array<std::size_t, Points::rank>& begin) {
  auto shifted = begin;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    shifted[d] = stencil_shift(begin[d], points[Point][d]);
  }
  return bind_stencil_origin(input, shifted);
}

template <class Input, class Points, std::size_t... P>
IAI_STENCIL_INLINE auto bind_stencil_inputs(
  const Input& input,
  const Points& points,
  const std::array<std::size_t, Points::rank>& begin,
  std::index_sequence<P...>
) {
  return std::array<stencil_affine_access<Input>, Points::size>{bind_stencil_point<P>(input, points, begin)...};
}

template <class Output, class Input, class Updater, std::size_t Count, std::size_t... P>
IAI_STENCIL_INLINE void stencil_update(
  const stencil_affine_access<Output>& output,
  const std::array<stencil_affine_access<Input>, Count>& inputs,
  std::size_t output_offset,
  std::size_t input_offset,
  Updater& updater,
  std::index_sequence<P...>
) {
  typename Output::value_type result{};
  std::invoke(updater, result, std::array<typename Input::value_type, Count>{inputs[P].at(input_offset)...});
  output.at(output_offset) = std::move(result);
}

// StaticShape is zero for a clipped region, otherwise every bound remains a
// template constant all the way into the outlined leaf executor.
template <
  auto StaticShape,
  bool Left,
  bool Simd,
  std::size_t Depth = 0,
  class Output,
  class Input,
  std::size_t Count,
  class Updater>
IAI_STENCIL_INLINE void stencil_affine_loop(
  const stencil_affine_access<Output>& output,
  const std::array<stencil_affine_access<Input>, Count>& inputs,
  const std::array<std::size_t, Output::rank()>& extents,
  Updater& updater,
  std::size_t output_offset = 0,
  std::size_t input_offset  = 0
) {
  constexpr auto dimension = Left ? Output::rank() - 1 - Depth : Depth;
  const auto count         = StaticShape[dimension] == 0 ? extents[dimension] : StaticShape[dimension];
  const auto output_stride = output.strides[dimension];
  const auto input_stride  = inputs[0].strides[dimension];
  if constexpr (Depth + 1 == Output::rank()) {
    if constexpr (Simd) {
#if defined(_OPENMP)
#pragma omp simd
#endif
      for (std::size_t i = 0; i < count; ++i) {
        stencil_update(
          output,
          inputs,
          output_offset + i * output_stride,
          input_offset + i * input_stride,
          updater,
          std::make_index_sequence<Count>{}
        );
      }
    } else {
      for (std::size_t i = 0; i < count; ++i) {
        stencil_update(
          output,
          inputs,
          output_offset + i * output_stride,
          input_offset + i * input_stride,
          updater,
          std::make_index_sequence<Count>{}
        );
      }
    }
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      stencil_affine_loop<StaticShape, Left, Simd, Depth + 1>(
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

template <auto StaticShape, bool Left, class Output, class Input, class Points, class Updater>
IAI_STENCIL_INLINE void execute_stencil_region(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& box,
  Updater& updater
) {
  const auto bound_output = bind_stencil_origin(output, box.begin);
  const auto bound_inputs = bind_stencil_inputs(input, points, box.begin, std::make_index_sequence<Points::size>{});
  std::array<std::size_t, Points::rank> extents{};
  for (std::size_t d = 0; d < Points::rank; ++d) {
    extents[d] = box.end[d] - box.begin[d];
  }
  constexpr bool simd_safe
    = std::is_arithmetic_v<typename Output::value_type> && std::is_arithmetic_v<typename Input::value_type>
      && std::same_as<typename Output::accessor_type, std::default_accessor<typename Output::element_type>>
      && std::same_as<typename Input::accessor_type, std::default_accessor<typename Input::element_type>>;
  if constexpr (simd_safe) {
    constexpr std::size_t inner = Left ? 0 : Points::rank - 1;
    if (bound_output.strides[inner] == 1 && bound_inputs[0].strides[inner] == 1) {
      stencil_affine_loop<StaticShape, Left, true>(bound_output, bound_inputs, extents, updater);
      return;
    }
  }
  stencil_affine_loop<StaticShape, Left, false>(bound_output, bound_inputs, extents, updater);
}

template <std::size_t Rank, std::size_t Count>
struct stencil_partition {
  std::array<std::array<std::size_t, Count + 2>, Rank>
    boundaries{};                         // NOLINT(misc-non-private-member-variables-in-classes)
  std::array<std::size_t, Rank> counts{}; // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] constexpr auto region_count() const -> std::size_t {
    std::size_t result = 1;
    for (const auto count : counts) {
      if (result > std::numeric_limits<std::size_t>::max() / (count - 1)) {
        return std::numeric_limits<std::size_t>::max();
      }
      result *= count - 1;
    }
    return result;
  }
};

template <class Output, class Input, class Points>
constexpr auto make_stencil_partition(const Points& points) {
  constexpr auto shape = stencil_block_shape<Output, Input>();
  stencil_partition<Points::rank, Points::size> result;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    auto& boundaries = result.boundaries[d];
    auto& count      = result.counts[d];
    boundaries[0]    = 0;
    boundaries[1]    = shape[d];
    count            = 2;
    if constexpr (recognized_layout_tiled_mdspan<Input>) {
      for (std::size_t p = 0; p < Points::size; ++p) {
        const auto displacement = points[p][d];
        const auto residue      = stencil_magnitude(displacement) % shape[d];
        const auto crossing     = displacement < 0 ? residue : shape[d] - residue;
        if (crossing == 0 || crossing == shape[d]) {
          continue;
        }
        std::size_t position = 0;
        while (position < count && boundaries[position] < crossing) {
          ++position;
        }
        if (boundaries[position] != crossing) {
          for (std::size_t i = count; i > position; --i) {
            boundaries[i] = boundaries[i - 1];
          }
          boundaries[position] = crossing;
          ++count;
        }
      }
    }
  }
  return result;
}

template <std::size_t Rank, std::size_t Count>
constexpr auto stencil_partition_region(const stencil_partition<Rank, Count>& partition, std::size_t region) {
  stencil_box<Rank> box;
  for (std::size_t d = Rank; d > 0; --d) {
    const auto index = region % (partition.counts[d - 1] - 1);
    region /= partition.counts[d - 1] - 1;
    box.begin[d - 1] = partition.boundaries[d - 1][index];
    box.end[d - 1]   = partition.boundaries[d - 1][index + 1];
  }
  return box;
}

template <std::size_t Rank>
IAI_STENCIL_INLINE auto clip_stencil_region(
  stencil_box<Rank>& box,
  const std::array<std::size_t, Rank>& origin,
  const stencil_box<Rank>& interior,
  bool& full
) -> bool {
  full = true;
  for (std::size_t d = 0; d < Rank; ++d) {
    const auto lower = interior.begin[d] > origin[d] ? interior.begin[d] - origin[d] : 0;
    const auto begin = std::max(box.begin[d], lower);
    const auto end   = std::min(box.end[d], interior.end[d] - origin[d]);
    full             = full && begin == box.begin[d] && end == box.end[d];
    if (begin >= end) {
      return false;
    }
    box.begin[d] = origin[d] + begin;
    box.end[d]   = origin[d] + end;
  }
  return true;
}

template <std::size_t Region, bool Left, class Output, class Input, class Points, class Updater>
IAI_STENCIL_INLINE void execute_static_stencil_region(
  const Output& output,
  const Input& input,
  const Points& points,
  const std::array<std::size_t, Points::rank>& origin,
  const stencil_box<Points::rank>& interior,
  Updater& updater
) {
  constexpr auto local = stencil_partition_region(make_stencil_partition<Output, Input>(Points{}), Region);
  constexpr auto shape = [=] -> auto {
    auto result = local.end;
    for (std::size_t d = 0; d < Points::rank; ++d) {
      result[d] -= local.begin[d];
    }
    return result;
  }();
  auto box  = local;
  bool full = false;
  if (!clip_stencil_region(box, origin, interior, full)) {
    return;
  }
  if (full) {
    execute_stencil_region<shape, Left>(output, input, points, box, updater);
  } else {
    execute_stencil_region<std::array<std::size_t, Points::rank>{}, Left>(output, input, points, box, updater);
  }
}

template <bool Left, class Output, class Input, class Points, class Updater, std::size_t... Regions>
IAI_STENCIL_INLINE void execute_static_stencil_block(
  const Output& output,
  const Input& input,
  const Points& points,
  const std::array<std::size_t, Points::rank>& origin,
  const stencil_box<Points::rank>& interior,
  Updater& updater,
  std::index_sequence<Regions...>
) {
  (execute_static_stencil_region<Regions, Left>(output, input, points, origin, interior, updater), ...);
}

template <bool Left, std::size_t Depth = 0, class Output, class Input, class Points, class Updater>
IAI_STENCIL_INLINE void execute_runtime_stencil_regions(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_partition<Points::rank, Points::size>& partition,
  const std::array<std::size_t, Points::rank>& origin,
  const stencil_box<Points::rank>& interior,
  stencil_box<Points::rank>& local,
  Updater& updater
) {
  for (std::size_t region = 0; region + 1 < partition.counts[Depth]; ++region) {
    local.begin[Depth] = partition.boundaries[Depth][region];
    local.end[Depth]   = partition.boundaries[Depth][region + 1];
    if constexpr (Depth + 1 == Points::rank) {
      auto box  = local;
      bool full = false;
      if (clip_stencil_region(box, origin, interior, full)) {
        execute_stencil_region<std::array<std::size_t, Points::rank>{}, Left>(output, input, points, box, updater);
      }
    } else {
      execute_runtime_stencil_regions<Left, Depth + 1>(
        output,
        input,
        points,
        partition,
        origin,
        interior,
        local,
        updater
      );
    }
  }
}

template <bool Left, class Output, class Input, class Points, class Updater>
void host_stencil(
  const Output& output,
  const Input& input,
  const Points& points,
  const stencil_box<Points::rank>& interior,
  Updater& updater
) {
  constexpr auto shape = stencil_block_shape<Output, Input>();
  const auto partition = make_stencil_partition<Output, Input>(points);
  std::array<std::size_t, Points::rank> first{};
  std::array<std::size_t, Points::rank> counts{};
  std::size_t work_count = 1;
  for (std::size_t d = 0; d < Points::rank; ++d) {
    first[d]  = interior.begin[d] / shape[d];
    counts[d] = (interior.end[d] - 1) / shape[d] - first[d] + 1;
    assert(work_count <= std::numeric_limits<std::size_t>::max() / counts[d]);
    work_count *= counts[d];
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t work = 0; work < work_count; ++work) {
    std::array<std::size_t, Points::rank> origin{};
    auto remaining = work;
    for (std::size_t position = 0; position < Points::rank; ++position) {
      const auto d = stencil_outer_left<Output>() ? position : Points::rank - 1 - position;
      origin[d]    = (first[d] + remaining % counts[d]) * shape[d];
      remaining /= counts[d];
    }
    // Bound expansion prevents a large/high-rank footprint from producing an
    // exponential number of leaf specializations. The residual still uses
    // affine regions, with no source-tile choice in its element loops.
    if constexpr (Points::is_static) {
      constexpr auto regions = make_stencil_partition<Output, Input>(Points{}).region_count();
      if constexpr (regions <= 64) {
        execute_static_stencil_block<
          Left>(output, input, points, origin, interior, updater, std::make_index_sequence<regions>{});
      } else {
        stencil_box<Points::rank> local;
        execute_runtime_stencil_regions<Left>(output, input, points, partition, origin, interior, local, updater);
      }
    } else {
      stencil_box<Points::rank> local;
      execute_runtime_stencil_regions<Left>(output, input, points, partition, origin, interior, local, updater);
    }
  }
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
      typename Output::value_type result{};
      std::invoke(updater, result, std::move(values));
      output.accessor().access(
        output.data_handle(),
        stencil_mapping_offset(output, coordinate, std::make_index_sequence<Points::rank>{})
      ) = std::move(result);
    } else {
      stencil_reference_loop<Depth + 1>(output, input, points, box, coordinate, updater);
    }
  }
}

template <bool Reference = false, class Output, class Input, class Points, class Updater>
void dispatch_stencil(const Output& output, const Input& input, const Points& points, Updater& updater) {
  const auto interior = stencil_interior(output, input, points);
  for (std::size_t d = 0; d < Points::rank; ++d) {
    if (interior.begin[d] == interior.end[d]) {
      return;
    }
  }
  stencil_assert_no_overlap(output, input);
  if constexpr (Reference) {
    std::array<std::size_t, Points::rank> coordinate{};
    stencil_reference_loop(output, input, points, interior, coordinate, updater);
  } else if constexpr (std::same_as<typename Output::layout_type, std::layout_stride>) {
    // Runtime unit-stride guards authorize SIMD; arbitrary strides retain the
    // general affine path. First-axis contiguous views get left-major loops.
    if (output.mapping().stride(0) == 1) {
      host_stencil<true>(output, input, points, interior, updater);
    } else {
      host_stencil<false>(output, input, points, interior, updater);
    }
  } else {
    host_stencil<stencil_inner_left<Output>()>(output, input, points, interior, updater);
  }
}

} // namespace iai::detail

#undef IAI_STENCIL_INLINE

#endif // INCLUDED_IAI_DETAIL_STENCIL
