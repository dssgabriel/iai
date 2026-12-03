// include/iai/neighborhood.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_NEIGHBORHOOD
#define INCLUDED_IAI_NEIGHBORHOOD

#include <array>
#include <cstddef>
#include <type_traits>

#include "detail/axis.hpp"

namespace iai {

/// An affine displacement in mdspan dimension order.
template <std::ptrdiff_t... Coordinates>
struct offset {
  static constexpr std::size_t rank = sizeof...(Coordinates);
  static constexpr std::array<std::ptrdiff_t, rank> values{Coordinates...};
};

namespace detail {

template <class>
inline constexpr bool is_stencil_offset = false;

template <std::ptrdiff_t... Coordinates>
inline constexpr bool is_stencil_offset<offset<Coordinates...>> = true;

template <class... Offsets>
struct offset_list {};

template <class Axes>
consteval auto valid_stencil_axes() -> bool {
  if (Axes::size == 0 || !Axes::is_unique()) {
    return false;
  }
  for (const auto axis : Axes::values) {
    if (axis >= Axes::size) {
      return false;
    }
  }
  return true;
}

template <class Axes, class... Offsets>
struct static_neighborhood {
  using axes_type                   = Axes;
  static constexpr std::size_t rank = Axes::size;
  static constexpr std::size_t size = sizeof...(Offsets);
  static constexpr bool is_static   = true;
  static constexpr std::array<std::array<std::ptrdiff_t, rank>, size> points{Offsets::values...};

  [[nodiscard]] constexpr auto operator[](std::size_t point) const noexcept {
    return points[point];
  }
};

template <class Axes, std::size_t Count>
struct runtime_neighborhood {
  using axes_type                   = Axes;
  static constexpr std::size_t rank = Axes::size;
  static constexpr std::size_t size = Count;
  static constexpr bool is_static   = false;
  std::array<std::array<std::ptrdiff_t, rank>, size> points{}; // NOLINT(misc-non-private-member-variables-in-classes)

  [[nodiscard]] constexpr auto operator[](std::size_t point) const noexcept {
    return points[point];
  }
};

template <class>
inline constexpr bool is_neighborhood = false;

template <class Axes, class... Offsets>
inline constexpr bool is_neighborhood<static_neighborhood<Axes, Offsets...>> = true;

template <class Axes, std::size_t Count>
inline constexpr bool is_neighborhood<runtime_neighborhood<Axes, Count>> = true;

} // namespace detail

/// A typed compile-time footprint; pass this to neighborhood<Axes...>().
template <class... Offsets>
  requires ((detail::is_stencil_offset<Offsets>) && ...)
inline constexpr detail::offset_list<Offsets...> offsets{};

/// Describe a compile-time footprint without inspecting operand storage.
template <std::size_t... Axes, class... Offsets>
  requires (
    detail::valid_stencil_axes<detail::axis_list<Axes...>>() && sizeof...(Offsets) > 0
    && ((detail::is_stencil_offset<Offsets> && Offsets::rank == sizeof...(Axes)) && ...)
  )
[[nodiscard]] constexpr auto neighborhood(detail::offset_list<Offsets...>) noexcept {
  return detail::static_neighborhood<detail::axis_list<Axes...>, Offsets...>{};
}

/// Describe runtime offsets with a statically known rank and point count.
/// Example: neighborhood<I,J>({{-1,0}, {0,-1}, {0,0}, {0,1}, {1,0}}).
template <std::size_t... Axes, std::size_t Count>
  requires (detail::valid_stencil_axes<detail::axis_list<Axes...>>() && Count > 0)
// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
[[nodiscard]] constexpr auto neighborhood(const std::ptrdiff_t (&points)[Count][sizeof...(Axes)]) noexcept {
  detail::runtime_neighborhood<detail::axis_list<Axes...>, Count> result;
  for (std::size_t p = 0; p < Count; ++p) {
    for (std::size_t d = 0; d < sizeof...(Axes); ++d) {
      result.points[p][d] = points[p][d];
    }
  }
  return result;
}

} // namespace iai

#endif // INCLUDED_IAI_NEIGHBORHOOD
