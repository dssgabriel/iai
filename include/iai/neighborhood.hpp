// include/iai/neighborhood.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_NEIGHBORHOOD
#define INCLUDED_IAI_NEIGHBORHOOD

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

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

enum class stencil_pattern : std::uint8_t {
  cross,
  star,
  box
};

// Validate counts before forming arrays or index sequences. Zero is an invalid
// descriptor; even an order-zero pattern contains its center.
template <stencil_pattern Kind, std::size_t Rank, std::size_t Order>
consteval auto stencil_pattern_size() -> std::size_t {
  constexpr auto coordinate_max = std::numeric_limits<std::ptrdiff_t>::max();
  if constexpr (Rank == 0 || std::cmp_greater(Order, coordinate_max)) {
    return 0;
  } else {
    constexpr auto size_max = std::numeric_limits<std::size_t>::max();
    constexpr auto max_bytes
      = std::cmp_less(coordinate_max, size_max) ? static_cast<std::size_t>(coordinate_max) : size_max;
    constexpr auto max_count = max_bytes / sizeof(std::ptrdiff_t) / Rank;
    if constexpr (max_count == 0) {
      return 0;
    } else if constexpr (Order == 0) {
      return 1;
    } else if constexpr (Kind == stencil_pattern::cross) {
      return Order > (max_count - 1) / Rank / 2 ? 0 : 1 + 2 * Rank * Order;
    } else if constexpr (Kind == stencil_pattern::star) {
      const auto limit       = (max_count - 1) / Order + 1;
      std::size_t directions = 1;
      for (std::size_t d = 0; d < Rank; ++d) {
        if (directions > limit / 3) {
          return 0;
        }
        directions *= 3;
      }
      return 1 + Order * (directions - 1);
    } else {
      if (Order > (max_count - 1) / 2) {
        return 0;
      }
      const auto width  = 2 * Order + 1;
      std::size_t count = 1;
      for (std::size_t d = 0; d < Rank; ++d) {
        if (count > max_count / width) {
          return 0;
        }
        count *= width;
      }
      return count;
    }
  }
}

template <stencil_pattern Kind, std::size_t Rank, std::size_t Order>
  requires (stencil_pattern_size<Kind, Rank, Order>() != 0)
consteval auto make_stencil_pattern() {
  std::array<std::array<std::ptrdiff_t, Rank>, stencil_pattern_size<Kind, Rank, Order>()> points{};
  std::array<std::ptrdiff_t, Rank> point{};
  std::size_t next = 0;
  // Enumerate directly in lexicographic order. A nonzero coordinate fixes a
  // star ray's magnitude; a cross permits no further nonzero coordinates.
  // This visits the selected points, without scanning the enclosing box.
  const auto visit = [&](auto&& self, std::size_t axis, std::ptrdiff_t magnitude) -> void {
    if (axis == Rank) {
      points[next++] = point;
      return;
    }
    auto radius         = static_cast<std::ptrdiff_t>(Order);
    std::ptrdiff_t step = 1;
    if constexpr (Kind == stencil_pattern::cross) {
      if (magnitude != 0) {
        radius = 0;
      }
    } else if constexpr (Kind == stencil_pattern::star) {
      if (magnitude != 0) {
        radius = step = magnitude;
      }
    }
    for (auto coordinate = -radius;; coordinate += step) {
      point[axis]               = coordinate;
      const auto next_magnitude = magnitude != 0 ? magnitude : coordinate < 0 ? -coordinate : coordinate;
      self(self, axis + 1, next_magnitude);
      if (coordinate == radius) {
        break;
      }
    }
  };
  visit(visit, 0, 0);
  return points;
}

template <std::size_t... Axes>
auto stencil_pattern_axes(std::index_sequence<Axes...>) -> axis_list<Axes...>;

template <stencil_pattern Kind, std::size_t Rank, std::size_t Order>
  requires (stencil_pattern_size<Kind, Rank, Order>() != 0)
struct pattern_neighborhood {
  using axes_type                   = decltype(stencil_pattern_axes(std::make_index_sequence<Rank>{}));
  static constexpr std::size_t rank = Rank;
  static constexpr std::size_t size = stencil_pattern_size<Kind, Rank, Order>();
  static constexpr bool is_static   = true;
  static constexpr auto points      = make_stencil_pattern<Kind, Rank, Order>();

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

template <stencil_pattern Kind, std::size_t Rank, std::size_t Order>
inline constexpr bool is_neighborhood<pattern_neighborhood<Kind, Rank, Order>> = true;

// Passing a structural value as a template argument preserves its coordinates
// through outlined executor helpers, unlike an ordinary constexpr argument.
template <auto Value>
  requires is_neighborhood<std::remove_cvref_t<decltype(Value)>>
struct constant_neighborhood {
  using axes_type                   = typename decltype(Value)::axes_type;
  static constexpr std::size_t rank = decltype(Value)::rank;
  static constexpr std::size_t size = decltype(Value)::size;
  static constexpr bool is_static   = true;
  static constexpr auto points      = Value.points;

  [[nodiscard]] constexpr auto operator[](std::size_t point) const noexcept {
    return points[point];
  }
};

template <auto Value>
inline constexpr bool is_neighborhood<constant_neighborhood<Value>> = true;

using std::get;

template <std::size_t Dimension, class Point>
constexpr auto stencil_coordinate(const Point& point) noexcept(noexcept(get<Dimension>(point)))
  -> decltype(get<Dimension>(point)) {
  return get<Dimension>(point);
}

template <class Coordinate>
concept stencil_coordinate_type
  = std::is_integral_v<std::remove_cvref_t<Coordinate>>
    && std::numeric_limits<std::remove_cvref_t<Coordinate>>::digits <= std::numeric_limits<std::ptrdiff_t>::digits;

template <class Point, std::size_t Rank>
consteval auto valid_stencil_point() -> bool {
  if constexpr (!requires { std::tuple_size<Point>::value; }) { // NOLINT(modernize-type-traits)
    return false;
  } else {
    if constexpr (std::tuple_size_v<Point> != Rank) {
      return false;
    } else {
      return []<std::size_t... D>(std::index_sequence<D...>) -> auto {
        return (requires(const Point& point) {
          { stencil_coordinate<D>(point) } -> stencil_coordinate_type;
        } && ...);
      }(std::make_index_sequence<Rank>{});
    }
  }
}

} // namespace detail

/// Center and axial rays, with 1 + 2*Rank*Order points.
/// All patterns use axes 0..Rank-1 and lexicographic offset order. Order is the
/// radius in array elements, not numerical accuracy; zero selects only center.
template <std::size_t Rank, std::size_t Order = 1>
  requires (detail::stencil_pattern_size<detail::stencil_pattern::cross, Rank, Order>() != 0)
inline constexpr detail::pattern_neighborhood<detail::stencil_pattern::cross, Rank, Order> cross{};

/// Center, axial and diagonal rays: 1 + Order*(3^Rank - 1) points.
/// Each nonzero coordinate of an offset has the same magnitude.
template <std::size_t Rank, std::size_t Order = 1>
  requires (detail::stencil_pattern_size<detail::stencil_pattern::star, Rank, Order>() != 0)
inline constexpr detail::pattern_neighborhood<detail::stencil_pattern::star, Rank, Order> star{};

/// Every offset in [-Order, Order]^Rank, including center.
template <std::size_t Rank, std::size_t Order = 1>
  requires (detail::stencil_pattern_size<detail::stencil_pattern::box, Rank, Order>() != 0)
inline constexpr detail::pattern_neighborhood<detail::stencil_pattern::box, Rank, Order> box{};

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

/// Separate brace points: neighborhood<I,J>({-1,0}, {0,0}, {1,0}).
template <std::size_t... Axes, std::size_t... Dimensions>
  requires (
    detail::valid_stencil_axes<detail::axis_list<Axes...>>() && sizeof...(Dimensions) > 0
    && ((Dimensions == sizeof...(Axes)) && ...)
  )
// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
[[nodiscard]] constexpr auto neighborhood(const std::ptrdiff_t (&... points)[Dimensions]) noexcept {
  return detail::runtime_neighborhood<detail::axis_list<Axes...>, sizeof...(Dimensions)>{{{std::to_array(points)...}}};
}

/// Tuple-like points with integral coordinate types wholly representable in
/// ptrdiff_t. Explicitly convert wider types after validating their range.
template <std::size_t... Axes, class... Points>
  requires (
    detail::valid_stencil_axes<detail::axis_list<Axes...>>() && sizeof...(Points) > 0
    && (detail::valid_stencil_point<Points, sizeof...(Axes)>() && ...)
  )
[[nodiscard]] constexpr auto neighborhood(const Points&... points) {
  const auto coordinates = []<std::size_t... D>(const auto& point, std::index_sequence<D...>) -> auto {
    return std::array<std::ptrdiff_t, sizeof...(Axes)>{
      static_cast<std::ptrdiff_t>(detail::stencil_coordinate<D>(point))...
    };
  };
  return detail::runtime_neighborhood<detail::axis_list<Axes...>, sizeof...(Points)>{
    {{coordinates(points, std::make_index_sequence<sizeof...(Axes)>{})...}}
  };
}

} // namespace iai

#endif // INCLUDED_IAI_NEIGHBORHOOD
