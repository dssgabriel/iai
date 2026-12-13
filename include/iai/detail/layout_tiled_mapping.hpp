// include/iai/detail/layout_tiled_mapping.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_LAYOUT_TILED_MAPPING
#define INCLUDED_IAI_DETAIL_LAYOUT_TILED_MAPPING

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <layout_tiled/layout_tiled_strided.hpp>

namespace iai::detail {

template <class Output, class Input>
[[nodiscard]] auto same_view_mapping(const Output& output, const Input& input) noexcept -> bool {
  if constexpr (std::same_as<typename Output::layout_type, typename Input::layout_type> && requires {
                  { output.mapping() == input.mapping() } -> std::convertible_to<bool>;
                }) {
    return static_cast<bool>(output.mapping() == input.mapping());
  } else {
    return false;
  }
}

template <class>
struct known_layout_tiled_layout {
  static constexpr bool is_recognized = false;
};

template <std::size_t... TileExtents>
struct known_layout_tiled_layout<layout_tiled::layout_rtr<TileExtents...>> {
  static constexpr bool is_recognized = true;
  static constexpr std::array<std::size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
  using outer_layout_type = std::layout_right;
  using inner_layout_type = std::layout_right;
};

template <std::size_t... TileExtents>
struct known_layout_tiled_layout<layout_tiled::layout_rtl<TileExtents...>> {
  static constexpr bool is_recognized = true;
  static constexpr std::array<std::size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
  using outer_layout_type = std::layout_right;
  using inner_layout_type = std::layout_left;
};

template <std::size_t... TileExtents>
struct known_layout_tiled_layout<layout_tiled::layout_ltr<TileExtents...>> {
  static constexpr bool is_recognized = true;
  static constexpr std::array<std::size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
  using outer_layout_type = std::layout_left;
  using inner_layout_type = std::layout_right;
};

template <std::size_t... TileExtents>
struct known_layout_tiled_layout<layout_tiled::layout_ltl<TileExtents...>> {
  static constexpr bool is_recognized = true;
  static constexpr std::array<std::size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
  using outer_layout_type = std::layout_left;
  using inner_layout_type = std::layout_left;
};

template <class Mapping>
consteval auto is_exact_layout_tiled_mapping() -> bool {
  using mapping_type = std::remove_cvref_t<Mapping>;
  if constexpr (!requires {
                  typename mapping_type::layout_type;
                  typename mapping_type::extents_type;
                }) {
    return false;
  } else {
    using layout_type = typename mapping_type::layout_type;
    if constexpr (!known_layout_tiled_layout<layout_type>::is_recognized) {
      return false;
    } else {
      using expected_mapping = typename layout_type::template mapping<typename mapping_type::extents_type>;
      return std::same_as<mapping_type, expected_mapping>;
    }
  }
}

template <class Mapping>
struct layout_tiled_mapping_traits {
  static constexpr bool is_recognized = false;
};

template <class Mapping>
  requires (is_exact_layout_tiled_mapping<Mapping>())
struct layout_tiled_mapping_traits<Mapping> : known_layout_tiled_layout<typename Mapping::layout_type> {
  using mapping_type = Mapping;
  using extents_type = typename mapping_type::extents_type;
  using layout_type  = typename mapping_type::layout_type;

  static constexpr bool has_linear_fast_dim                           = mapping_type::has_linear_fast_dim();
  static constexpr std::size_t fast_dim                               = mapping_type::fast_dim();
  static constexpr std::array<bool, extents_type::rank()> linear_axes = mapping_type::linear_axes();

  template <std::size_t Dim>
  static constexpr bool is_axis_linear = mapping_type::template is_axis_linear<Dim>();

  template <std::size_t Dim>
  static constexpr bool is_axis_boundary_continuous = mapping_type::template is_axis_boundary_continuous<Dim>();
};

template <class Mapping>
concept recognized_layout_tiled_mapping = layout_tiled_mapping_traits<std::remove_cvref_t<Mapping>>::is_recognized;

template <class View>
concept recognized_layout_tiled_mdspan = requires {
  typename std::remove_cvref_t<View>::mapping_type;
} && recognized_layout_tiled_mapping<typename std::remove_cvref_t<View>::mapping_type>;

template <class>
struct known_layout_tiled_strided_layout {
  static constexpr bool is_recognized = false;
};

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
template <std::size_t... TileExtents>
struct known_layout_tiled_strided_layout<layout_tiled::layout_tiled_strided<TileExtents...>> {
  static constexpr bool is_recognized = true;
  static constexpr std::array<std::size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
};
#endif

template <class Mapping>
consteval auto is_exact_layout_tiled_strided_mapping() -> bool {
  using mapping_type = std::remove_cvref_t<Mapping>;
  if constexpr (!requires {
                  typename mapping_type::layout_type;
                  typename mapping_type::extents_type;
                }) {
    return false;
  } else {
    using layout_type = typename mapping_type::layout_type;
    if constexpr (!known_layout_tiled_strided_layout<layout_type>::is_recognized) {
      return false;
    } else {
      using expected_mapping = typename layout_type::template mapping<typename mapping_type::extents_type>;
      return std::same_as<mapping_type, expected_mapping>;
    }
  }
}

template <class Mapping>
struct layout_tiled_strided_mapping_traits {
  static constexpr bool is_recognized = false;
};

template <class Mapping>
  requires (is_exact_layout_tiled_strided_mapping<Mapping>())
struct layout_tiled_strided_mapping_traits<Mapping>
    : known_layout_tiled_strided_layout<typename Mapping::layout_type> {
  using mapping_type = Mapping;
  using extents_type = typename mapping_type::extents_type;
  using layout_type  = typename mapping_type::layout_type;

  template <std::size_t Dim>
  static constexpr bool is_axis_boundary_continuous = false;
};

template <class Mapping>
concept recognized_layout_tiled_strided_mapping
  = layout_tiled_strided_mapping_traits<std::remove_cvref_t<Mapping>>::is_recognized;

template <class View>
concept recognized_layout_tiled_strided_mdspan = requires {
  typename std::remove_cvref_t<View>::mapping_type;
} && recognized_layout_tiled_strided_mapping<typename std::remove_cvref_t<View>::mapping_type>;

template <class Mapping>
concept any_recognized_layout_tiled_mapping
  = recognized_layout_tiled_mapping<Mapping> || recognized_layout_tiled_strided_mapping<Mapping>;

template <class View>
concept any_recognized_layout_tiled_mdspan
  = recognized_layout_tiled_mdspan<View> || recognized_layout_tiled_strided_mdspan<View>;

template <class Mapping>
struct any_layout_tiled_mapping_traits {
  static constexpr bool is_recognized = false;
};

template <class Mapping>
  requires recognized_layout_tiled_mapping<Mapping>
struct any_layout_tiled_mapping_traits<Mapping> : layout_tiled_mapping_traits<Mapping> {};

template <class Mapping>
  requires recognized_layout_tiled_strided_mapping<Mapping>
struct any_layout_tiled_mapping_traits<Mapping> : layout_tiled_strided_mapping_traits<Mapping> {};

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_LAYOUT_TILED_MAPPING
