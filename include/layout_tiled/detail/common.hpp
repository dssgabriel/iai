// include/layout_tiled/detail/common.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_COMMON
#define INCLUDED_LAYOUT_TILED_DETAIL_COMMON

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "macros.hpp"

namespace layout_tiled::detail {

template <class T, class IndexType>
concept index_convertible = std::is_convertible_v<T, IndexType> && std::is_nothrow_constructible_v<IndexType, T>;

template <class T>
inline constexpr bool is_extents_v = false;

template <class IndexType, size_t... Extents>
inline constexpr bool is_extents_v<std::extents<IndexType, Extents...>> = true;

template <class T>
concept extents_specialization = is_extents_v<T>;

template <std::integral IdxType, class From>
  requires std::integral<From>
LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto is_idx_in_extent(IdxType extent, From value) noexcept -> bool {
  return std::cmp_greater_equal(value, 0) && std::cmp_less(value, extent);
}

template <class IndexType, std::integral IdxType, class From>
  requires index_convertible<From, IndexType>
LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto convert_and_check_idx(IdxType extent, From&& value) noexcept
  -> IndexType {
  if constexpr (std::integral<std::remove_cvref_t<From>>) {
    assert("layout_tiled: out of bounds indexing" && is_idx_in_extent(extent, value));
    return static_cast<IndexType>(value);
  } else {
    const auto converted = static_cast<IndexType>(std::forward<From>(value));
    assert("layout_tiled: out of bounds indexing" && is_idx_in_extent(extent, converted));
    return converted;
  }
}

template <class IndexType, std::integral IdxType, class V>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto is_idx_value_in_extent(IdxType extent, const V& v) noexcept -> bool {
  if constexpr (std::integral<V>) {
    return is_idx_in_extent(extent, v);
  } else {
    return is_idx_in_extent(extent, static_cast<IndexType>(v));
  }
}

template <size_t... Idxs, class Extents, class... From>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto
is_md_idx_in_span([[maybe_unused]] std::index_sequence<Idxs...> _, const Extents& ext, const From&... values) noexcept
  -> bool {
  return (is_idx_value_in_extent<typename Extents::index_type>(ext.extent(Idxs), values) && ...);
}

template <class IndexType, size_t... TileExtents>
consteval auto tile_size_is_representable() noexcept -> bool {
  size_t product           = 1;
  constexpr auto max_index = static_cast<size_t>((std::numeric_limits<IndexType>::max)());
  for (const size_t extent : std::array<size_t, sizeof...(TileExtents)>{TileExtents...}) {
    if (extent > max_index / product) {
      return false;
    }
    product *= extent;
  }
  return true;
}

/// If `i > 0`, returns the product of extents up to `i` for all `k` in [0, i), otherwise 1.
///
/// Precondition: `i < sizeof...(Exts)`
template <class E, size_t... Exts>
LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto fwd_prod_of_extents(size_t i) noexcept -> E {
  constexpr auto table = []() consteval -> std::array<E, sizeof...(Exts)> {
    constexpr std::array<size_t, sizeof...(Exts)> extents{Exts...};
    std::array<E, sizeof...(Exts)> result{};
    E product = 1;
    for (size_t k = 0; k < sizeof...(Exts); ++k) {
      result[k] = product;
      if (k + 1 < sizeof...(Exts)) {
        product = static_cast<E>(product * static_cast<E>(extents[k]));
      }
    }
    return result;
  }
  ();
  assert(i < sizeof...(Exts));
  return table[i];
}

/// If `i + 1 < sizeof...(Exts)`, returns the product of extents for all `k` in [i+1, sizeof...(Exts)), otherwise 1.
///
/// Precondition: `i < sizeof...(Exts)`
template <class E, size_t... Exts>
LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto rev_prod_of_extents(size_t i) noexcept -> E {
  constexpr auto table = []() consteval -> std::array<E, sizeof...(Exts)> {
    constexpr std::array<size_t, sizeof...(Exts)> extents{Exts...};
    std::array<E, sizeof...(Exts)> result{};
    E product = 1;
    for (size_t k = sizeof...(Exts); k > 0; --k) {
      result[k - 1] = product;
      if (k > 1) {
        product = static_cast<E>(product * static_cast<E>(extents[k - 1]));
      }
    }
    return result;
  }
  ();
  assert(i < sizeof...(Exts));
  return table[i];
}

} // namespace layout_tiled::detail

#endif // INCLUDED_LAYOUT_TILED_DETAIL_COMMON
