// include/layout_tiled/detail/common.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_COMMON
#define INCLUDED_LAYOUT_TILED_DETAIL_COMMON

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <version>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "macros.hpp"

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN) || (defined(__cpp_lib_submdspan) && __cpp_lib_submdspan >= 202603L)
#define LAYOUT_TILED_HAS_SUBMDSPAN
#include <tuple>
#endif

namespace layout_tiled::detail {

template <class T, class IndexType>
concept index_convertible = std::is_convertible_v<T, IndexType> && std::is_nothrow_constructible_v<IndexType, T>;

template <class T>
inline constexpr bool is_extents_v = false;

template <class IndexType, size_t... Extents>
inline constexpr bool is_extents_v<std::extents<IndexType, Extents...>> = true;

template <class T>
concept extents_specialization = is_extents_v<T>;

template <class T>
concept standard_order_layout = std::same_as<T, std::layout_left> || std::same_as<T, std::layout_right>;

template <class T>
concept character_type = std::same_as<T, char> || std::same_as<T, wchar_t> || std::same_as<T, char8_t>
                         || std::same_as<T, char16_t> || std::same_as<T, char32_t>;

template <std::integral IdxType, class From>
  requires std::integral<From>
LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto is_idx_in_extent(IdxType extent, From value) noexcept -> bool {
  if constexpr (std::same_as<From, bool>) {
    return extent > IdxType{0} && (!value || extent > IdxType{1});
  } else if constexpr (character_type<From>) {
    if constexpr (std::is_signed_v<From>) {
      if (value < From{0}) {
        return false;
      }
      const auto v = static_cast<std::uintmax_t>(static_cast<std::make_unsigned_t<From>>(value));
      return std::cmp_less(v, extent);
    } else {
      const auto v = static_cast<std::uintmax_t>(value);
      return std::cmp_less(v, extent);
    }
  } else {
    return std::cmp_greater_equal(value, 0) && std::cmp_less(value, extent);
  }
}

template <class IndexType, std::integral IdxType, class From>
  requires index_convertible<From, IndexType>
LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto
convert_and_check_idx([[maybe_unused]] IdxType extent, From&& value) noexcept -> IndexType {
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
  using wide_t             = std::common_type_t<size_t, std::make_unsigned_t<IndexType>>;
  wide_t product           = 1;
  constexpr auto max_index = static_cast<wide_t>((std::numeric_limits<IndexType>::max)());
  for (const size_t extent : std::array<size_t, sizeof...(TileExtents)>{TileExtents...}) {
    const auto ext = static_cast<wide_t>(extent);
    if (ext > max_index / product) {
      return false;
    }
    product *= ext;
  }
  return true;
}

template <class E, size_t... Exts>
inline constexpr std::array<E, sizeof...(Exts)> fwd_prod_table_v = []() consteval -> std::array<E, sizeof...(Exts)> {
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

template <class E, size_t... Exts>
inline constexpr std::array<E, sizeof...(Exts)> rev_prod_table_v = []() consteval -> std::array<E, sizeof...(Exts)> {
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

/// If `i > 0`, returns the product of extents up to `i` for all `k` in [0, i), otherwise 1.
///
/// Precondition: `i < sizeof...(Exts)`
template <class E, size_t... Exts>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto fwd_prod_of_extents(size_t i) noexcept -> E {
  assert(i < sizeof...(Exts));
  return fwd_prod_table_v<E, Exts...>[i];
}

/// If `i + 1 < sizeof...(Exts)`, returns the product of extents for all `k` in [i+1, sizeof...(Exts)), otherwise 1.
///
/// Precondition: `i < sizeof...(Exts)`
template <class E, size_t... Exts>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto rev_prod_of_extents(size_t i) noexcept -> E {
  assert(i < sizeof...(Exts));
  return rev_prod_table_v<E, Exts...>[i];
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
template <class Tuple>
consteval auto first_canonical_slice(const Tuple& t) noexcept {
  using std::get;
  return get<0>(t);
}

/// Exact canonical constant-index type produced by the active `mdspan` provider's
/// `std::canonical_slices` (e.g., `std::constant_wrapper` in ISO C++26, or
/// Kokkos `mdspan`'s backport when `<type_traits>` lacks `std::constant_wrapper`).
template <class IndexType, IndexType Value>
using canonical_constant_t = std::remove_cvref_t<decltype(first_canonical_slice(
  std::canonical_slices(std::dextents<IndexType, 1>{}, std::integral_constant<IndexType, Value>{})
))>;

template <class T, class IndexType>
consteval auto is_provider_canonical_constant_wrapper() noexcept -> bool {
  if constexpr (requires {
                  typename T::value_type;
                  T::value;
                }) {
    if constexpr (std::same_as<typename T::value_type, IndexType>) {
      if constexpr (std::cmp_greater_equal(T::value, 0)) {
        return std::same_as<T, canonical_constant_t<IndexType, T::value>>;
      }
    }
  }
  return false;
}

template <class T, class IndexType>
concept canonical_constant_wrapper = is_provider_canonical_constant_wrapper<T, IndexType>();

template <class T, class IndexType>
concept canonical_index = std::same_as<T, IndexType> || canonical_constant_wrapper<T, IndexType>;

template <class T, class IndexType>
inline constexpr bool is_canonical_extent_slice_v = false;

template <class Offset, class Extent, class Stride, class IndexType>
  requires canonical_index<Offset, IndexType> && canonical_index<Extent, IndexType>
             && canonical_index<Stride, IndexType>
             && (!canonical_constant_wrapper<Extent, IndexType> || !canonical_constant_wrapper<Stride, IndexType> || Extent::value < 2 || Stride::value > 0)
inline constexpr bool is_canonical_extent_slice_v<std::extent_slice<Offset, Extent, Stride>, IndexType> = true;

template <class T, class IndexType>
concept canonical_extent_slice = is_canonical_extent_slice_v<T, IndexType>;

/// Canonical slice types accepted by C++26 `submdspan_mapping` ([mdspan.sub.map.sliceable]).
template <class S, class IndexType>
concept canonical_slice
  = std::same_as<S, std::full_extent_t> || canonical_index<S, IndexType> || canonical_extent_slice<S, IndexType>;

/// Returns the lower bound of a canonical slice specifier.
template <class IndexType, canonical_slice<IndexType> Slice>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto first_of(Slice s) noexcept -> IndexType {
  if constexpr (std::same_as<Slice, std::full_extent_t>) {
    return IndexType{0};
  } else if constexpr (canonical_index<Slice, IndexType>) {
    return static_cast<IndexType>(s);
  } else {
    return static_cast<IndexType>(s.offset);
  }
}

/// Returns the step stride of a canonical slice specifier.
template <class IndexType, canonical_slice<IndexType> Slice>
LAYOUT_TILED_INLINE_FUNCTION constexpr auto stride_of(Slice s) noexcept -> IndexType {
  if constexpr (canonical_extent_slice<Slice, IndexType>) {
    return static_cast<IndexType>(s.stride);
  } else {
    return IndexType{1};
  }
}
#endif // defined(LAYOUT_TILED_HAS_SUBMDSPAN)

} // namespace layout_tiled::detail

#endif // INCLUDED_LAYOUT_TILED_DETAIL_COMMON
