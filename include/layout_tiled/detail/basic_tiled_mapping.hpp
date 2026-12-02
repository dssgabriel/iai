// include/layout_tiled/detail/basic_tiled_mapping.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
#define INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "../layout_tiled_strided.hpp"
#include "common.hpp"
#include "macros.hpp"

namespace layout_tiled::detail {

template <
  class LayoutPolicy,
  standard_order_layout OuterLayout,
  standard_order_layout InnerLayout,
  extents_specialization Extents,
  size_t... TileExtents>
class basic_tiled_mapping {
public:
  using extents_type = Extents;
  using index_type   = typename extents_type::index_type;
  using size_type    = typename extents_type::size_type;
  using rank_type    = typename extents_type::rank_type;
  using layout_type  = LayoutPolicy;

  using outer_layout_type = OuterLayout;
  using inner_layout_type = InnerLayout;

  static_assert(extents_type::rank() > 0, "layout_tiled::basic_tiled_mapping: number of extents must be positive");
  static_assert(
    extents_type::rank() == sizeof...(TileExtents),
    "layout_tiled::basic_tiled_mapping: number of tile extents must match extents rank"
  );
  static_assert(((TileExtents > 0) && ...), "layout_tiled::basic_tiled_mapping: all tile extents must be positive");
  static_assert(
    tile_size_is_representable<index_type, TileExtents...>(),
    "layout_tiled::basic_tiled_mapping: tile size must be representable as index_type"
  );

private:
  static constexpr auto required_span_size_is_representable(const extents_type& ext) noexcept -> bool {
    for (rank_type r = 0; r < extents_type::rank(); ++r) {
      if (ext.extent(r) == 0) {
        return true;
      }
    }
    index_type prod = 1;
    for (rank_type r = 0; r < extents_type::rank(); ++r) {
      bool overflowed = __builtin_mul_overflow(prod, ext.extent(r), &prod);
      if (overflowed) {
        return false;
      }
    }
    return true;
  }

  static_assert(
    extents_type::rank_dynamic() > 0 || required_span_size_is_representable(extents_type()),
    "layout_tiled::basic_tiled_mapping: product of static extents must be representable as index_type"
  );

  static constexpr auto tile_extents_are_multiples_of_extents(const extents_type& ext) noexcept -> bool {
    constexpr std::array<size_t, sizeof...(TileExtents)> tile_extents{TileExtents...};
    for (rank_type r = 0; r < extents_type::rank(); ++r) {
      if (0 != (static_cast<size_t>(ext.extent(r)) % tile_extents[r])) {
        return false;
      }
    }
    return true;
  }

  static_assert(
    extents_type::rank_dynamic() > 0 || tile_extents_are_multiples_of_extents(extents_type()),
    "layout_tiled::basic_tiled_mapping: all static extents must be multiples of their tile extents"
  );

public:
  LAYOUT_TILED_INLINE_FUNCTION
  constexpr basic_tiled_mapping() noexcept = default;

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr basic_tiled_mapping(const basic_tiled_mapping&) noexcept = default;
  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto operator=(const basic_tiled_mapping&) noexcept -> basic_tiled_mapping& = default;

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr basic_tiled_mapping(basic_tiled_mapping&&) noexcept = default;
  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto operator=(basic_tiled_mapping&&) noexcept -> basic_tiled_mapping& = default;

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr ~basic_tiled_mapping() noexcept = default;

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr explicit basic_tiled_mapping(const extents_type& exts) noexcept : extents_(exts) {
    assert(required_span_size_is_representable(exts));
    assert(tile_extents_are_multiples_of_extents(exts));
  }

  template <extents_specialization OtherExtents>
    requires std::constructible_from<extents_type, OtherExtents>
  explicit(!std::convertible_to<OtherExtents, extents_type>) LAYOUT_TILED_INLINE_FUNCTION
    constexpr basic_tiled_mapping(
      const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& other
    ) noexcept :
      extents_(other.extents()) {
    assert(required_span_size_is_representable(extents_));
    assert(tile_extents_are_multiples_of_extents(extents_));
  }

  /* --- REQUIRED MEMBERS --- */
  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto extents() const noexcept -> const extents_type& {
    return extents_;
  }

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto required_span_size() const noexcept -> index_type {
    for (rank_type i = 0; i < extents_type::rank(); ++i) {
      if (extents_.extent(i) == 0) {
        return 0;
      }
    }
    index_type res = 1;
    for (rank_type i = 0; i < extents_type::rank(); ++i) {
      res *= extents_.extent(i);
    }
    return res;
  }

  template <class... Idxs>
    requires (extents_type::rank() == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto operator()(Idxs... idxs) const noexcept -> index_type {
    return eval_offset_impl(std::make_index_sequence<extents_type::rank()>(), std::move(idxs)...);
  }

  template <extents_specialization OtherExtents>
    requires (extents_type::rank() == OtherExtents::rank())
  LAYOUT_TILED_INLINE_FUNCTION friend constexpr auto operator==(
    const basic_tiled_mapping& lhs,
    const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& rhs
  ) noexcept -> bool {
    return lhs.extents() == rhs.extents();
  }

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  template <class... SliceSpecifiers>
    requires (extents_type::rank() == sizeof...(SliceSpecifiers))
             && (canonical_slice<SliceSpecifiers, index_type> && ...)
  LAYOUT_TILED_INLINE_FUNCTION
    friend constexpr auto submdspan_mapping(const basic_tiled_mapping& src, SliceSpecifiers... slices) {
    return make_sub_tiled_mapping<TileExtents...>(src, slices...);
  }
#endif

  /// Mapping is always unique.
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_always_unique() noexcept -> bool {
    return true;
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_always_exhaustive() noexcept -> bool {
    return true;
  }

  /// Not always strided: stride is regular within tiles but changes at tile boundaries.
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_always_strided() noexcept -> bool {
    return false;
  }

  /// Always unique.
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_unique() noexcept -> bool {
    return true;
  }

  /// Always exhaustive.
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_exhaustive() noexcept -> bool {
    return true;
  }

  /// Not strided: stride changes at tile boundaries.
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto is_strided() noexcept -> bool {
    return false;
  }

  /// Stride is the forward (for layout_left) or reverse (for layout_right) product of tile extents.
  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto stride(rank_type r) const noexcept -> index_type {
    if constexpr (std::same_as<InnerLayout, std::layout_left>) {
      return fwd_prod_of_extents<index_type, TileExtents...>(static_cast<size_t>(r));
    } else {
      return rev_prod_of_extents<index_type, TileExtents...>(static_cast<size_t>(r));
    }
  }
  /* --- END REQUIRED MEMBERS --- */

  /* --- PUBLIC HELPER MEMBERS --- */
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto textents() noexcept -> std::array<index_type, sizeof...(TileExtents)> {
    return {static_cast<index_type>(TileExtents)...};
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto textent(rank_type i) noexcept -> index_type {
    return textents()[i];
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto tile_size() noexcept -> index_type {
    return static_cast<index_type>((index_type{1} * ... * static_cast<index_type>(TileExtents)));
  }

  LAYOUT_TILED_INLINE_FUNCTION
  constexpr auto ntiles_in_extent(rank_type ext) const noexcept -> index_type {
    const auto e = extents_.extent(ext);
    const auto t = textent(ext);
    return static_cast<index_type>((e / t) + index_type{(e % t) != 0});
  }
  /* --- END PUBLIC HELPER MEMBERS --- */

  /* --- HELPER MEMBERS --- */
  /// Finds the starting offset of the tile in which the indexed element is located.
  template <class... Idxs>
  LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto tile_offset_outer(Idxs... idxs) const noexcept -> index_type {
    constexpr rank_type rank = extents_type::rank();
    const std::array<index_type, rank> coords{
      static_cast<index_type>(static_cast<index_type>(idxs) / static_cast<index_type>(TileExtents))...
    };
    index_type offset = 0;
    index_type stride = 1;
    if constexpr (std::same_as<OuterLayout, std::layout_left>) {
      for (rank_type i = 0; i < rank; ++i) {
        offset = static_cast<index_type>(offset + coords[i] * stride);
        if (i + 1 < rank) {
          stride = static_cast<index_type>(stride * ntiles_in_extent(i));
        }
      }
    } else {
      for (rank_type i = rank; i > 0; --i) {
        offset = static_cast<index_type>(offset + coords[i - 1] * stride);
        if (i > 1) {
          stride = static_cast<index_type>(stride * ntiles_in_extent(i - 1));
        }
      }
    }
    return static_cast<index_type>(offset * tile_size());
  }

  /// Finds the offset of the indexed element within a tile.
  template <class... Idxs>
  LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto tile_offset_inner(Idxs... idxs) const noexcept -> index_type {
    constexpr rank_type rank = extents_type::rank();
    const std::array<index_type, rank> coords{
      static_cast<index_type>(static_cast<index_type>(idxs) % static_cast<index_type>(TileExtents))...
    };
    index_type offset = 0;
    index_type stride = 1;
    if constexpr (std::same_as<InnerLayout, std::layout_left>) {
      for (rank_type i = 0; i < rank; ++i) {
        offset = static_cast<index_type>(offset + coords[i] * stride);
        if (i + 1 < rank) {
          stride = static_cast<index_type>(stride * textent(i));
        }
      }
    } else {
      for (rank_type i = rank; i > 0; --i) {
        offset = static_cast<index_type>(offset + coords[i - 1] * stride);
        if (i > 1) {
          stride = static_cast<index_type>(stride * textent(i - 1));
        }
      }
    }
    return offset;
  }
  /* --- END HELPER MEMBERS --- */

private:
  template <size_t... Is, class... Idxs>
  LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto
  eval_offset_impl(std::index_sequence<Is...>, Idxs&&... idxs) const noexcept -> index_type {
    return eval_converted_offset(convert_and_check_idx<index_type>(extents_.extent(Is), std::forward<Idxs>(idxs))...);
  }

  template <class... Idxs>
  LAYOUT_TILED_IMPL_HOST_DEVICE constexpr auto eval_converted_offset(Idxs... idxs) const noexcept -> index_type {
    return static_cast<index_type>(tile_offset_outer(idxs...) + tile_offset_inner(idxs...));
  }

  [[no_unique_address]] extents_type extents_{};
};

} // namespace layout_tiled::detail

#endif // INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
