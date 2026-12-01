// include/layout_tiled/detail/basic_tiled_mapping.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
#define INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING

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

#include "common.hpp"
#include "macros.hpp"

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
#include "../layout_tiled_strided.hpp"
#endif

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

private:
  using uindex_type                 = std::make_unsigned_t<index_type>;
  using calc_uindex_type            = decltype(uindex_type{1} * 1u);
  static constexpr size_t rank_     = extents_type::rank();
  static constexpr bool outer_left_ = std::same_as<OuterLayout, std::layout_left>;
  static constexpr bool inner_left_ = std::same_as<InnerLayout, std::layout_left>;

public:
  static_assert(rank_ > 0, "layout_tiled::basic_tiled_mapping: number of extents must be positive");
  static_assert(
    rank_ == sizeof...(TileExtents),
    "layout_tiled::basic_tiled_mapping: number of tile extents must match extents rank"
  );
  static_assert(((TileExtents > 0) && ...), "layout_tiled::basic_tiled_mapping: all tile extents must be positive");
  static_assert(
    tile_size_is_representable<index_type, TileExtents...>(),
    "layout_tiled::basic_tiled_mapping: tile size must be representable as index_type"
  );

private:
  static constexpr std::array<index_type, rank_> textents_{static_cast<index_type>(TileExtents)...};
  static constexpr uindex_type tile_size_
    = static_cast<uindex_type>((uindex_type{1} * ... * static_cast<uindex_type>(TileExtents)));

  static consteval auto outer_dim(size_t k) noexcept -> size_t {
    return outer_left_ ? (rank_ - 1 - k) : k;
  }

  template <size_t Dim>
  static consteval auto inner_stride_of() noexcept -> uindex_type {
    if constexpr (inner_left_) {
      return static_cast<uindex_type>(fwd_prod_table_v<index_type, TileExtents...>[Dim]);
    } else {
      return static_cast<uindex_type>(rev_prod_table_v<index_type, TileExtents...>[Dim]);
    }
  }

  template <size_t K>
  static consteval auto outer_tile_prefix() noexcept -> uindex_type {
    constexpr std::array<size_t, rank_> tiles{TileExtents...};
    uindex_type prod = 1;
    for (size_t j = 1; j <= K; ++j) {
      prod = static_cast<uindex_type>(prod * static_cast<uindex_type>(tiles[outer_dim(j)]));
    }
    return prod;
  }

  static constexpr size_t fast_dim_ = outer_dim(rank_ - 1);
  static constexpr bool fast_dim_collapses_
    = static_cast<uindex_type>(static_cast<uindex_type>(TileExtents...[fast_dim_]) * inner_stride_of<fast_dim_>())
      == tile_size_;

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto required_span_size_is_representable(const extents_type& ext) noexcept -> bool {
    bool has_zero = false;
    for (rank_type r = 0; r < extents_type::rank(); ++r) {
      if constexpr (std::is_signed_v<index_type>) {
        if (ext.extent(r) < 0) {
          return false;
        }
      }
      if (ext.extent(r) == 0) {
        has_zero = true;
      }
    }
    if (has_zero) {
      return true;
    }
    constexpr auto max_index = static_cast<uindex_type>((std::numeric_limits<index_type>::max)());
    uindex_type prod         = 1;
    for (rank_type r = 0; r < extents_type::rank(); ++r) {
      const auto dim = static_cast<uindex_type>(ext.extent(r));
      if (dim > max_index / prod) {
        return false;
      }
      prod = static_cast<uindex_type>(prod * dim);
    }
    return true;
  }

  static_assert(
    extents_type::rank_dynamic() > 0 || required_span_size_is_representable(extents_type()),
    "layout_tiled::basic_tiled_mapping: product of static extents must be representable as index_type"
  );

  template <size_t... Is>
  static consteval auto static_extents_are_multiples(std::index_sequence<Is...>) noexcept -> bool {
    return (
      (extents_type::static_extent(Is) == std::dynamic_extent || TileExtents...[Is] == 1
       || (extents_type::static_extent(Is) % TileExtents...[Is]) == 0)
      && ...
    );
  }

  static_assert(
    static_extents_are_multiples(std::make_index_sequence<rank_>()),
    "layout_tiled::basic_tiled_mapping: all static extents must be multiples of their tile extents"
  );

  template <size_t... Is>
  LAYOUT_TILED_INLINE_FUNCTION static constexpr auto
  tile_extents_are_multiples_impl(const extents_type& ext, std::index_sequence<Is...>) noexcept -> bool {
    return (
      (TileExtents...[Is] == 1
       || (static_cast<uindex_type>(ext.extent(static_cast<rank_type>(Is)))
           % static_cast<uindex_type>(TileExtents...[Is]))
            == 0)
      && ...
    );
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto tile_extents_are_multiples_of_extents(const extents_type& ext) noexcept -> bool {
    return tile_extents_are_multiples_impl(ext, std::make_index_sequence<rank_>());
  }

  template <extents_specialization OtherExtents>
  LAYOUT_TILED_INLINE_FUNCTION static constexpr auto other_extents_in_range(const OtherExtents& ext) noexcept -> bool {
    for (typename OtherExtents::rank_type r = 0; r < OtherExtents::rank(); ++r) {
      if (!std::in_range<index_type>(ext.extent(r))) {
        return false;
      }
    }
    return true;
  }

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
  LAYOUT_TILED_INLINE_FUNCTION explicit(!std::convertible_to<OtherExtents, extents_type>) constexpr basic_tiled_mapping(
    const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& other
  ) noexcept :
      extents_(other.extents()) {
    assert(other_extents_in_range(other.extents()));
    assert(required_span_size_is_representable(extents_));
    assert(tile_extents_are_multiples_of_extents(extents_));
  }

  /* --- REQUIRED MEMBERS --- */
  [[nodiscard]] LAYOUT_TILED_INLINE_FUNCTION constexpr auto extents() const noexcept -> const extents_type& {
    return extents_;
  }

  [[nodiscard]] LAYOUT_TILED_INLINE_FUNCTION constexpr auto required_span_size() const noexcept -> index_type {
    return required_span_size_impl(std::make_index_sequence<rank_>());
  }

  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto operator()(Idxs... idxs) const noexcept -> index_type {
    return eval_offset(convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...));
  }

  template <extents_specialization OtherExtents>
    requires (rank_ == OtherExtents::rank())
  LAYOUT_TILED_INLINE_FUNCTION friend constexpr auto operator==(
    const basic_tiled_mapping& lhs,
    const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& rhs
  ) noexcept -> bool {
    return lhs.extents() == rhs.extents();
  }

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  template <class... SliceSpecifiers>
    requires (rank_ == sizeof...(SliceSpecifiers)) && (canonical_slice<SliceSpecifiers, index_type> && ...)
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
  [[nodiscard]] LAYOUT_TILED_INLINE_FUNCTION constexpr auto stride(rank_type r) const noexcept -> index_type {
    if constexpr (inner_left_) {
      return fwd_prod_of_extents<index_type, TileExtents...>(static_cast<size_t>(r));
    } else {
      return rev_prod_of_extents<index_type, TileExtents...>(static_cast<size_t>(r));
    }
  }
  /* --- END REQUIRED MEMBERS --- */

  /* --- PUBLIC HELPER MEMBERS --- */
  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto textents() noexcept -> std::array<index_type, sizeof...(TileExtents)> {
    return textents_;
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto textent(rank_type i) noexcept -> index_type {
    assert(static_cast<size_t>(i) < rank_);
    return textents_[static_cast<size_t>(i)];
  }

  LAYOUT_TILED_INLINE_FUNCTION
  static constexpr auto tile_size() noexcept -> index_type {
    return static_cast<index_type>(tile_size_);
  }

  [[nodiscard]] LAYOUT_TILED_INLINE_FUNCTION constexpr auto ntiles_in_extent(rank_type ext) const noexcept
    -> index_type {
    assert(static_cast<size_t>(ext) < rank_);
    const auto e = static_cast<uindex_type>(extents_.extent(ext));
    if constexpr (((TileExtents == TileExtents...[0]) && ...)) {
      if constexpr (TileExtents...[0] == 1) {
        return static_cast<index_type>(e);
      } else {
        return static_cast<index_type>(e / static_cast<uindex_type>(TileExtents...[0]));
      }
    } else {
      return static_cast<index_type>(e / static_cast<uindex_type>(textent(ext)));
    }
  }
  /* --- END PUBLIC HELPER MEMBERS --- */

  /* --- HELPER MEMBERS --- */
  /// Finds the starting offset of the tile in which the indexed element is located.
  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  [[nodiscard]] LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto tile_offset_outer(Idxs... idxs) const noexcept
    -> index_type {
    return static_cast<index_type>(
      eval_tile_offset_outer(convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...))
    );
  }

  /// Finds the offset of the indexed element within a tile.
  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  [[nodiscard]] LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto tile_offset_inner(Idxs... idxs) const noexcept
    -> index_type {
    return static_cast<index_type>(
      eval_tile_offset_inner(convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...))
    );
  }
  /* --- END HELPER MEMBERS --- */

private:
  struct divmod_result {
    uindex_type quot;
    uindex_type rem;
  };

  template <size_t... Is>
  [[nodiscard]] LAYOUT_TILED_INLINE_FUNCTION constexpr auto
  required_span_size_impl(std::index_sequence<Is...>) const noexcept -> index_type {
    return static_cast<index_type>(
      (calc_uindex_type{1} * ... * static_cast<calc_uindex_type>(extents_.extent(static_cast<rank_type>(Is))))
    );
  }

  template <size_t Dim>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION static constexpr auto divmod_coord(uindex_type coord) noexcept -> divmod_result {
    if constexpr (TileExtents...[Dim] == 1) {
      return {coord, uindex_type{0}};
    } else {
      constexpr auto t = static_cast<uindex_type>(TileExtents...[Dim]);
      const auto q     = static_cast<uindex_type>(coord / t);
      const auto r     = static_cast<uindex_type>(coord - static_cast<uindex_type>(q * t));
      return {q, r};
    }
  }

  template <size_t Dim>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION static constexpr auto scale_inner(uindex_type rem) noexcept -> uindex_type {
    if constexpr (TileExtents...[Dim] == 1) {
      return uindex_type{0};
    } else if constexpr (inner_stride_of<Dim>() == 1) {
      return rem;
    } else {
      return static_cast<uindex_type>(rem * inner_stride_of<Dim>());
    }
  }

  LAYOUT_TILED_FORCE_INLINE_FUNCTION static constexpr auto scale_by_t0(uindex_type value) noexcept -> uindex_type {
    constexpr auto t0 = static_cast<uindex_type>(TileExtents...[outer_dim(0)]);
    if constexpr (t0 == 1) {
      return value;
    } else {
      return static_cast<uindex_type>(value * t0);
    }
  }

  template <size_t K, bool IncludeInner>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr void
  horner_step(const std::array<uindex_type, rank_>& coords, uindex_type& acc, uindex_type& inner) const noexcept {
    constexpr size_t d       = outer_dim(K);
    constexpr uindex_type tp = outer_tile_prefix<K>();
    const auto dm            = divmod_coord<d>(coords[d]);
    const auto ext           = static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(d)));
    uindex_type q_scaled     = dm.quot;
    if constexpr (tp != 1) {
      q_scaled = static_cast<uindex_type>(dm.quot * tp);
    }
    acc = static_cast<uindex_type>(acc * ext + q_scaled);
    if constexpr (IncludeInner) {
      inner = static_cast<uindex_type>(inner + scale_inner<d>(dm.rem));
    }
  }

  template <bool IncludeInner, size_t... Ks>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr void eval_outer_inner_steps(
    const std::array<uindex_type, rank_>& coords,
    uindex_type& acc,
    uindex_type& inner,
    std::index_sequence<Ks...>
  ) const noexcept {
    (horner_step<Ks + 1, IncludeInner>(coords, acc, inner), ...);
  }

  [[nodiscard]] LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto
  eval_tile_offset_outer(const std::array<uindex_type, rank_>& coords) const noexcept -> uindex_type {
    constexpr size_t d0 = outer_dim(0);
    uindex_type acc     = divmod_coord<d0>(coords[d0]).quot;
    uindex_type unused  = 0;
    if constexpr (rank_ > 1) {
      eval_outer_inner_steps<false>(coords, acc, unused, std::make_index_sequence<rank_ - 1>());
    }
    return scale_by_t0(acc);
  }

  template <size_t... Is>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION static constexpr auto
  eval_tile_offset_inner_impl(const std::array<uindex_type, rank_>& coords, std::index_sequence<Is...>) noexcept
    -> uindex_type {
    return static_cast<uindex_type>((scale_inner<Is>(divmod_coord<Is>(coords[Is]).rem) + ...));
  }

  LAYOUT_TILED_FORCE_INLINE_FUNCTION static constexpr auto
  eval_tile_offset_inner(const std::array<uindex_type, rank_>& coords) noexcept -> uindex_type {
    return eval_tile_offset_inner_impl(coords, std::make_index_sequence<rank_>());
  }

  [[nodiscard]] LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto
  eval_offset(const std::array<uindex_type, rank_>& coords) const noexcept -> index_type {
    if constexpr (rank_ == 1) {
      return static_cast<index_type>(coords[0]);
    } else if constexpr (fast_dim_collapses_) {
      // When outer_stride[fast_dim_] == TileExtents[fast_dim_] * inner_stride[fast_dim_] (all ltr/rtl,
      // plus degenerate rtr<1,...,1,T> and ltl<T,1,...,1>), fast_dim_ collapses to a linear stride with
      // zero division/modulo on coords[fast_dim_] and zero extent divisions across all dimensions.
      constexpr size_t d0 = outer_dim(0);
      const auto dm0      = divmod_coord<d0>(coords[d0]);
      uindex_type acc     = dm0.quot;
      uindex_type inner   = scale_inner<d0>(dm0.rem);
      if constexpr (rank_ > 2) {
        eval_outer_inner_steps<true>(coords, acc, inner, std::make_index_sequence<rank_ - 2>());
      }
      constexpr uindex_type fast_prefix = outer_tile_prefix<rank_ - 2>();
      const auto fast_ext               = static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(fast_dim_)));
      uindex_type fast_scaled           = coords[fast_dim_];
      if constexpr (fast_prefix != 1) {
        fast_scaled = static_cast<uindex_type>(coords[fast_dim_] * fast_prefix);
      }
      const auto combined = static_cast<uindex_type>(acc * fast_ext + fast_scaled);
      return static_cast<index_type>(scale_by_t0(combined) + inner);
    } else {
      constexpr size_t d0 = outer_dim(0);
      const auto dm0      = divmod_coord<d0>(coords[d0]);
      uindex_type acc     = dm0.quot;
      uindex_type inner   = scale_inner<d0>(dm0.rem);
      eval_outer_inner_steps<true>(coords, acc, inner, std::make_index_sequence<rank_ - 1>());
      return static_cast<index_type>(scale_by_t0(acc) + inner);
    }
  }

  template <size_t... Is, class... Idxs>
  LAYOUT_TILED_FORCE_INLINE_FUNCTION constexpr auto
  convert_indices(std::index_sequence<Is...>, Idxs&&... idxs) const noexcept -> std::array<uindex_type, rank_> {
    return {static_cast<uindex_type>(
      convert_and_check_idx<index_type>(extents_.extent(static_cast<rank_type>(Is)), std::forward<Idxs>(idxs))
    )...};
  }

  [[no_unique_address]] extents_type extents_{};
};

} // namespace layout_tiled::detail

#endif // INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
