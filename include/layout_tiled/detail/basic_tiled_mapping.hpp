// include/layout_tiled/detail/basic_tiled_mapping.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
#define INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING

#include <array>
#include <bit>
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
  using calc_uindex_type            = decltype(uindex_type{1} * 1U);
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
  static constexpr std::array<uindex_type, rank_> tstrides_ = []() consteval -> std::array<uindex_type, rank_> {
    std::array<uindex_type, rank_> result{};
    for (size_t d = 0; d < rank_; ++d) {
      if constexpr (inner_left_) {
        result[d] = static_cast<uindex_type>(fwd_prod_table_v<index_type, TileExtents...>[d]);
      } else {
        result[d] = static_cast<uindex_type>(rev_prod_table_v<index_type, TileExtents...>[d]);
      }
    }
    return result;
  }();
  static constexpr uindex_type tile_size_
    = static_cast<uindex_type>((uindex_type{1} * ... * static_cast<uindex_type>(TileExtents)));

  IAI_HOST_DEVICE inline static constexpr auto outer_dim(size_t k) noexcept -> size_t {
    return outer_left_ ? (rank_ - 1 - k) : k;
  }

  IAI_HOST_DEVICE inline static constexpr auto outer_pos_of(size_t dim) noexcept -> size_t {
    return outer_left_ ? (rank_ - 1 - dim) : dim;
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
  static consteval auto outer_tile_full_prefix() noexcept -> uindex_type {
    constexpr std::array<size_t, rank_> tiles{TileExtents...};
    uindex_type prod = 1;
    for (size_t j = 0; j <= K; ++j) {
      prod = static_cast<uindex_type>(prod * static_cast<uindex_type>(tiles[outer_dim(j)]));
    }
    return prod;
  }

  static constexpr size_t fast_dim_ = outer_dim(rank_ - 1);
  static constexpr bool fast_dim_collapses_
    = static_cast<uindex_type>(static_cast<uindex_type>(TileExtents...[fast_dim_]) * inner_stride_of<fast_dim_>())
      == tile_size_;

  IAI_HOST_DEVICE inline static constexpr auto required_span_size_is_representable(const extents_type& ext) noexcept
    -> bool {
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
  IAI_HOST_DEVICE inline static constexpr auto
  tile_extents_are_multiples_impl(const extents_type& ext, std::index_sequence<Is...>) noexcept -> bool {
    return (
      (TileExtents...[Is] == 1
       || (static_cast<uindex_type>(ext.extent(static_cast<rank_type>(Is)))
           % static_cast<uindex_type>(TileExtents...[Is]))
            == 0)
      && ...
    );
  }

  IAI_HOST_DEVICE inline static constexpr auto tile_extents_are_multiples_of_extents(const extents_type& ext) noexcept
    -> bool {
    return tile_extents_are_multiples_impl(ext, std::make_index_sequence<rank_>());
  }

  template <extents_specialization OtherExtents>
  IAI_HOST_DEVICE inline static constexpr auto other_extents_in_range(const OtherExtents& ext) noexcept -> bool {
    for (typename OtherExtents::rank_type r = 0; r < OtherExtents::rank(); ++r) {
      if (!std::in_range<index_type>(ext.extent(r))) {
        return false;
      }
    }
    return true;
  }

public:
  IAI_HOST_DEVICE inline constexpr basic_tiled_mapping() noexcept = default;

  IAI_HOST_DEVICE inline constexpr basic_tiled_mapping(const basic_tiled_mapping&) noexcept = default;
  IAI_HOST_DEVICE inline constexpr auto operator=(const basic_tiled_mapping&) noexcept
    -> basic_tiled_mapping& = default;

  IAI_HOST_DEVICE inline constexpr basic_tiled_mapping(basic_tiled_mapping&&) noexcept                    = default;
  IAI_HOST_DEVICE inline constexpr auto operator=(basic_tiled_mapping&&) noexcept -> basic_tiled_mapping& = default;

  IAI_HOST_DEVICE inline constexpr ~basic_tiled_mapping() noexcept = default;

  IAI_HOST_DEVICE inline constexpr explicit basic_tiled_mapping(const extents_type& exts) noexcept : extents_(exts) {
    assert(required_span_size_is_representable(exts));
    assert(tile_extents_are_multiples_of_extents(exts));
  }

  template <extents_specialization OtherExtents>
    requires std::constructible_from<extents_type, OtherExtents>
  IAI_HOST_DEVICE inline explicit(!std::convertible_to<OtherExtents, extents_type>) constexpr basic_tiled_mapping(
    const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& other
  ) noexcept :
      extents_(other.extents()) {
    assert(other_extents_in_range(other.extents()));
    assert(required_span_size_is_representable(extents_));
    assert(tile_extents_are_multiples_of_extents(extents_));
  }

  /* --- REQUIRED MEMBERS --- */
  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto extents() const noexcept -> const extents_type& {
    return extents_;
  }

  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto required_span_size() const noexcept -> index_type {
    return required_span_size_impl(std::make_index_sequence<rank_>());
  }

  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  IAI_ALWAYS_INLINE constexpr auto operator()(Idxs... idxs) const noexcept -> index_type {
    return eval_offset(convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...));
  }

  template <extents_specialization OtherExtents>
    requires (rank_ == OtherExtents::rank())
  IAI_HOST_DEVICE inline friend constexpr auto operator==(
    const basic_tiled_mapping& lhs,
    const basic_tiled_mapping<LayoutPolicy, OuterLayout, InnerLayout, OtherExtents, TileExtents...>& rhs
  ) noexcept -> bool {
    return lhs.extents() == rhs.extents();
  }

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  template <class... SliceSpecifiers>
    requires (rank_ == sizeof...(SliceSpecifiers)) && (canonical_slice<SliceSpecifiers, index_type> && ...)
  IAI_HOST_DEVICE
    inline friend constexpr auto submdspan_mapping(const basic_tiled_mapping& src, SliceSpecifiers... slices) {
    return make_sub_tiled_mapping<TileExtents...>(src, slices...);
  }
#endif

  /// Mapping is always unique.
  IAI_HOST_DEVICE inline static constexpr auto is_always_unique() noexcept -> bool {
    return true;
  }

  IAI_HOST_DEVICE inline static constexpr auto is_always_exhaustive() noexcept -> bool {
    return true;
  }

  /// True when every valid extent instantiation of Extents is globally strided.
  IAI_HOST_DEVICE inline static constexpr auto is_always_strided() noexcept -> bool {
    return is_always_strided_impl(std::make_index_sequence<rank_>());
  }

  /// Always unique.
  IAI_HOST_DEVICE inline static constexpr auto is_unique() noexcept -> bool {
    return true;
  }

  /// Always exhaustive.
  IAI_HOST_DEVICE inline static constexpr auto is_exhaustive() noexcept -> bool {
    return true;
  }

  /// True when mapping(i...) == sum_r i_r * stride(r) over the entire domain.
  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_strided() const noexcept -> bool {
    for (rank_type r = 0; r < static_cast<rank_type>(rank_); ++r) {
      if (extents_.extent(r) == index_type{0}) {
        return true;
      }
    }
    constexpr std::array<size_t, rank_> tiles{TileExtents...};
    bool faster_all_single_tile = true;
    for (size_t k = rank_; k > 0; --k) {
      const size_t d         = outer_dim(k - 1);
      const auto ext         = static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(d)));
      const auto tile        = static_cast<uindex_type>(tiles[d]);
      const bool unit_tile   = (tile == uindex_type{1});
      const bool single_tile = (ext == tile);
      const bool boundary_strided
        = faster_all_single_tile && (static_cast<uindex_type>(tile * tstrides_[d]) == tile_size_);
      if (!unit_tile && !single_tile && !boundary_strided) {
        return false;
      }
      faster_all_single_tile = faster_all_single_tile && single_tile;
    }
    return true;
  }

  /// Global element stride along dimension r. Precondition: is_strided() && r < rank().
  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto stride(rank_type r) const noexcept -> index_type {
    assert(is_strided());
    assert(static_cast<size_t>(r) < rank_);
    for (rank_type d = 0; d < static_cast<rank_type>(rank_); ++d) {
      if (extents_.extent(d) == index_type{0}) {
        return index_type{0};
      }
    }
    const auto dim = static_cast<size_t>(r);
    if (textents_[dim] != index_type{1}) {
      return static_cast<index_type>(tstrides_[dim]);
    }
    return tile_grid_strides()[dim];
  }
  /* --- END REQUIRED MEMBERS --- */

  /* --- PUBLIC HELPER MEMBERS --- */
  struct tile_local_coords {
    std::array<index_type, rank_> tile{};
    std::array<index_type, rank_> local{};
  };

  IAI_HOST_DEVICE inline static constexpr auto textents() noexcept -> std::array<index_type, sizeof...(TileExtents)> {
    return textents_;
  }

  IAI_HOST_DEVICE inline static constexpr auto textent(rank_type i) noexcept -> index_type {
    assert(static_cast<size_t>(i) < rank_);
    return textents_[static_cast<size_t>(i)];
  }

  /// Intra-tile element stride along dimension r.
  [[nodiscard]] IAI_HOST_DEVICE inline static constexpr auto tstride(rank_type r) noexcept -> index_type {
    assert(static_cast<size_t>(r) < rank_);
    return static_cast<index_type>(tstrides_[static_cast<size_t>(r)]);
  }

  IAI_HOST_DEVICE inline static constexpr auto tile_size() noexcept -> index_type {
    return static_cast<index_type>(tile_size_);
  }

  /// True when the fastest outer dimension collapses to a single linear stride
  /// (tile_grid_stride<fast_dim()>() == textent(fast_dim()) * tstride(fast_dim())).
  IAI_HOST_DEVICE inline static constexpr auto has_linear_fast_dim() noexcept -> bool {
    return fast_dim_collapses_;
  }

  /// Fastest outer dimension in the tile grid.
  IAI_HOST_DEVICE inline static constexpr auto fast_dim() noexcept -> rank_type {
    return static_cast<rank_type>(fast_dim_);
  }

  /// True when crossing tile boundaries along Dim introduces zero address
  /// discontinuity relative to tstride(Dim) for every valid extent instantiation.
  template <size_t Dim>
    requires (Dim < rank_)
  IAI_HOST_DEVICE inline static constexpr auto is_axis_boundary_continuous() noexcept -> bool {
    constexpr std::array<size_t, rank_> tiles{TileExtents...};
    constexpr size_t k = outer_pos_of(Dim);
    for (size_t j = k + 1; j < rank_; ++j) {
      const size_t faster = outer_dim(j);
      if (extents_type::static_extent(faster) == std::dynamic_extent
          || extents_type::static_extent(faster) != tiles[faster]) {
        return false;
      }
    }
    return static_cast<uindex_type>(static_cast<uindex_type>(TileExtents...[Dim]) * tstrides_[Dim]) == tile_size_;
  }

  /// True when dimension Dim has a single global linear stride across every valid
  /// extent instantiation of Extents.
  template <size_t Dim>
    requires (Dim < rank_)
  IAI_HOST_DEVICE inline static constexpr auto is_axis_linear() noexcept -> bool {
    return TileExtents...[Dim] == 1
           || (extents_type::static_extent(Dim) != std::dynamic_extent && extents_type::static_extent(Dim) == TileExtents...[Dim])
           || is_axis_boundary_continuous<Dim>();
  }

  /// Per-dimension compile-time flags indicating whether each axis is globally linear.
  IAI_HOST_DEVICE inline static constexpr auto linear_axes() noexcept -> std::array<bool, rank_> {
    return linear_axes_impl(std::make_index_sequence<rank_>());
  }

  /// Number of tiles along each dimension, unrolled with compile-time tile extents.
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_extents() const noexcept -> std::array<index_type, rank_> {
    return tile_grid_extents_impl(std::make_index_sequence<rank_>());
  }

  /// Linear element stride between adjacent tiles along compile-time dimension Dim (division-free).
  template <size_t Dim>
    requires (Dim < rank_)
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_stride() const noexcept -> index_type {
    constexpr size_t k = outer_pos_of(Dim);
    return static_cast<index_type>(eval_tile_grid_stride_at<k>(std::make_index_sequence<rank_ - 1 - k>()));
  }

  /// Linear element strides between adjacent tiles along every dimension (division-free).
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_strides() const noexcept -> std::array<index_type, rank_> {
    return cast_uindex_array(eval_tile_grid_strides_u(), std::make_index_sequence<rank_>());
  }

  /// Linear base offset of the tile identified by tile coordinates (division-free).
  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_offset(Idxs... tile_idxs) const noexcept -> index_type {
    return static_cast<index_type>(
      eval_tile_grid_offset(convert_tile_indices(std::make_index_sequence<rank_>(), std::move(tile_idxs)...))
    );
  }

  /// Splits logical coordinates into tile coordinates and intra-tile local coordinates
  /// with a single divmod per dimension.
  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_and_local_coords(Idxs... idxs) const noexcept
    -> tile_local_coords {
    return eval_tile_and_local_coords(
      convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...),
      std::make_index_sequence<rank_>()
    );
  }

  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto ntiles_in_extent(rank_type ext) const noexcept -> index_type {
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
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_offset_outer(Idxs... idxs) const noexcept -> index_type {
    return static_cast<index_type>(
      eval_tile_offset_outer(convert_indices(std::make_index_sequence<rank_>(), std::move(idxs)...))
    );
  }

  /// Finds the offset of the indexed element within a tile.
  template <class... Idxs>
    requires (rank_ == sizeof...(Idxs)) && (index_convertible<Idxs, index_type> && ...)
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_offset_inner(Idxs... idxs) const noexcept -> index_type {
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
  [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto
  required_span_size_impl(std::index_sequence<Is...>) const noexcept -> index_type {
    return static_cast<index_type>(
      (calc_uindex_type{1} * ... * static_cast<calc_uindex_type>(extents_.extent(static_cast<rank_type>(Is))))
    );
  }

  template <size_t Dim>
  IAI_ALWAYS_INLINE static constexpr auto divmod_coord(uindex_type coord) noexcept -> divmod_result {
    if constexpr (TileExtents...[Dim] == 1) {
      return {coord, uindex_type{0}};
    } else if constexpr (std::has_single_bit(TileExtents...[Dim])) {
      constexpr auto shift = static_cast<unsigned>(std::countr_zero(TileExtents...[Dim]));
      constexpr auto mask  = static_cast<uindex_type>(TileExtents...[Dim] - 1);
      return {static_cast<uindex_type>(coord >> shift), static_cast<uindex_type>(coord & mask)};
    } else {
      constexpr auto t = static_cast<uindex_type>(TileExtents...[Dim]);
      const auto q     = static_cast<uindex_type>(coord / t);
      const auto r     = static_cast<uindex_type>(coord - static_cast<uindex_type>(q * t));
      return {q, r};
    }
  }

  template <size_t Dim>
  IAI_ALWAYS_INLINE static constexpr auto scale_inner(uindex_type rem) noexcept -> uindex_type {
    if constexpr (TileExtents...[Dim] == 1) {
      return uindex_type{0};
    } else if constexpr (inner_stride_of<Dim>() == 1) {
      return rem;
    } else {
      return static_cast<uindex_type>(rem * inner_stride_of<Dim>());
    }
  }

  template <size_t K>
  IAI_ALWAYS_INLINE static constexpr auto
  scale_tile_term(uindex_type tile_coord, const std::array<uindex_type, rank_>& strides) noexcept -> uindex_type {
    constexpr size_t d = outer_dim(K);
    if constexpr (K + 1 == rank_) {
      if constexpr (tile_size_ == 1) {
        return tile_coord;
      } else {
        return static_cast<uindex_type>(tile_coord * tile_size_);
      }
    } else {
      return static_cast<uindex_type>(tile_coord * strides[d]);
    }
  }

  template <size_t K>
  IAI_ALWAYS_INLINE static constexpr auto
  eval_coord_term(const std::array<uindex_type, rank_>& coords, const std::array<uindex_type, rank_>& strides) noexcept
    -> uindex_type {
    constexpr size_t d = outer_dim(K);
    if constexpr (fast_dim_collapses_ && K + 1 == rank_) {
      if constexpr (inner_stride_of<d>() == 1) {
        return coords[d];
      } else {
        return static_cast<uindex_type>(coords[d] * inner_stride_of<d>());
      }
    } else {
      const auto dm = divmod_coord<d>(coords[d]);
      return static_cast<uindex_type>(scale_tile_term<K>(dm.quot, strides) + scale_inner<d>(dm.rem));
    }
  }

  template <size_t... Ks>
  IAI_ALWAYS_INLINE static constexpr auto eval_offset_terms(
    const std::array<uindex_type, rank_>& coords,
    const std::array<uindex_type, rank_>& strides,
    std::index_sequence<Ks...>
  ) noexcept -> uindex_type {
    // Left-associative sum in outer order (slowest -> fastest) keeps outer
    // dimensions grouped so LICM hoists them cleanly out of inner loops.
    uindex_type total = 0;
    ((total = static_cast<uindex_type>(total + eval_coord_term<Ks>(coords, strides))), ...);
    return total;
  }

  template <size_t... Ks>
  IAI_ALWAYS_INLINE static constexpr auto eval_tile_offset_outer_terms(
    const std::array<uindex_type, rank_>& coords,
    const std::array<uindex_type, rank_>& strides,
    std::index_sequence<Ks...>
  ) noexcept -> uindex_type {
    uindex_type total = 0;
    ((total = static_cast<uindex_type>(
        total + scale_tile_term<Ks>(divmod_coord<outer_dim(Ks)>(coords[outer_dim(Ks)]).quot, strides)
      )),
     ...);
    return total;
  }

  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto
  eval_tile_offset_outer(const std::array<uindex_type, rank_>& coords) const noexcept -> uindex_type {
    const auto strides = eval_tile_grid_strides_u();
    return eval_tile_offset_outer_terms(coords, strides, std::make_index_sequence<rank_>());
  }

  template <size_t... Is>
  IAI_ALWAYS_INLINE static constexpr auto
  eval_tile_offset_inner_impl(const std::array<uindex_type, rank_>& coords, std::index_sequence<Is...>) noexcept
    -> uindex_type {
    return static_cast<uindex_type>((scale_inner<Is>(divmod_coord<Is>(coords[Is]).rem) + ...));
  }

  IAI_ALWAYS_INLINE static constexpr auto eval_tile_offset_inner(const std::array<uindex_type, rank_>& coords) noexcept
    -> uindex_type {
    return eval_tile_offset_inner_impl(coords, std::make_index_sequence<rank_>());
  }

  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto
  eval_offset(const std::array<uindex_type, rank_>& coords) const noexcept -> index_type {
    if constexpr (rank_ == 1) {
      return static_cast<index_type>(coords[0]);
    } else {
      const auto strides = eval_tile_grid_strides_u();
      return static_cast<index_type>(eval_offset_terms(coords, strides, std::make_index_sequence<rank_>()));
    }
  }

  template <size_t... Is>
  IAI_HOST_DEVICE inline static constexpr auto is_always_strided_impl(std::index_sequence<Is...>) noexcept -> bool {
    if constexpr (((extents_type::static_extent(Is) == 0) || ...)) {
      return true;
    } else {
      return (is_axis_linear<Is>() && ...);
    }
  }

  template <size_t... Is>
  IAI_HOST_DEVICE inline static constexpr auto linear_axes_impl(std::index_sequence<Is...>) noexcept
    -> std::array<bool, rank_> {
    return {is_axis_linear<Is>()...};
  }

  template <size_t... Is>
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_extents_impl(std::index_sequence<Is...>) const noexcept
    -> std::array<index_type, rank_> {
    return {static_cast<index_type>(
      divmod_coord<Is>(static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(Is)))).quot
    )...};
  }

  template <size_t K, size_t... Js>
  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto eval_tile_grid_stride_at(std::index_sequence<Js...>) const noexcept
    -> uindex_type {
    return static_cast<uindex_type>(
      (static_cast<calc_uindex_type>(outer_tile_full_prefix<K>()) * ...
       * static_cast<calc_uindex_type>(extents_.extent(static_cast<rank_type>(outer_dim(K + 1 + Js)))))
    );
  }

  template <size_t RevK>
  IAI_ALWAYS_INLINE constexpr void
  fill_tile_grid_stride_u_step(std::array<uindex_type, rank_>& result, uindex_type& suffix_ext) const noexcept {
    constexpr size_t k    = rank_ - 1 - RevK;
    constexpr size_t d    = outer_dim(k);
    constexpr auto prefix = outer_tile_full_prefix<k>();
    result[d]
      = static_cast<uindex_type>(static_cast<calc_uindex_type>(prefix) * static_cast<calc_uindex_type>(suffix_ext));
    if constexpr (k > 0) {
      suffix_ext = static_cast<uindex_type>(
        static_cast<calc_uindex_type>(suffix_ext)
        * static_cast<calc_uindex_type>(extents_.extent(static_cast<rank_type>(d)))
      );
    }
  }

  template <size_t... RevKs>
  IAI_ALWAYS_INLINE constexpr void fill_tile_grid_strides_u_impl(
    std::array<uindex_type, rank_>& result,
    uindex_type& suffix_ext,
    std::index_sequence<RevKs...>
  ) const noexcept {
    (fill_tile_grid_stride_u_step<RevKs>(result, suffix_ext), ...);
  }

  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto eval_tile_grid_strides_u() const noexcept
    -> std::array<uindex_type, rank_> {
    std::array<uindex_type, rank_> result{};
    uindex_type suffix_ext = 1;
    fill_tile_grid_strides_u_impl(result, suffix_ext, std::make_index_sequence<rank_>());
    return result;
  }

  template <size_t... Is>
  IAI_ALWAYS_INLINE static constexpr auto
  cast_uindex_array(const std::array<uindex_type, rank_>& values, std::index_sequence<Is...>) noexcept
    -> std::array<index_type, rank_> {
    return {static_cast<index_type>(values[Is])...};
  }

  template <size_t... Ks>
  IAI_ALWAYS_INLINE static constexpr auto eval_tile_grid_offset_terms(
    const std::array<uindex_type, rank_>& tile_coords,
    const std::array<uindex_type, rank_>& strides,
    std::index_sequence<Ks...>
  ) noexcept -> uindex_type {
    uindex_type total = 0;
    ((total = static_cast<uindex_type>(total + scale_tile_term<Ks>(tile_coords[outer_dim(Ks)], strides))), ...);
    return total;
  }

  [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto
  eval_tile_grid_offset(const std::array<uindex_type, rank_>& tile_coords) const noexcept -> uindex_type {
    const auto strides = eval_tile_grid_strides_u();
    return eval_tile_grid_offset_terms(tile_coords, strides, std::make_index_sequence<rank_>());
  }

  template <size_t... Is>
  IAI_ALWAYS_INLINE static constexpr auto
  eval_tile_and_local_coords(const std::array<uindex_type, rank_>& coords, std::index_sequence<Is...>) noexcept
    -> tile_local_coords {
    const std::array<divmod_result, rank_> dm{divmod_coord<Is>(coords[Is])...};
    return {
      .tile  = {static_cast<index_type>(dm[Is].quot)...},
      .local = {static_cast<index_type>(dm[Is].rem)...},
    };
  }

  template <size_t Dim, class From>
    requires index_convertible<From, index_type>
  IAI_ALWAYS_INLINE constexpr auto convert_tile_idx(From&& value) const noexcept -> uindex_type {
    if constexpr (std::integral<std::remove_cvref_t<From>>) {
      assert(
        "layout_tiled: out of bounds tile indexing"
        && is_idx_in_extent(
          static_cast<index_type>(
            divmod_coord<Dim>(static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(Dim)))).quot
          ),
          value
        )
      );
      return static_cast<uindex_type>(static_cast<index_type>(value));
    } else {
      const auto converted = static_cast<index_type>(std::forward<From>(value));
      assert(
        "layout_tiled: out of bounds tile indexing"
        && is_idx_in_extent(
          static_cast<index_type>(
            divmod_coord<Dim>(static_cast<uindex_type>(extents_.extent(static_cast<rank_type>(Dim)))).quot
          ),
          converted
        )
      );
      return static_cast<uindex_type>(converted);
    }
  }

  template <size_t... Is, class... Idxs>
  IAI_ALWAYS_INLINE constexpr auto convert_tile_indices(std::index_sequence<Is...>, Idxs&&... idxs) const noexcept
    -> std::array<uindex_type, rank_> {
    return {convert_tile_idx<Is>(std::forward<Idxs>(idxs))...};
  }

  template <size_t... Is, class... Idxs>
  IAI_ALWAYS_INLINE constexpr auto convert_indices(std::index_sequence<Is...>, Idxs&&... idxs) const noexcept
    -> std::array<uindex_type, rank_> {
    return {static_cast<uindex_type>(
      convert_and_check_idx<index_type>(extents_.extent(static_cast<rank_type>(Is)), std::forward<Idxs>(idxs))
    )...};
  }

  [[no_unique_address]] extents_type extents_{};
};

} // namespace layout_tiled::detail

#endif // INCLUDED_LAYOUT_TILED_DETAIL_BASIC_TILED_MAPPING
