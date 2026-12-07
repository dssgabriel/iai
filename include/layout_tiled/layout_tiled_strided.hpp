// include/layout_tiled/layout_tiled_strided.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_LAYOUT_TILED_STRIDED
#define INCLUDED_LAYOUT_TILED_LAYOUT_TILED_STRIDED

#include <array>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "detail/common.hpp"
#include "detail/macros.hpp"

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
namespace layout_tiled {

template <size_t... TileExtents>
class layout_tiled_strided;

namespace detail {

template <class Mapping>
concept tiled_mapping = requires(const Mapping& m, typename Mapping::rank_type r) {
  typename Mapping::extents_type;
  typename Mapping::index_type;
  typename Mapping::outer_layout_type;
  typename Mapping::inner_layout_type;
  requires standard_order_layout<typename Mapping::outer_layout_type>;
  requires standard_order_layout<typename Mapping::inner_layout_type>;
  { Mapping::textents() };
  { Mapping::tile_size() } -> std::same_as<typename Mapping::index_type>;
  { m.ntiles_in_extent(r) } -> std::same_as<typename Mapping::index_type>;
};

template <size_t... TileExtents>
consteval auto max_tile_extent() noexcept -> size_t {
  size_t max_tile = 0;
  for (const size_t t : std::array<size_t, sizeof...(TileExtents)>{TileExtents...}) {
    if (t > max_tile) {
      max_tile = t;
    }
  }
  return max_tile;
}

template <class IndexType, size_t... TileExtents>
consteval auto select_compact_tile_offset_type() noexcept {
  constexpr size_t max_tile = max_tile_extent<TileExtents...>();
  if constexpr (max_tile <= 256) {
    return std::uint8_t{};
  } else if constexpr (max_tile <= 65536 && sizeof(std::uint16_t) <= sizeof(IndexType)) {
    return std::uint16_t{};
  } else {
    return IndexType{};
  }
}

template <class IndexType, size_t... TileExtents>
using compact_tile_offset_t = decltype(select_compact_tile_offset_type<IndexType, TileExtents...>());

/// Internal canonicalized per-dimension parameters for `layout_tiled_strided`.
///
/// For dimension p with compile-time tile extent T_p:
///   dim_offset(u) = ((tile_offset + u * slice_stride) / T_p) * tile_jump + u * elem_step
///
/// Canonical invariant:
/// - Strided dimensions have tile_jump == 0, tile_offset == 0, slice_stride == 1,
///   and elem_step == exact linear stride (0 when extent <= 1 or mapping is empty).
/// - Non-strided dimensions have extent >= 3, tile_jump > 0, 0 <= tile_offset < T_p,
///   and 1 <= slice_stride < T_p, with both wrapping and non-wrapping steps occurring.
template <class IndexType, class OffsetType>
struct canonical_dim_params {
  OffsetType tile_offset{0};
  OffsetType slice_stride{1};
  IndexType tile_jump{0};
  IndexType elem_step{0};
};

template <class IndexType>
struct raw_dim_input {
  size_t raw_offset{0};
  size_t raw_stride{1};
  IndexType tile_jump{0};
  IndexType elem_step{0};
};

template <size_t TileExtent, class IndexType, class OffsetType>
IAI_HOST_DEVICE inline constexpr auto canonicalize_dim(IndexType ext, const raw_dim_input<IndexType>& input) noexcept
  -> canonical_dim_params<IndexType, OffsetType> {
  if (ext <= IndexType{1}) {
    return canonical_dim_params<IndexType, OffsetType>{};
  }
  if constexpr (TileExtent == 1) {
    const auto total_step
      = static_cast<IndexType>(static_cast<IndexType>(input.raw_stride) * input.tile_jump + input.elem_step);
    return canonical_dim_params<IndexType, OffsetType>{
      .tile_offset  = OffsetType{0},
      .slice_stride = OffsetType{1},
      .tile_jump    = IndexType{0},
      .elem_step    = total_step,
    };
  } else {
    const size_t r          = input.raw_offset % TileExtent;
    const size_t full_tiles = input.raw_stride / TileExtent;
    const size_t s          = input.raw_stride % TileExtent;
    const auto reduced_step
      = static_cast<IndexType>(static_cast<IndexType>(full_tiles) * input.tile_jump + input.elem_step);

    if (input.tile_jump == IndexType{0} || s == 0) {
      return canonical_dim_params<IndexType, OffsetType>{
        .tile_offset  = OffsetType{0},
        .slice_stride = OffsetType{1},
        .tile_jump    = IndexType{0},
        .elem_step    = reduced_step,
      };
    }

    const auto steps = static_cast<size_t>(ext - IndexType{1});

    // Extent 2 is always strided with stride dim_offset(1).
    if (steps == 1) {
      const auto wraps = static_cast<IndexType>((r + s) / TileExtent);
      return canonical_dim_params<IndexType, OffsetType>{
        .tile_offset  = OffsetType{0},
        .slice_stride = OffsetType{1},
        .tile_jump    = IndexType{0},
        .elem_step    = static_cast<IndexType>(wraps * input.tile_jump + reduced_step),
      };
    }

    // Never crosses a tile boundary: stays inside tile 0 for all u in [0, ext).
    if (steps <= (TileExtent - 1 - r) / s) {
      return canonical_dim_params<IndexType, OffsetType>{
        .tile_offset  = OffsetType{0},
        .slice_stride = OffsetType{1},
        .tile_jump    = IndexType{0},
        .elem_step    = reduced_step,
      };
    }

    // Crosses a tile boundary on EVERY step: tile_idx(u) == u for all u in [0, ext).
    if (steps <= r / (TileExtent - s)) {
      return canonical_dim_params<IndexType, OffsetType>{
        .tile_offset  = OffsetType{0},
        .slice_stride = OffsetType{1},
        .tile_jump    = IndexType{0},
        .elem_step    = static_cast<IndexType>(input.tile_jump + reduced_step),
      };
    }

    return canonical_dim_params<IndexType, OffsetType>{
      .tile_offset  = static_cast<OffsetType>(r),
      .slice_stride = static_cast<OffsetType>(s),
      .tile_jump    = input.tile_jump,
      .elem_step    = reduced_step,
    };
  }
}

template <class DstExtents>
IAI_HOST_DEVICE inline constexpr auto extents_empty(const DstExtents& exts) noexcept -> bool {
  for (typename DstExtents::rank_type r = 0; r < DstExtents::rank(); ++r) {
    if (exts.extent(r) == 0) {
      return true;
    }
  }
  return false;
}

template <extents_specialization Extents>
consteval auto static_extents_empty() noexcept -> bool {
  for (typename Extents::rank_type r = 0; r < Extents::rank(); ++r) {
    if (Extents::static_extent(r) == 0) {
      return true;
    }
  }
  return false;
}

template <extents_specialization Extents>
consteval auto static_extents_unit() noexcept -> bool {
  for (typename Extents::rank_type r = 0; r < Extents::rank(); ++r) {
    if (Extents::static_extent(r) != 1) {
      return false;
    }
  }
  return true;
}

template <class IndexType, canonical_slice<IndexType>... Slices>
consteval auto kept_dim_count() noexcept -> size_t {
  return (size_t{0} + ... + (canonical_index<Slices, IndexType> ? size_t{0} : size_t{1}));
}

template <class IndexType, canonical_slice<IndexType>... Slices>
consteval auto kept_dim_indices() noexcept -> std::array<size_t, kept_dim_count<IndexType, Slices...>()> {
  constexpr std::array<bool, sizeof...(Slices)> is_kept{!canonical_index<Slices, IndexType>...};
  std::array<size_t, kept_dim_count<IndexType, Slices...>()> result{};
  size_t dst_dim = 0;
  for (size_t src_dim = 0; src_dim < sizeof...(Slices); ++src_dim) {
    if (is_kept[src_dim]) {
      result[dst_dim++] = src_dim;
    }
  }
  return result;
}

template <size_t TileExtent, class IndexType, class Slice>
consteval auto slice_is_statically_tile_aligned_strided() noexcept -> bool {
  if constexpr (TileExtent == 1) {
    return true;
  } else if constexpr (canonical_extent_slice<Slice, IndexType>) {
    using stride_t = typename Slice::stride_type;
    if constexpr (canonical_constant_wrapper<stride_t, IndexType>) {
      return (static_cast<size_t>(stride_t::value) % TileExtent) == 0;
    } else {
      return false;
    }
  } else {
    return false;
  }
}

template <class BaseMapping, size_t SrcDim>
consteval auto base_dim_is_statically_contiguous_across_tiles() noexcept -> bool {
  if constexpr (!tiled_mapping<BaseMapping>) {
    return false;
  } else {
    constexpr size_t rank = BaseMapping::extents_type::rank();
    if constexpr (rank == 1) {
      return true;
    } else if constexpr (std::same_as<typename BaseMapping::outer_layout_type, std::layout_left>
                         && std::same_as<typename BaseMapping::inner_layout_type, std::layout_right>) {
      return SrcDim == 0;
    } else if constexpr (std::same_as<typename BaseMapping::outer_layout_type, std::layout_right>
                         && std::same_as<typename BaseMapping::inner_layout_type, std::layout_left>) {
      return SrcDim + 1 == rank;
    } else {
      return false;
    }
  }
}

template <class SrcMapping, class DstExtents, auto KeptDims, auto SrcTiles, class... Slices, size_t... Is>
consteval auto result_is_statically_strided_impl(std::index_sequence<Is...>) noexcept -> bool {
  using index_type = typename SrcMapping::index_type;
  return (
    (DstExtents::static_extent(Is) == 1
     || slice_is_statically_tile_aligned_strided<SrcTiles[KeptDims[Is]], index_type, Slices...[KeptDims[Is]]>()
     || base_dim_is_statically_contiguous_across_tiles<SrcMapping, KeptDims[Is]>())
    && ...
  );
}

template <class SrcMapping, class DstExtents, auto KeptDims, auto SrcTiles, class... Slices>
consteval auto result_is_statically_strided() noexcept -> bool {
  return result_is_statically_strided_impl<SrcMapping, DstExtents, KeptDims, SrcTiles, Slices...>(
    std::make_index_sequence<KeptDims.size()>()
  );
}

template <class IndexType, size_t Rank>
struct raw_tiled_params {
  std::array<IndexType, Rank> tile_offsets{};
  std::array<IndexType, Rank> slice_strides{};
  std::array<IndexType, Rank> tile_jumps{};
  std::array<IndexType, Rank> elem_steps{};
};

template <size_t... TileExtents, tiled_mapping Mapping>
IAI_HOST_DEVICE inline constexpr auto compute_base_raw_params(const Mapping& src) noexcept
  -> raw_tiled_params<typename Mapping::index_type, Mapping::extents_type::rank()> {
  using index_type      = typename Mapping::index_type;
  using rank_type       = typename Mapping::rank_type;
  constexpr size_t rank = Mapping::extents_type::rank();

  raw_tiled_params<index_type, rank> params{};
  params.slice_strides.fill(index_type{1});

  if (extents_empty(src.extents())) {
    return params;
  }

  constexpr auto inner_strides = []() consteval -> std::array<index_type, rank> {
    constexpr std::array<size_t, rank> tile_extents{TileExtents...};
    std::array<index_type, rank> result{};
    index_type stride = 1;
    if constexpr (std::same_as<typename Mapping::inner_layout_type, std::layout_left>) {
      for (size_t r = 0; r < rank; ++r) {
        result[r] = stride;
        if (r + 1 < rank) {
          stride = static_cast<index_type>(stride * static_cast<index_type>(tile_extents[r]));
        }
      }
    } else {
      for (size_t r = rank; r > 0; --r) {
        result[r - 1] = stride;
        if (r > 1) {
          stride = static_cast<index_type>(stride * static_cast<index_type>(tile_extents[r - 1]));
        }
      }
    }
    return result;
  }();

  constexpr std::array<size_t, rank> tile_extents{TileExtents...};
  if constexpr (std::same_as<typename Mapping::outer_layout_type, std::layout_left>) {
    constexpr auto suffix_tiles = []() consteval -> std::array<index_type, rank> {
      constexpr std::array<size_t, rank> ts{TileExtents...};
      std::array<index_type, rank> res{};
      index_type prod = 1;
      for (size_t r = rank; r > 0; --r) {
        prod       = static_cast<index_type>(prod * static_cast<index_type>(ts[r - 1]));
        res[r - 1] = prod;
      }
      return res;
    }();
    index_type prefix_ext = 1;
    for (size_t r = 0; r < rank; ++r) {
      const auto inner     = inner_strides[r];
      const auto outer     = static_cast<index_type>(prefix_ext * suffix_tiles[r]);
      params.elem_steps[r] = inner;
      params.tile_jumps[r] = static_cast<index_type>(outer - static_cast<index_type>(tile_extents[r]) * inner);
      if (r + 1 < rank) {
        prefix_ext = static_cast<index_type>(prefix_ext * src.extents().extent(static_cast<rank_type>(r)));
      }
    }
  } else {
    constexpr auto prefix_tiles = []() consteval -> std::array<index_type, rank> {
      constexpr std::array<size_t, rank> ts{TileExtents...};
      std::array<index_type, rank> res{};
      index_type prod = 1;
      for (size_t r = 0; r < rank; ++r) {
        prod   = static_cast<index_type>(prod * static_cast<index_type>(ts[r]));
        res[r] = prod;
      }
      return res;
    }();
    index_type suffix_ext = 1;
    for (size_t r = rank; r > 0; --r) {
      const auto inner         = inner_strides[r - 1];
      const auto outer         = static_cast<index_type>(suffix_ext * prefix_tiles[r - 1]);
      params.elem_steps[r - 1] = inner;
      params.tile_jumps[r - 1] = static_cast<index_type>(outer - static_cast<index_type>(tile_extents[r - 1]) * inner);
      if (r > 1) {
        suffix_ext = static_cast<index_type>(suffix_ext * src.extents().extent(static_cast<rank_type>(r - 1)));
      }
    }
  }

  return params;
}

template <class IndexType, class OffsetType, size_t Rank>
struct compact_tiled_params {
  std::array<IndexType, Rank> tile_jumps{};
  std::array<IndexType, Rank> elem_steps{};
  std::array<OffsetType, Rank> tile_offsets{};
  std::array<OffsetType, Rank> slice_strides{};
};

template <
  size_t P,
  size_t SrcDim,
  size_t TileExtent,
  class IndexType,
  class OffsetType,
  size_t SrcRank,
  class DstExtents,
  class Slice>
IAI_HOST_DEVICE inline constexpr auto compute_canonical_sub_dim(
  const DstExtents& dst_ext,
  const raw_tiled_params<IndexType, SrcRank>& src_params,
  Slice slice
) noexcept -> canonical_dim_params<IndexType, OffsetType> {
  const auto ext = dst_ext.extent(static_cast<typename DstExtents::rank_type>(P));
  if (ext <= IndexType{1}) {
    return canonical_dim_params<IndexType, OffsetType>{};
  }
  const auto first = static_cast<size_t>(first_of<IndexType>(slice));
  const auto step  = static_cast<size_t>(stride_of<IndexType>(slice));
  const raw_dim_input<IndexType> input{
    .raw_offset = static_cast<size_t>(src_params.tile_offsets[SrcDim])
                  + first * static_cast<size_t>(src_params.slice_strides[SrcDim]),
    .raw_stride = static_cast<size_t>(src_params.slice_strides[SrcDim]) * step,
    .tile_jump  = src_params.tile_jumps[SrcDim],
    .elem_step  = static_cast<IndexType>(src_params.elem_steps[SrcDim] * static_cast<IndexType>(step)),
  };
  return canonicalize_dim<TileExtent, IndexType, OffsetType>(ext, input);
}

template <
  size_t P,
  size_t SrcDim,
  size_t TileExtent,
  class IndexType,
  class OffsetType,
  size_t SrcRank,
  size_t SubRank,
  class DstExtents,
  class Slice>
IAI_HOST_DEVICE inline constexpr void assign_sub_dim(
  const DstExtents& dst_ext,
  const raw_tiled_params<IndexType, SrcRank>& src_params,
  Slice slice,
  compact_tiled_params<IndexType, OffsetType, SubRank>& dst
) noexcept {
  const auto canon
    = compute_canonical_sub_dim<P, SrcDim, TileExtent, IndexType, OffsetType>(dst_ext, src_params, slice);
  dst.tile_offsets[P]  = canon.tile_offset;
  dst.slice_strides[P] = canon.slice_stride;
  dst.tile_jumps[P]    = canon.tile_jump;
  dst.elem_steps[P]    = canon.elem_step;
}

template <auto KeptDims, auto SrcTiles, class SrcMapping, class DstExtents, class... Slices, size_t... Is>
IAI_HOST_DEVICE inline constexpr auto build_sub_mapping_impl(
  const DstExtents& dst_ext,
  size_t base_offset,
  bool is_empty,
  const raw_tiled_params<typename SrcMapping::index_type, SrcMapping::extents_type::rank()>& src_params,
  std::index_sequence<Is...>,
  Slices... slices
) {
  using index_type = typename SrcMapping::index_type;

  // Fast path 3: all kept dimensions are statically guaranteed strided -> return std::layout_stride.
  if constexpr (result_is_statically_strided<SrcMapping, DstExtents, KeptDims, SrcTiles, Slices...>()) {
    using stride_mapping_t = std::layout_stride::mapping<DstExtents>;
    std::array<index_type, sizeof...(Is)> strides{};
    if (!is_empty) {
      strides = std::array<index_type, sizeof...(Is)>{
        compute_canonical_sub_dim<Is, KeptDims[Is], SrcTiles[KeptDims[Is]], index_type, index_type>(
          dst_ext,
          src_params,
          slices...[KeptDims[Is]]
        )
          .elem_step...
      };
    }
    return std::submdspan_mapping_result<stride_mapping_t>{stride_mapping_t(dst_ext, strides), base_offset};
  } else {
    using sub_layout_t  = layout_tiled_strided<SrcTiles[KeptDims[Is]]...>;
    using sub_mapping_t = typename sub_layout_t::template mapping<DstExtents>;
    using offset_t      = compact_tile_offset_t<index_type, SrcTiles[KeptDims[Is]]...>;

    compact_tiled_params<index_type, offset_t, sizeof...(Is)> dst{};
    dst.slice_strides.fill(offset_t{1});

    if (!is_empty) {
      (assign_sub_dim<Is, KeptDims[Is], SrcTiles[KeptDims[Is]], index_type, offset_t>(
         dst_ext,
         src_params,
         slices...[KeptDims[Is]],
         dst
       ),
       ...);
    }

    return std::submdspan_mapping_result<sub_mapping_t>{sub_mapping_t(dst_ext, dst), base_offset};
  }
}

template <size_t... TileExtents, class Mapping>
IAI_HOST_DEVICE inline constexpr auto extract_raw_params(const Mapping& src) noexcept
  -> raw_tiled_params<typename Mapping::index_type, Mapping::extents_type::rank()> {
  if constexpr (tiled_mapping<Mapping>) {
    return compute_base_raw_params<TileExtents...>(src);
  } else {
    return src.to_raw_params();
  }
}

template <size_t... SrcTileExtents, class SrcMapping, canonical_slice<typename SrcMapping::index_type>... Slices>
  requires (sizeof...(Slices) == SrcMapping::extents_type::rank())
IAI_HOST_DEVICE inline constexpr auto make_sub_mapping_impl(const SrcMapping& src, Slices... slices) {
  using index_type = typename SrcMapping::index_type;

  // Fast path 1: slicing with all full_extent returns the source mapping unchanged.
  if constexpr ((std::same_as<Slices, std::full_extent_t> && ...)) {
    return std::submdspan_mapping_result<SrcMapping>{src, size_t{0}};
  } else {
    auto dst_ext        = std::subextents(src.extents(), slices...);
    using dst_extents_t = decltype(dst_ext);
    const bool is_empty = extents_empty(dst_ext);
    const auto base_offset
      = static_cast<size_t>(is_empty ? src.required_span_size() : src(first_of<index_type>(slices)...));

    // Fast path 2: rank-0 scalar or statically empty slice returns a zero-state layout_right mapping.
    if constexpr (dst_extents_t::rank() == 0 || static_extents_empty<dst_extents_t>()) {
      using right_mapping_t = std::layout_right::mapping<dst_extents_t>;
      return std::submdspan_mapping_result<right_mapping_t>{right_mapping_t{dst_ext}, base_offset};
    } else {
      constexpr auto kept_dims = kept_dim_indices<index_type, Slices...>();
      constexpr std::array<size_t, sizeof...(SrcTileExtents)> src_tiles{SrcTileExtents...};
      const auto src_params = extract_raw_params<SrcTileExtents...>(src);
      return build_sub_mapping_impl<kept_dims, src_tiles, SrcMapping>(
        dst_ext,
        base_offset,
        is_empty,
        src_params,
        std::make_index_sequence<kept_dims.size()>(),
        slices...
      );
    }
  }
}

template <size_t... TileExtents, tiled_mapping Mapping, canonical_slice<typename Mapping::index_type>... Slices>
  requires (sizeof...(Slices) == Mapping::extents_type::rank())
IAI_HOST_DEVICE inline constexpr auto make_sub_tiled_mapping(const Mapping& src, Slices... slices) {
  return make_sub_mapping_impl<TileExtents...>(src, slices...);
}

} // namespace detail

/// Flat, non-nesting strided tiled layout policy returned by `submdspan_mapping`
/// for non-trivially sliced views of tiled layouts (`layout_ltl`, `layout_ltr`, `layout_rtl`, `layout_rtr`).
///
/// Exploits additive separability of tiled mappings across dimensions:
///   m(u_0, ..., u_{S-1}) = sum_p ( ((r_p + u_p * s_p) / T_p) * J_p + u_p * E_p )
/// where J_p = O_p - T_p * I_p and E_p = s_p * I_p (canonicalized so strided
/// dimensions have J_p == 0 and E_p == stride_p). Collapsed dimensions vanish
/// and repeated `submdspan` calls stay flat.
template <size_t... TileExtents>
class layout_tiled_strided {
public:
  template <detail::extents_specialization Extents>
  class mapping {
    static constexpr size_t rank_ = Extents::rank();
    using tile_offset_type        = detail::compact_tile_offset_t<typename Extents::index_type, TileExtents...>;

    static_assert(rank_ > 0, "layout_tiled::layout_tiled_strided::mapping: number of extents must be positive");
    static_assert(
      rank_ == sizeof...(TileExtents),
      "layout_tiled::layout_tiled_strided::mapping: number of tile extents must match extents rank"
    );
    static_assert(
      ((TileExtents > 0) && ...),
      "layout_tiled::layout_tiled_strided::mapping: all tile extents must be positive"
    );
    static_assert(
      detail::tile_size_is_representable<typename Extents::index_type, TileExtents...>(),
      "layout_tiled::layout_tiled_strided::mapping: tile size must be representable as index_type"
    );

    static constexpr auto default_span_size_is_representable(const Extents& ext) noexcept -> bool {
      if (detail::extents_empty(ext)) {
        return true;
      }
      constexpr auto max_index = static_cast<size_t>((std::numeric_limits<typename Extents::index_type>::max)());
      constexpr std::array<size_t, rank_> tiles{TileExtents...};
      size_t product = 1;
      for (size_t r = 0; r < rank_; ++r) {
        const auto dim_ext  = static_cast<size_t>(ext.extent(static_cast<typename Extents::rank_type>(r)));
        const size_t t      = tiles[r];
        const size_t ntiles = (dim_ext / t) + static_cast<size_t>((dim_ext % t) != 0);
        if (ntiles > max_index / t) {
          return false;
        }
        const size_t padded = ntiles * t;
        if (padded > max_index / product) {
          return false;
        }
        product *= padded;
      }
      return true;
    }

    static_assert(
      Extents::rank_dynamic() > 0 || default_span_size_is_representable(Extents()),
      "layout_tiled::layout_tiled_strided::mapping: product of static extents must be representable as index_type"
    );

  public:
    using extents_type = Extents;
    using index_type   = typename extents_type::index_type;
    using size_type    = typename extents_type::size_type;
    using rank_type    = typename extents_type::rank_type;
    using layout_type  = layout_tiled_strided<TileExtents...>;

    IAI_HOST_DEVICE inline constexpr mapping() noexcept {
      slice_strides_.fill(tile_offset_type{1});
      if (empty()) {
        return;
      }
      init_default_dims(std::make_index_sequence<rank_>());
    }

    IAI_HOST_DEVICE inline constexpr mapping(const mapping&) noexcept                    = default;
    IAI_HOST_DEVICE inline constexpr auto operator=(const mapping&) noexcept -> mapping& = default;
    IAI_HOST_DEVICE inline constexpr mapping(mapping&&) noexcept                         = default;
    IAI_HOST_DEVICE inline constexpr auto operator=(mapping&&) noexcept -> mapping&      = default;
    IAI_HOST_DEVICE inline constexpr ~mapping() noexcept                                 = default;

    template <detail::extents_specialization OtherExtents>
      requires std::constructible_from<extents_type, OtherExtents>
    explicit(!std::convertible_to<OtherExtents, extents_type>) IAI_HOST_DEVICE inline constexpr mapping(
      const layout_tiled_strided<TileExtents...>::template mapping<OtherExtents>& other
    ) noexcept :
        extents_(other.extents()) {
      slice_strides_.fill(tile_offset_type{1});
      assert(std::in_range<index_type>(other.required_span_size()));
      if (empty()) {
        return;
      }
      const auto raw = detail::extract_raw_params<TileExtents...>(other);
      for (size_t r = 0; r < rank_; ++r) {
        assert(std::in_range<tile_offset_type>(raw.tile_offsets[r]));
        assert(std::in_range<tile_offset_type>(raw.slice_strides[r]));
        assert(std::in_range<index_type>(raw.tile_jumps[r]));
        assert(std::in_range<index_type>(raw.elem_steps[r]));
        tile_offsets_[r]  = static_cast<tile_offset_type>(raw.tile_offsets[r]);
        slice_strides_[r] = static_cast<tile_offset_type>(raw.slice_strides[r]);
        tile_jumps_[r]    = static_cast<index_type>(raw.tile_jumps[r]);
        elem_steps_[r]    = static_cast<index_type>(raw.elem_steps[r]);
      }
    }

    /// Converting constructor from any base tiled mapping (`layout_ltl`, `layout_ltr`, `layout_rtl`, `layout_rtr`)
    /// sharing the same compile-time `TileExtents...`.
    template <detail::tiled_mapping OtherMapping>
      requires (OtherMapping::extents_type::rank() == rank_)
               && (OtherMapping::textents() == std::array<typename OtherMapping::index_type, rank_>{static_cast<typename OtherMapping::index_type>(TileExtents)...})
               && std::constructible_from<extents_type, typename OtherMapping::extents_type>
    explicit(!std::convertible_to<typename OtherMapping::extents_type, extents_type>) IAI_HOST_DEVICE
      inline constexpr mapping(const OtherMapping& other) noexcept :
        extents_(other.extents()) {
      slice_strides_.fill(tile_offset_type{1});
      assert(std::in_range<index_type>(other.required_span_size()));
      if (empty()) {
        return;
      }
      const auto raw = detail::compute_base_raw_params<TileExtents...>(other);
      init_from_raw(raw, std::make_index_sequence<rank_>());
    }

    /* --- REQUIRED LAYOUT MAPPING MEMBERS --- */
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto extents() const noexcept -> const extents_type& {
      return extents_;
    }

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto required_span_size() const noexcept -> index_type {
      if (empty()) {
        return index_type{0};
      }
      return static_cast<index_type>(max_offset_impl(std::make_index_sequence<rank_>()) + index_type{1});
    }

    template <class... SubIdxs>
      requires (rank_ == sizeof...(SubIdxs)) && (detail::index_convertible<SubIdxs, index_type> && ...)
    IAI_ALWAYS_INLINE constexpr auto operator()(SubIdxs... sub_idxs) const noexcept -> index_type {
      return eval_offset_impl(std::make_index_sequence<rank_>(), std::move(sub_idxs)...);
    }

    IAI_HOST_DEVICE inline static constexpr auto is_always_unique() noexcept -> bool {
      return true;
    }

    IAI_HOST_DEVICE inline static constexpr auto is_always_exhaustive() noexcept -> bool {
      return detail::static_extents_empty<extents_type>() || detail::static_extents_unit<extents_type>();
    }

    IAI_HOST_DEVICE inline static constexpr auto is_always_strided() noexcept -> bool {
      return detail::static_extents_empty<extents_type>() || detail::static_extents_unit<extents_type>()
             || ((TileExtents == 1) && ...);
    }

    IAI_HOST_DEVICE inline static constexpr auto is_unique() noexcept -> bool {
      return true;
    }

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_exhaustive() const noexcept -> bool {
      if (empty()) {
        return true;
      }
      index_type domain = 1;
      for (rank_type r = 0; r < rank_; ++r) {
        domain = static_cast<index_type>(domain * extents_.extent(r));
      }
      return static_cast<index_type>(max_offset_impl(std::make_index_sequence<rank_>()) + index_type{1}) == domain;
    }

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_strided() const noexcept -> bool {
      if (empty()) {
        return true;
      }
      for (size_t r = 0; r < rank_; ++r) {
        if (tile_jumps_[r] != index_type{0}) {
          return false;
        }
      }
      return true;
    }

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto stride(rank_type r) const noexcept -> index_type {
      assert(is_strided());
      assert(r < rank_);
      if (empty()) {
        return index_type{0};
      }
      return elem_steps_[static_cast<size_t>(r)];
    }

    template <detail::extents_specialization OtherExtents>
      requires (rank_ == OtherExtents::rank())
    IAI_HOST_DEVICE inline friend constexpr auto operator==(
      const mapping& lhs,
      const layout_tiled_strided<TileExtents...>::template mapping<OtherExtents>& rhs
    ) noexcept -> bool {
      if (lhs.extents() != rhs.extents()) {
        return false;
      }
      if (lhs.empty()) {
        return true;
      }
      const auto rhs_raw = detail::extract_raw_params<TileExtents...>(rhs);
      for (size_t r = 0; r < rank_; ++r) {
        if (!std::cmp_equal(lhs.tile_offsets_[r], rhs_raw.tile_offsets[r])
            || !std::cmp_equal(lhs.slice_strides_[r], rhs_raw.slice_strides[r])
            || !std::cmp_equal(lhs.tile_jumps_[r], rhs_raw.tile_jumps[r])
            || !std::cmp_equal(lhs.elem_steps_[r], rhs_raw.elem_steps[r])) {
          return false;
        }
      }
      return true;
    }

    template <class... SliceSpecifiers>
      requires (rank_ == sizeof...(SliceSpecifiers)) && (detail::canonical_slice<SliceSpecifiers, index_type> && ...)
    IAI_HOST_DEVICE inline friend constexpr auto submdspan_mapping(const mapping& src, SliceSpecifiers... slices) {
      return detail::make_sub_mapping_impl<TileExtents...>(src, slices...);
    }

    /* --- PUBLIC HELPER MEMBERS --- */
    IAI_HOST_DEVICE inline static constexpr auto textents() noexcept
      -> std::array<index_type, sizeof...(TileExtents)> {
      return textents_;
    }

    IAI_HOST_DEVICE inline static constexpr auto textent(rank_type i) noexcept -> index_type {
      assert(static_cast<size_t>(i) < rank_);
      return textents_[static_cast<size_t>(i)];
    }

    /// Initial phase inside the first physical tile along dimension r (0 <= tile_offset(r) < textent(r)).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto tile_offset(rank_type r) const noexcept -> index_type {
      assert(static_cast<size_t>(r) < rank_);
      return static_cast<index_type>(tile_offsets_[static_cast<size_t>(r)]);
    }

    /// Canonicalized intra-tile slice step along dimension r (1 <= slice_stride(r) < textent(r), or 1 when strided).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto slice_stride(rank_type r) const noexcept -> index_type {
      assert(static_cast<size_t>(r) < rank_);
      return static_cast<index_type>(slice_strides_[static_cast<size_t>(r)]);
    }

    /// Extra linear offset added on each tile-boundary crossing along dimension r (0 when strided).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto tile_jump(rank_type r) const noexcept -> index_type {
      assert(static_cast<size_t>(r) < rank_);
      return tile_jumps_[static_cast<size_t>(r)];
    }

    /// Linear element step between adjacent elements within a tile along dimension r.
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto elem_step(rank_type r) const noexcept -> index_type {
      assert(static_cast<size_t>(r) < rank_);
      return elem_steps_[static_cast<size_t>(r)];
    }

    /// Inter-tile linear stride between adjacent full tiles along contiguous dimension r (division-free).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto tile_stride(rank_type r) const noexcept -> index_type {
      assert(static_cast<size_t>(r) < rank_);
      if (empty()) {
        return index_type{0};
      }
      const auto dim = static_cast<size_t>(r);
      using uindex_t = std::make_unsigned_t<index_type>;
      return static_cast<index_type>(
        static_cast<uindex_t>(tile_jumps_[dim])
        + static_cast<uindex_t>(textents_[dim]) * static_cast<uindex_t>(elem_steps_[dim])
      );
    }

    /// Inter-tile linear strides along every dimension (division-free).
    [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_strides() const noexcept
      -> std::array<index_type, rank_> {
      return tile_grid_strides_impl(std::make_index_sequence<rank_>());
    }

    /// True when dimension r is purely affine (zero tile jump, stride == elem_step(r)).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_dim_strided(rank_type r) const noexcept -> bool {
      assert(static_cast<size_t>(r) < rank_);
      return empty() || tile_jumps_[static_cast<size_t>(r)] == index_type{0};
    }

    /// True when dimension r steps contiguously through tiles (slice_stride(r) == 1),
    /// enabling peel / aligned-body / remainder decomposition.
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_dim_contiguous_tiled(rank_type r) const noexcept -> bool {
      assert(static_cast<size_t>(r) < rank_);
      return !empty() && slice_strides_[static_cast<size_t>(r)] == tile_offset_type{1};
    }

    /// True when dimension r has zero phase, unit slice stride, and an extent divisible by textent(r).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_dim_tile_aligned(rank_type r) const noexcept -> bool {
      assert(static_cast<size_t>(r) < rank_);
      if (empty()) {
        return true;
      }
      const auto dim = static_cast<size_t>(r);
      if (slice_strides_[dim] != tile_offset_type{1} || tile_offsets_[dim] != tile_offset_type{0}) {
        return false;
      }
      using uindex_t = std::make_unsigned_t<index_type>;
      return (static_cast<uindex_t>(extents_.extent(r)) % static_cast<uindex_t>(textents_[dim])) == uindex_t{0};
    }

    /// True when every dimension is contiguous tiled (or the mapping is empty).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_contiguous_tiled() const noexcept -> bool {
      if (empty()) {
        return true;
      }
      for (size_t r = 0; r < rank_; ++r) {
        if (slice_strides_[r] != tile_offset_type{1}) {
          return false;
        }
      }
      return true;
    }

    /// True when every dimension is tile-aligned (or the mapping is empty).
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_tile_aligned() const noexcept -> bool {
      if (empty()) {
        return true;
      }
      return is_tile_aligned_impl(std::make_index_sequence<rank_>());
    }

  private:
    static constexpr std::array<index_type, rank_> textents_{static_cast<index_type>(TileExtents)...};
    template <size_t... OtherTiles, class OtherMapping>
    friend IAI_HOST_DEVICE inline constexpr auto detail::extract_raw_params(const OtherMapping&) noexcept
      -> detail::raw_tiled_params<typename OtherMapping::index_type, OtherMapping::extents_type::rank()>;

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto to_raw_params() const noexcept
      -> detail::raw_tiled_params<index_type, rank_> {
      detail::raw_tiled_params<index_type, rank_> raw{};
      for (size_t r = 0; r < rank_; ++r) {
        raw.tile_offsets[r]  = static_cast<index_type>(tile_offsets_[r]);
        raw.slice_strides[r] = static_cast<index_type>(slice_strides_[r]);
        raw.tile_jumps[r]    = tile_jumps_[r];
        raw.elem_steps[r]    = elem_steps_[r];
      }
      return raw;
    }

    template <auto KeptDims, auto SrcTiles, class SrcMapping, class DstExtents, class... Slices, size_t... Is>
    friend IAI_HOST_DEVICE inline constexpr auto detail::build_sub_mapping_impl(
      const DstExtents&,
      size_t,
      bool,
      const detail::raw_tiled_params<typename SrcMapping::index_type, SrcMapping::extents_type::rank()>&,
      std::index_sequence<Is...>,
      Slices...
    );

    IAI_HOST_DEVICE inline constexpr mapping(
      const extents_type& exts,
      const detail::compact_tiled_params<index_type, tile_offset_type, rank_>& params
    ) noexcept :
        extents_(exts),
        tile_jumps_(params.tile_jumps),
        elem_steps_(params.elem_steps),
        tile_offsets_(params.tile_offsets),
        slice_strides_(params.slice_strides) {}

    template <size_t... Is>
    IAI_HOST_DEVICE inline constexpr void init_default_dims(std::index_sequence<Is...>) noexcept {
      constexpr std::array<size_t, rank_> tiles{TileExtents...};
      std::array<index_type, rank_> inner_strides{};
      std::array<index_type, rank_> outer_strides{};

      index_type inner = 1;
      for (size_t r = rank_; r > 0; --r) {
        inner_strides[r - 1] = inner;
        inner                = static_cast<index_type>(inner * static_cast<index_type>(tiles[r - 1]));
      }
      index_type outer = inner;
      for (size_t r = rank_; r > 0; --r) {
        outer_strides[r - 1] = outer;
        if (r > 1) {
          using uindex_t    = std::make_unsigned_t<index_type>;
          const auto ext    = static_cast<uindex_t>(extents_.extent(static_cast<rank_type>(r - 1)));
          const auto t      = static_cast<uindex_t>(tiles[r - 1]);
          const auto ntiles = static_cast<index_type>((ext / t) + uindex_t{(ext % t) != 0});
          outer             = static_cast<index_type>(outer * ntiles);
        }
      }

      ((assign_canonical_dim<Is>(detail::raw_dim_input<index_type>{
         .raw_offset = size_t{0},
         .raw_stride = size_t{1},
         .tile_jump  = static_cast<index_type>(
           outer_strides[Is] - static_cast<index_type>(TileExtents...[Is]) * inner_strides[Is]
         ),
         .elem_step = inner_strides[Is],
       })),
       ...);
    }

    template <class OtherIndexType, size_t... Is>
    IAI_HOST_DEVICE inline constexpr void
    init_from_raw(const detail::raw_tiled_params<OtherIndexType, rank_>& raw, std::index_sequence<Is...>) noexcept {
      ((assert(std::in_range<index_type>(raw.tile_jumps[Is])),
        assert(std::in_range<index_type>(raw.elem_steps[Is])),
        assign_canonical_dim<Is>(detail::raw_dim_input<index_type>{
          .raw_offset = static_cast<size_t>(raw.tile_offsets[Is]),
          .raw_stride = static_cast<size_t>(raw.slice_strides[Is]),
          .tile_jump  = static_cast<index_type>(raw.tile_jumps[Is]),
          .elem_step  = static_cast<index_type>(raw.elem_steps[Is]),
        })),
       ...);
    }

    template <size_t Dim>
    IAI_HOST_DEVICE inline constexpr void
    assign_canonical_dim(const detail::raw_dim_input<index_type>& input) noexcept {
      const auto canon = detail::canonicalize_dim<TileExtents...[Dim], index_type, tile_offset_type>(
        extents_.extent(static_cast<rank_type>(Dim)),
        input
      );
      tile_offsets_[Dim]  = canon.tile_offset;
      slice_strides_[Dim] = canon.slice_stride;
      tile_jumps_[Dim]    = canon.tile_jump;
      elem_steps_[Dim]    = canon.elem_step;
    }

    template <size_t... Is>
    [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto tile_grid_strides_impl(std::index_sequence<Is...>) const noexcept
      -> std::array<index_type, rank_> {
      return {tile_stride(static_cast<rank_type>(Is))...};
    }

    template <size_t... Is>
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto is_tile_aligned_impl(std::index_sequence<Is...>) const noexcept
      -> bool {
      using uindex_t = std::make_unsigned_t<index_type>;
      return (
        (
          slice_strides_[Is] == tile_offset_type{1} && tile_offsets_[Is] == tile_offset_type{0}
          && (TileExtents...[Is] == 1 || (static_cast<uindex_t>(extents_.extent(static_cast<rank_type>(Is))) % static_cast<uindex_t>(TileExtents...[Is])) == uindex_t{0})
        )
        && ...
      );
    }

    template <size_t Dim>
    [[nodiscard]] IAI_ALWAYS_INLINE constexpr auto dim_offset(index_type idx) const noexcept -> index_type {
      using uindex_t = std::make_unsigned_t<index_type>;
      const auto u   = static_cast<uindex_t>(idx);
      if constexpr (TileExtents...[Dim] == 1) {
        return static_cast<index_type>(u * static_cast<uindex_t>(elem_steps_[Dim]));
      } else {
        constexpr auto tile_ext = static_cast<uindex_t>(TileExtents...[Dim]);
        const auto pos          = static_cast<uindex_t>(
          static_cast<uindex_t>(tile_offsets_[Dim]) + u * static_cast<uindex_t>(slice_strides_[Dim])
        );
        uindex_t tile_idx = 0;
        if constexpr (std::has_single_bit(TileExtents...[Dim])) {
          tile_idx = static_cast<uindex_t>(pos >> static_cast<unsigned>(std::countr_zero(TileExtents...[Dim])));
        } else {
          tile_idx = static_cast<uindex_t>(pos / tile_ext);
        }
        return static_cast<index_type>(
          tile_idx * static_cast<uindex_t>(tile_jumps_[Dim]) + u * static_cast<uindex_t>(elem_steps_[Dim])
        );
      }
    }

    template <size_t... Is, class... SubIdxs>
    IAI_ALWAYS_INLINE constexpr auto eval_offset_impl(std::index_sequence<Is...>, SubIdxs&&... sub_idxs) const noexcept
      -> index_type {
      return static_cast<index_type>((
        dim_offset<Is>(detail::convert_and_check_idx<index_type>(extents_.extent(Is), std::forward<SubIdxs>(sub_idxs)))
        + ...
      ));
    }

    template <size_t... Is>
    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto max_offset_impl(std::index_sequence<Is...>) const noexcept
      -> index_type {
      return static_cast<index_type>((dim_offset<Is>(static_cast<index_type>(extents_.extent(Is) - 1)) + ...));
    }

    [[nodiscard]] IAI_HOST_DEVICE inline constexpr auto empty() const noexcept -> bool {
      return detail::extents_empty(extents_);
    }

    [[no_unique_address]] extents_type extents_{};
    std::array<index_type, rank_> tile_jumps_{};
    std::array<index_type, rank_> elem_steps_{};
    std::array<tile_offset_type, rank_> tile_offsets_{};
    std::array<tile_offset_type, rank_> slice_strides_{};
  };
};

} // namespace layout_tiled
#endif // defined(LAYOUT_TILED_HAS_SUBMDSPAN)

#endif // INCLUDED_LAYOUT_TILED_LAYOUT_TILED_STRIDED
