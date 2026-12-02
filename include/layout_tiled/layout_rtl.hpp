// include/layout_tiled/layout_rtl.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_LAYOUT_RTL
#define INCLUDED_LAYOUT_TILED_LAYOUT_RTL

#include <cstddef>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "detail/basic_tiled_mapping.hpp"

namespace layout_tiled {

template <size_t... TileExtents>
class layout_rtl {
public:
  template <detail::extents_specialization Extents>
  using mapping = detail::
    basic_tiled_mapping<layout_rtl<TileExtents...>, std::layout_right, std::layout_left, Extents, TileExtents...>;
};

} // namespace layout_tiled

#endif // INCLUDED_LAYOUT_TILED_LAYOUT_RTL
