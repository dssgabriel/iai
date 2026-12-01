// include/layout_tiled/layout_ltr.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_LAYOUT_LTR
#define INCLUDED_LAYOUT_TILED_LAYOUT_LTR

#include <cstddef>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "detail/basic_tiled_mapping.hpp"

namespace layout_tiled {

template <size_t... TileExtents>
class layout_ltr {
public:
  template <detail::extents_specialization Extents>
  using mapping = detail::
    basic_tiled_mapping<layout_ltr<TileExtents...>, std::layout_left, std::layout_right, Extents, TileExtents...>;
};

} // namespace layout_tiled

#endif // INCLUDED_LAYOUT_TILED_LAYOUT_LTR
