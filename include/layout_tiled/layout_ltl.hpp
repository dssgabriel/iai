// include/layout_tiled/layout_ltl.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_LAYOUT_LTL
#define INCLUDED_LAYOUT_TILED_LAYOUT_LTL

#include <cstddef>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include "detail/basic_tiled_mapping.hpp"

namespace layout_tiled {

template <size_t... TileExtents>
class layout_ltl {
public:
  template <detail::extents_specialization Extents>
  using mapping = detail::
    basic_tiled_mapping<layout_ltl<TileExtents...>, std::layout_left, std::layout_left, Extents, TileExtents...>;
};

} // namespace layout_tiled

#endif // INCLUDED_LAYOUT_TILED_LAYOUT_LTL
