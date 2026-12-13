// SPDX-License-Identifier: Apache-2.0
#include <layout_tiled/layout_rtr.hpp>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN) != EXPECT_KOKKOS
#error Unexpected mdspan provider
#endif

auto main() -> int {
  using mapping = layout_tiled::layout_rtr<2, 2>::mapping<std::extents<std::size_t, 4, 4>>;
  return mapping{}(0, 2) != 4;
}
