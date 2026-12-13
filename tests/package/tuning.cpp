// SPDX-License-Identifier: Apache-2.0
#include <iai/tuning/storage.hpp>

#ifdef LAYOUT_TILED_KOKKOS_MDSPAN
#error Standalone tuning inherited the layout provider
#endif

auto main() -> int {
  static_assert(!iai::tuning::operand<double, 0, 1>::is_inout);
}
