// benchmarks/stencil_3d_star_r8.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include "stencil_3d_common.hpp"

namespace stencil_3d_bench {

auto run_star_r8(const Config& cfg) -> int {
  return run_bench<8, StencilKind::Star>(cfg);
}

} // namespace stencil_3d_bench
