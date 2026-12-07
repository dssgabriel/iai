// benchmarks/stencil_3d_asymmetric.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include "stencil_3d_common.hpp"

namespace stencil_3d_bench {

auto run_asymmetric(const Config& cfg) -> int {
  return run_bench<1, StencilKind::Asymmetric>(cfg);
}

} // namespace stencil_3d_bench
