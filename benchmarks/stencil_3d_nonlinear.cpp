// benchmarks/stencil_3d_nonlinear.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include "stencil_3d_common.hpp"

namespace stencil_3d_bench {

auto run_nonlinear(const Config& cfg) -> int {
  return run_bench<1, StencilKind::Nonlinear>(cfg);
}

} // namespace stencil_3d_bench
