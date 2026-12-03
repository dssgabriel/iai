// include/iai/stencil.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_STENCIL
#define INCLUDED_IAI_STENCIL

#include <cstddef>
#include <type_traits>
#include <utility>

#include "detail/stencil.hpp"
#include "neighborhood.hpp"

namespace iai {

/// Eager Jacobi stencil over the exact interior admitted by the neighborhood.
/// Input and output have equal logical extents and must not overlap. Other
/// output elements remain untouched. Axes identify dimensions in mdspan order.
/// The callback receives (output_value&, array<input_value, point_count>); the
/// output value starts value-initialized and is stored once after the callback.
/// Use `[](auto& update, auto points) { ... }`, retaining the reference on update.
/// Callbacks may only modify update and must support concurrent invocation.
template <std::size_t... Axes, class Output, class Input, class Points, class Updater>
  requires (detail::valid_stencil_call<
            detail::axis_list<Axes...>,
            Output,
            Input,
            std::remove_cvref_t<Points>,
            std::remove_reference_t<Updater>>())
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil(Output output, Input input, const Points& points, Updater&& updater) {
  detail::dispatch_stencil(output, input, points, updater);
}

/// RFC spelling, sharing the same eager implementation and contracts.
template <std::size_t... Axes, class Output, class Input, class Points, class Updater>
  requires (detail::valid_stencil_call<
            detail::axis_list<Axes...>,
            Output,
            Input,
            std::remove_cvref_t<Points>,
            std::remove_reference_t<Updater>>())
void md_stencil(Output output, Input input, const Points& points, Updater&& updater) {
  stencil<Axes...>(output, input, points, std::forward<Updater>(updater));
}

} // namespace iai

#endif // INCLUDED_IAI_STENCIL
