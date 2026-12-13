// include/iai/stencil.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_STENCIL
#define INCLUDED_IAI_STENCIL

#include <concepts>
#include <type_traits>
#include <utility>

#include "bindings.hpp"
#include "detail/stencil.hpp"
#include "neighborhood.hpp"

namespace iai {

namespace detail {

template <class Output, class Input, class Points, class Updater>
consteval auto valid_stencil_binding_call() -> bool {
  if constexpr (is_output_binding_v<Output> && !is_initialized_output_binding_v<Output> && is_input_binding_v<Input>) {
    return std::same_as<typename Output::axes_type, typename Input::axes_type>
           && valid_stencil_call<
             typename Output::axes_type,
             typename Output::view_type,
             typename Input::view_type,
             Points,
             Updater>();
  } else {
    return false;
  }
}

} // namespace detail

/// Eager Jacobi stencil over the exact interior admitted by the neighborhood.
/// Output must be a 1-argument `iai::out<Axes...>(view)` binding. Input must be an
/// `iai::in<Axes...>(view)` binding over the same axes and
/// equal logical extents, with strictly disjoint storage. Other output elements remain
/// untouched.
///
/// The callable must be pure and return a value assignable to the output reference
/// when invoked as `fn(neighbors)`. It may read immutable parameters. Access to the
/// destination's backing storage is reserved for the executor's assignment.
/// Callbacks must support concurrent invocation under OpenMP.
template <class Output, class Input, class Points, class Updater>
  requires (
    detail::valid_stencil_binding_call<Output, Input, std::remove_cvref_t<Points>, std::remove_reference_t<Updater>>()
  )
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil(Output output, Input input, const Points& points, Updater&& updater) {
  detail::dispatch_stencil(output.view(), input.view(), points, updater);
}

/// Preserve a constant custom footprint for compile-time execution planning:
/// `iai::stencil<points>(iai::out<Axes...>(dst), iai::in<Axes...>(src), fn)`.
template <auto Points, class Output, class Input, class Updater>
  requires (
    detail::is_neighborhood<std::remove_cvref_t<decltype(Points)>>
    && detail::valid_stencil_binding_call<
      Output,
      Input,
      detail::constant_neighborhood<Points>,
      std::remove_reference_t<Updater>>()
  )
void stencil(Output output, Input input, Updater&& updater) {
  stencil(output, input, detail::constant_neighborhood<Points>{}, std::forward<Updater>(updater));
}

} // namespace iai

#endif // INCLUDED_IAI_STENCIL
