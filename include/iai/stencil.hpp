// include/iai/stencil.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_STENCIL
#define INCLUDED_IAI_STENCIL

#include <cstddef>
#include <type_traits>
#include <utility>

#include "bindings.hpp"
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

/// Preserve a constant custom footprint for compile-time execution planning.
/// Axes are inferred from the neighborhood: stencil<points>(out, in, update).
template <auto Points, class Output, class Input, class Updater>
  requires (
    detail::is_neighborhood<std::remove_cvref_t<decltype(Points)>>
    && detail::valid_stencil_call<
      typename decltype(Points)::axes_type,
      Output,
      Input,
      detail::constant_neighborhood<Points>,
      std::remove_reference_t<Updater>>()
  )
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil(Output output, Input input, Updater&& updater) {
  detail::dispatch_stencil(output, input, detail::constant_neighborhood<Points>{}, updater);
}

namespace detail {
template <class Binding, class Updater>
struct projected_stencil_updater {
  const Binding& binding; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  Updater& updater;       // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  template <class Read>
  [[nodiscard]] auto initialize(Read read) const -> typename Binding::value_type {
    if constexpr (Binding::is_inout) {
      return read();
    } else if constexpr (Binding::has_identity) {
      return typename Binding::value_type(binding.identity());
    } else {
      return typename Binding::value_type{};
    }
  }
  template <class Value, class Neighbors>
  void operator()(Value& value, Neighbors neighbors) const {
    std::invoke(updater, value, std::move(neighbors));
  }
};
template <class Output, class Input, class Points, class Updater>
consteval auto valid_projected_stencil_call() -> bool {
  if constexpr (!is_binding_v<Output> || !is_binding_v<Input>) {
    return false;
  } else {
    if constexpr (!Output::is_output || !Input::is_input) {
      return false;
    } else {
      return std::same_as<typename Output::axes_type, typename Input::axes_type>
             && valid_stencil_call<
               typename Output::axes_type,
               typename Output::view_type,
               typename Input::view_type,
               Points,
               Updater>();
    }
  }
}
} // namespace detail

/// Matching named axes preserve tap declaration order. Identity or the previous
/// destination initializes each admitted output; excluded boundaries are untouched.
template <std::size_t... Axes, class Output, class Input, class Points, class Updater>
  requires (
    (sizeof...(Axes) == 0 || std::same_as<detail::axis_list<Axes...>, typename Output::axes_type>)
    && detail::
      valid_projected_stencil_call<Output, Input, std::remove_cvref_t<Points>, std::remove_reference_t<Updater>>()
  )
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
void stencil(Output output, Input input, const Points& points, Updater&& updater) {
  detail::projected_stencil_updater<Output, std::remove_reference_t<Updater>> wrapped{output, updater};
  detail::dispatch_stencil(output.view(), input.view(), points, wrapped);
}

template <auto Points, class Output, class Input, class Updater>
  requires (detail::valid_projected_stencil_call<
            Output,
            Input,
            detail::constant_neighborhood<Points>,
            std::remove_reference_t<Updater>>())
void stencil(Output output, Input input, Updater&& updater) {
  stencil(output, input, detail::constant_neighborhood<Points>{}, std::forward<Updater>(updater));
}

/// RFC spelling, sharing the same eager implementation and contracts.
template <std::size_t... Axes, class Output, class Input, class Points, class Updater>
  requires requires(Output output, Input input, const Points& points, Updater&& updater) {
    stencil<Axes...>(output, input, points, std::forward<Updater>(updater));
  }
void md_stencil(Output output, Input input, const Points& points, Updater&& updater) {
  stencil<Axes...>(output, input, points, std::forward<Updater>(updater));
}

template <auto Points, class Output, class Input, class Updater>
  requires requires(Output output, Input input, Updater&& updater) {
    stencil<Points>(output, input, std::forward<Updater>(updater));
  }
void md_stencil(Output output, Input input, Updater&& updater) {
  stencil<Points>(output, input, std::forward<Updater>(updater));
}

} // namespace iai

#endif // INCLUDED_IAI_STENCIL
