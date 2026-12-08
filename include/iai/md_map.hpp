// include/iai/md_map.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_MD_MAP
#define INCLUDED_IAI_MD_MAP

#include <tuple>
#include <utility>

#include "bindings.hpp"
#include "detail/md_map.hpp"

namespace iai {

/// Eagerly apply a pure, value-returning pointwise operation at every output coordinate.
///
/// The first argument is the sole output (`iai::out<Axes...>(view)` or `iai::inout<Axes...>(view)`),
/// followed by zero or more projected/broadcast input bindings (`iai::in<Axes...>(view)`), and a
/// pure callable as the final argument:
/// - For `iai::out<Axes...>(view)`: `fn(in_values...) -> out_value`.
/// - For `iai::inout<Axes...>(view)`: `fn(current_out_value, in_values...) -> out_value`.
///
/// Every input axis must appear in the output binding's axes; omitted axes are broadcast.
/// Overlapping output and input views are permitted only when they share identical mappings and
/// axis projections (strict element-for-element in-place update).
template <class... Arguments>
  requires (detail::valid_md_map_call<Arguments...>())
void md_map(Arguments&&... arguments) {
  auto argument_tuple = std::forward_as_tuple(std::forward<Arguments>(arguments)...);
  detail::dispatch_md_map(argument_tuple, std::make_index_sequence<sizeof...(Arguments) - 2>{});
}

} // namespace iai

#endif // INCLUDED_IAI_MD_MAP
