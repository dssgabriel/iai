// include/iai/md_copy.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_MD_COPY
#define INCLUDED_IAI_MD_COPY

#include <type_traits>
#include <utility>

#include "detail/md_copy.hpp"

namespace iai {

// Copy from a projected input view to a write-only projected output view.
// Supports layout conversions, retiling, transposes (via permuted axes), and
// type conversions; uses bulk std::memcpy (parallel chunked under OpenMP for
// large buffers) when mappings, axis orders, and trivially copyable value types
// match identically.
template <class Output, class Input>
  requires (detail::valid_md_copy_call<Output, Input>())
auto md_copy(const Output& output, const Input& input) -> void {
  detail::dispatch_md_copy(output, input);
}

// Convenience overload for direct mdspan-to-mdspan copies with identity axis
// order <0, 1, ..., Rank - 1>.
template <class DstView, class SrcView>
  requires (detail::valid_direct_md_copy_call<DstView, SrcView>())
auto md_copy(DstView dst, SrcView src) -> void {
  detail::dispatch_direct_md_copy(dst, src, std::make_index_sequence<std::remove_cvref_t<DstView>::rank()>{});
}

} // namespace iai

#endif // INCLUDED_IAI_MD_COPY
