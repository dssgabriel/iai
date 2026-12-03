// include/layout_tiled/detail/macros.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_MACROS
#define INCLUDED_LAYOUT_TILED_DETAIL_MACROS

#if defined(IAI_ENABLE_DEVICE_OFFLOAD)
#if !defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#error "IAI_ENABLE_DEVICE_OFFLOAD requires Kokkos mdspan (configure with -DIAI_ENABLE_KOKKOS_MDSPAN=ON)"
#else
#include <experimental/mdspan>
#define IAI_HOST_DEVICE MDSPAN_IMPL_HOST_DEVICE
#define IAI_ALWAYS_INLINE MDSPAN_FORCE_INLINE_FUNCTION
#endif
#else
#define IAI_HOST_DEVICE
#define IAI_ALWAYS_INLINE [[gnu::always_inline]] inline
#endif

#define IAI_ALWAYS_INLINE_ATTR __attribute__((always_inline))
#define IAI_NOINLINE [[gnu::noinline]]
#define IAI_RESTRICT __restrict__

#endif // INCLUDED_LAYOUT_TILED_DETAIL_MACROS
