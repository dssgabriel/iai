// include/layout_tiled/detail/macros.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_LAYOUT_TILED_DETAIL_MACROS
#define INCLUDED_LAYOUT_TILED_DETAIL_MACROS

#if defined(LAYOUT_TILED_ENABLE_DEVICE_OFFLOAD) && defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#define IAI_HOST_DEVICE MDSPAN_IMPL_HOST_DEVICE
#define IAI_ALWAYS_INLINE MDSPAN_FORCE_INLINE_FUNCTION
#elif defined(__CUDACC__) || defined(__HIPCC__)
#define IAI_HOST_DEVICE __host__ __device__
#define IAI_ALWAYS_INLINE __host__ __device__ [[gnu::always_inline]] inline
#else
#define IAI_HOST_DEVICE
#define IAI_ALWAYS_INLINE [[gnu::always_inline]] inline
#endif

#define IAI_ALWAYS_INLINE_ATTR __attribute__((always_inline))
#define IAI_NOINLINE [[gnu::noinline]]
#define IAI_RESTRICT __restrict__

#endif // INCLUDED_LAYOUT_TILED_DETAIL_MACROS
