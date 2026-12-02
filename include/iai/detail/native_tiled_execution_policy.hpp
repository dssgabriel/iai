// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_DETAIL_NATIVE_TILED_EXECUTION_POLICY
#define INCLUDED_IAI_DETAIL_NATIVE_TILED_EXECUTION_POLICY

#include <cstddef>

namespace iai::detail {

// Usable resource budgets, not claims about the host's physical caches.
// Override this type internally to compare targets without changing bindings.
struct host_native_tiled_schedule_policy {
#if defined(__AVX__)
  static constexpr std::size_t VECTOR_BYTES = 32;
#elif defined(__SSE2__) || defined(__aarch64__)
  static constexpr std::size_t VECTOR_BYTES = 16;
#else
  static constexpr std::size_t VECTOR_BYTES = 8;
#endif
  static constexpr std::size_t FRAGMENT_ROWS = 4;
#if defined(__AVX512VL__)
  // EVEX exposes 32 vector registers even when the compiler prefers YMM.
  static constexpr std::size_t FRAGMENT_VECTORS = 4;
#else
  static constexpr std::size_t FRAGMENT_VECTORS = 2;
#endif
  static constexpr std::size_t REGISTER_BUDGET_BYTES           = 16 * VECTOR_BYTES;
  static constexpr std::size_t REDUCTION_UNROLL                = 2;
  static constexpr std::size_t REDUCTION_STAGE_TILES           = 4;
  static constexpr std::size_t REDUCTION_STAGE_BUDGET_BYTES    = 256UL * 1024UL;
  static constexpr std::size_t COMPLETE_REDUCTION_BUDGET_BYTES = 256UL * 1024UL;
  static constexpr std::size_t CACHE_BLOCK_BUDGET_BYTES        = 256UL * 1024UL;
  static constexpr std::size_t MIN_OUTPUT_WORK_ITEMS           = 4;
};

// Older internal cache-only policies remain usable.
template <class Policy>
struct native_fragment_policy : host_native_tiled_schedule_policy {};

template <class Policy>
  requires requires {
    Policy::VECTOR_BYTES;
    Policy::FRAGMENT_ROWS;
    Policy::FRAGMENT_VECTORS;
    Policy::REGISTER_BUDGET_BYTES;
    Policy::REDUCTION_STAGE_TILES;
    Policy::REDUCTION_STAGE_BUDGET_BYTES;
    Policy::MIN_OUTPUT_WORK_ITEMS;
  }
struct native_fragment_policy<Policy> : Policy {};

} // namespace iai::detail
#endif
