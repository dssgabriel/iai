// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_DETAIL_NATIVE_TILED_EXECUTION_POLICY
#define INCLUDED_IAI_DETAIL_NATIVE_TILED_EXECUTION_POLICY

#include <climits>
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
  // Target resource hint for stencil carry planning, not an allocation promise.
#if defined(__AVX512VL__) || defined(__aarch64__)
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 32;
#elif defined(__x86_64__)
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 16;
#else
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 8;
#endif
  static constexpr std::size_t FRAGMENT_ROWS = 4;
#if defined(__AVX512VL__) && !defined(__clang__)
  // EVEX exposes 32 vector registers even when the compiler prefers YMM.
  static constexpr std::size_t FRAGMENT_VECTORS = 4;
#else
  // Two vectors per row balance GEMM and contractions on Clang.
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

// Stencil width is independent of the reduction resource policy. Detected at
// compile time from target SIMD ISA flags so vector-folded microtile execution
// matches the target register width (AVX-512 -> 64B, SVE -> SVE_BITS/8,
// AVX/AVX2 -> 32B, NEON/SSE2 -> 16B).
struct host_stencil_vector_policy {
#if defined(__AVX512F__)
  static constexpr std::size_t VECTOR_BYTES = 64;
#elif defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS > 0)
  // Convert vector width from bits to bytes; stencil_fragment_width divides by sizeof(T) to obtain lane count.
  static constexpr std::size_t VECTOR_BYTES = static_cast<std::size_t>(__ARM_FEATURE_SVE_BITS) / CHAR_BIT;
#elif defined(__AVX__)
  static constexpr std::size_t VECTOR_BYTES = 32;
#elif defined(__SSE2__) || defined(__aarch64__)
  static constexpr std::size_t VECTOR_BYTES = 16;
#else
  static constexpr std::size_t VECTOR_BYTES = 8;
#endif
#if defined(__AVX512F__) || defined(__AVX512VL__) || defined(__aarch64__)
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 32;
#elif defined(__x86_64__)
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 16;
#else
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT = 8;
#endif
};

template <class Input, class Output = Input, class Policy = host_stencil_vector_policy>
consteval auto stencil_fragment_width(std::size_t lanes) -> std::size_t {
  constexpr auto bytes = sizeof(typename Input::value_type) > sizeof(typename Output::value_type)
                           ? sizeof(typename Input::value_type)
                           : sizeof(typename Output::value_type);
  const auto width     = Policy::VECTOR_BYTES / bytes;
  return lanes < width ? lanes : (width ? width : 1);
}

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
