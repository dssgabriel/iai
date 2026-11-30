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

// Stencil width is independent of the reduction resource policy. This hint
// should match the compiler's vector-width preference; it does not guarantee
// vectorization or available registers.
struct host_stencil_vector_policy {
#if defined(IAI_STENCIL_VECTOR_BITS)
  static_assert(
    IAI_STENCIL_VECTOR_BITS > 0 && IAI_STENCIL_VECTOR_BITS % 8 == 0,
    "IAI_STENCIL_VECTOR_BITS must be a positive multiple of eight"
  );
  static constexpr std::size_t VECTOR_BYTES = IAI_STENCIL_VECTOR_BITS / 8;
#else
  static constexpr std::size_t VECTOR_BYTES = host_native_tiled_schedule_policy::VECTOR_BYTES;
#endif
  static constexpr std::size_t VECTOR_REGISTER_COUNT_HINT
    = host_native_tiled_schedule_policy::VECTOR_REGISTER_COUNT_HINT;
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
