// benchmarks/utils.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_BENCHMARKS_UTILS
#define INCLUDED_BENCHMARKS_UTILS

#include <sys/mman.h> // mmap/munmap

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <limits>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fmt/core.h>
#include <nanobench.h>
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

template <class MdSpan>
concept IsMdSpan2D = 2 == MdSpan::rank();

template <class MdSpan>
concept IsMdSpan3D = 3 == MdSpan::rank();

template <class MdSpan>
concept IsLayoutRight = std::is_same_v<typename MdSpan::layout_type, std::layout_right>;

template <class MdSpan>
concept IsLayoutLeft = std::is_same_v<typename MdSpan::layout_type, std::layout_left>;

/// A heap-allocated, contiguous memory slice.
///
/// The underlying memory allocation is backed by anonymous private `mmap` and left untouched
/// to allow leveraging the OS "first-touch" NUMA policy in parallel execution contexts.
template <class T>
struct MemorySlice {
  static_assert(std::is_trivially_destructible_v<T>, "MemorySlice requires trivially destructible element types");

  /// Constructs a new slice of `len` elements (`len * sizeof(T)` bytes).
  explicit MemorySlice(size_t len) : len_(len * sizeof(T)) {
    if (0 == len_) {
      return;
    }
    if (len > (std::numeric_limits<size_t>::max)() / sizeof(T)) {
      throw std::bad_alloc();
    }
    void* mapped = mmap(nullptr, len_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (MAP_FAILED == mapped) {
      len_ = 0;
      throw std::bad_alloc();
    }
    ptr_ = static_cast<T*>(mapped);
  }

  ~MemorySlice() {
    if (nullptr != ptr_ && 0 < len_) {
      [[maybe_unused]] const int ret = munmap(static_cast<void*>(ptr_), len_);
      assert(0 == ret);
    }
  }

  // Prevent deep copies.
  MemorySlice(const MemorySlice& rhs)                    = delete;
  auto operator=(const MemorySlice& rhs) -> MemorySlice& = delete;

  // Allow moves.
  MemorySlice(MemorySlice&& rhs) noexcept : ptr_(std::exchange(rhs.ptr_, nullptr)), len_(std::exchange(rhs.len_, 0)) {}

  auto operator=(MemorySlice&& rhs) noexcept -> MemorySlice& {
    if (this == &rhs) {
      return *this;
    }
    if (nullptr != ptr_ && 0 < len_) {
      [[maybe_unused]] const int ret = munmap(static_cast<void*>(ptr_), len_);
      assert(0 == ret);
    }
    ptr_ = std::exchange(rhs.ptr_, nullptr);
    len_ = std::exchange(rhs.len_, 0);
    return *this;
  }

  /// Returns a raw pointer to the underlying allocation.
  [[nodiscard]] auto get() noexcept -> T* {
    return ptr_;
  }

  [[nodiscard]] auto get() const noexcept -> const T* {
    return ptr_;
  }

  /// Returns the number of elements in the slice.
  [[nodiscard]] auto size() const noexcept -> size_t {
    return len_ / sizeof(T);
  }

private:
  /// Pointer to the underlying memory allocation.
  T* ptr_ = nullptr;
  /// Length in bytes of the memory slice.
  size_t len_ = 0;
};

namespace benchmark_utils {

template <class T>
  requires std::is_floating_point_v<T>
auto check(T reference, T result, const std::string_view label, T big_o = 1.0) -> int {
  if (std::abs(result - reference) > (big_o * std::numeric_limits<T>::epsilon())) {
    fmt::print(stderr, "error({}):\n  expected {:.18f}\n       got {:.18f}\n", label, reference, result);
    return -1;
  }
  return 0;
}

/// Computes the L2-norm of an `mdspan`.
template <class MdSpan>
  requires std::is_floating_point_v<typename MdSpan::value_type>
[[nodiscard]] auto l2_norm(MdSpan m) -> double {
  const auto ptr = m.data_handle();
  double sum     = 0.0;
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for reduction(+ : sum)
#endif
  for (size_t e = 0; e < m.size(); ++e) {
    const auto val = static_cast<double>(ptr[e]);
    sum += val * val;
  }
  return std::sqrt(sum);
}

/// Fills an `mdspan` with zeroes using parallel first-touch when OpenMP is enabled.
template <class MdSpan>
  requires std::is_floating_point_v<typename MdSpan::value_type>
auto fill_zeroes(MdSpan m) -> void {
  auto ptr = m.data_handle();
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t e = 0; e < m.size(); ++e) {
    ptr[e] = 0.0;
  }
}

/// Fills a 1D `mdspan` with values copied from another `mdspan` of identical extents.
template <class MdSpanSrc, class MdSpanDst>
  requires (1 == MdSpanSrc::rank()) && (1 == MdSpanDst::rank())
           && std::is_floating_point_v<typename MdSpanSrc::value_type>
           && std::is_floating_point_v<typename MdSpanDst::value_type>
auto fill_1d_copy(MdSpanDst dst, const MdSpanSrc src) -> void {
  assert(src.extent(0) == dst.extent(0));

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < dst.extent(0); ++i) {
    dst[i] = src[i];
  }
}

/// Fills a 2D `mdspan` with values copied from another `mdspan` of identical extents.
template <class MdSpanSrc, class MdSpanDst>
  requires IsMdSpan2D<MdSpanSrc> && IsMdSpan2D<MdSpanDst> && std::is_floating_point_v<typename MdSpanSrc::value_type>
           && std::is_floating_point_v<typename MdSpanDst::value_type>
auto fill_2d_copy(MdSpanDst dst, const MdSpanSrc src) -> void {
  assert(src.extent(0) == dst.extent(0));
  assert(src.extent(1) == dst.extent(1));

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < dst.extent(0); ++i) {
    for (size_t j = 0; j < dst.extent(1); ++j) {
      dst[i, j] = src[i, j];
    }
  }
}

/// Fills a 3D `mdspan` with values copied from another `mdspan` of identical extents.
template <class MdSpanSrc, class MdSpanDst>
  requires IsMdSpan3D<MdSpanSrc> && IsMdSpan3D<MdSpanDst> && std::is_floating_point_v<typename MdSpanSrc::value_type>
           && std::is_floating_point_v<typename MdSpanDst::value_type>
auto fill_3d_copy(MdSpanDst dst, const MdSpanSrc src) -> void {
  assert(src.extent(0) == dst.extent(0));
  assert(src.extent(1) == dst.extent(1));
  assert(src.extent(2) == dst.extent(2));

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t i = 0; i < dst.extent(0); ++i) {
    for (size_t j = 0; j < dst.extent(1); ++j) {
      for (size_t k = 0; k < dst.extent(2); ++k) {
        dst[i, j, k] = src[i, j, k];
      }
    }
  }
}

/// Fills a 1D `mdspan` with deterministic uniform random values in [0, 1) using parallel first-touch.
template <class MdSpan>
  requires std::is_floating_point_v<typename MdSpan::value_type> && (1 == MdSpan::rank())
auto fill_1d_uniform01(MdSpan m, ankerl::nanobench::Rng& rng) -> void {
  const std::uint64_t base_seed = rng();
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < m.extent(0); ++i) {
    ankerl::nanobench::Rng elem_rng(base_seed ^ (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
    m[i] = elem_rng.uniform01();
  }
}

/// Fills a 2D `mdspan` with deterministic uniform random values in [0, 1) using parallel first-touch.
template <class MdSpan>
  requires std::is_floating_point_v<typename MdSpan::value_type> && (2 == MdSpan::rank())
auto fill_2d_uniform01(MdSpan m, ankerl::nanobench::Rng& rng) -> void {
  const std::uint64_t base_seed = rng();
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < m.extent(0); ++i) {
    ankerl::nanobench::Rng row_rng(base_seed ^ (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
    for (size_t j = 0; j < m.extent(1); ++j) {
      m[i, j] = row_rng.uniform01();
    }
  }
}

/// Fills a 3D `mdspan` with deterministic uniform random values in [0, 1) using parallel first-touch.
template <class MdSpan>
  requires std::is_floating_point_v<typename MdSpan::value_type> && (3 == MdSpan::rank())
auto fill_3d_uniform01(MdSpan m, ankerl::nanobench::Rng& rng) -> void {
  const std::uint64_t base_seed = rng();
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < m.extent(0); ++i) {
    for (size_t j = 0; j < m.extent(1); ++j) {
      const auto slice_id
        = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(m.extent(1)) + static_cast<std::uint64_t>(j);
      ankerl::nanobench::Rng slice_rng(base_seed ^ (slice_id * 0x9e3779b97f4a7c15ULL));
      for (size_t k = 0; k < m.extent(2); ++k) {
        m[i, j, k] = slice_rng.uniform01();
      }
    }
  }
}

} // namespace benchmark_utils

#endif // INCLUDED_BENCHMARKS_UTILS
