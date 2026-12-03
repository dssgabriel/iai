// benchmarks/gemm.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include <fmt/core.h>
#include <iai/detail/native_tiled_reduce_policy.hpp>
#include <iai/md_reduce.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#include <omp.h>
#endif
#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
#include <cblas.h>
#endif

#include "utils.hpp"

using namespace std::chrono_literals;
using Type = double;
using Exts = std::dextents<size_t, 2>;

constexpr size_t TILE_I = LAYOUT_TILED_BENCH_GEMM_TILE_I;
constexpr size_t TILE_J = LAYOUT_TILED_BENCH_GEMM_TILE_J;
constexpr size_t TILE_K = LAYOUT_TILED_BENCH_GEMM_TILE_K;

namespace {

struct Config {
  std::uint64_t n_ = 512;
  std::string output_;
  std::string implementation_;
};

template <class MdSpanA, class MdSpanB, class MdSpanC>
  requires IsMdSpan2D<MdSpanA> && IsMdSpan2D<MdSpanB> && IsMdSpan2D<MdSpanC>
auto naive(const MdSpanA A, const MdSpanB B, MdSpanC C) -> void {
  assert(A.extent(1) == B.extent(0));
  assert(A.extent(0) == C.extent(0));
  assert(B.extent(1) == C.extent(1));

  const size_t M = A.extent(0);
  const size_t N = B.extent(1);
  const size_t O = A.extent(1);

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < M; ++i) {
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
    for (size_t j = 0; j < N; ++j) {
      C[i, j] = 0.0;
    }
    for (size_t k = 0; k < O; ++k) {
      const Type a = A[i, k];
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
      for (size_t j = 0; j < N; ++j) {
        C[i, j] += a * B[k, j];
      }
    }
  }
}

template <size_t TM, size_t TN, size_t TO, class MdSpanA, class MdSpanB, class MdSpanC>
  requires IsMdSpan2D<MdSpanA> && IsMdSpan2D<MdSpanB> && IsMdSpan2D<MdSpanC> && IsLayoutRight<MdSpanA>
           && IsLayoutRight<MdSpanB> && IsLayoutRight<MdSpanC>
auto loop_blocked(const MdSpanA A, const MdSpanB B, MdSpanC C) -> void {
  assert(A.extent(1) == B.extent(0));
  assert(A.extent(0) == C.extent(0));
  assert(B.extent(1) == C.extent(1));

  const size_t M = A.extent(0);
  const size_t N = B.extent(1);
  const size_t O = A.extent(1);

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t x = 0; x < M; x += TM) {
    const size_t i_end = std::min(x + TM, M);
    for (size_t y = 0; y < N; y += TN) {
      const size_t j_end = std::min(y + TN, N);
      for (size_t i = x; i < i_end; ++i) {
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t j = y; j < j_end; ++j) {
          C[i, j] = 0.0;
        }
      }
      for (size_t z = 0; z < O; z += TO) {
        const size_t k_end = std::min(z + TO, O);
        for (size_t i = x; i < i_end; ++i) {
          for (size_t k = z; k < k_end; ++k) {
            const Type a = A[i, k];
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
            for (size_t j = y; j < j_end; ++j) {
              C[i, j] += a * B[k, j];
            }
          }
        }
      }
    }
  }
}

template <size_t TM, size_t TN, size_t TO, class MdSpanA, class MdSpanB, class MdSpanC>
  requires IsMdSpan2D<MdSpanA> && IsMdSpan2D<MdSpanB> && IsMdSpan2D<MdSpanC>
auto loop_blocked_tiled(const MdSpanA A, const MdSpanB B, MdSpanC C) -> void {
  static_assert(std::is_same_v<typename MdSpanA::layout_type, layout_tiled::layout_rtr<TM, TO>>);
  static_assert(std::is_same_v<typename MdSpanB::layout_type, layout_tiled::layout_rtr<TO, TN>>);
  static_assert(std::is_same_v<typename MdSpanC::layout_type, layout_tiled::layout_rtr<TM, TN>>);

  assert(A.extent(1) == B.extent(0));
  assert(A.extent(0) == C.extent(0));
  assert(B.extent(1) == C.extent(1));

  using ATile = std::mdspan<Type, std::extents<size_t, TM, TO>, std::layout_right>;
  using BTile = std::mdspan<Type, std::extents<size_t, TO, TN>, std::layout_right>;
  using CTile = std::mdspan<Type, std::extents<size_t, TM, TN>, std::layout_right>;

  const size_t M = A.extent(0);
  const size_t N = B.extent(1);
  const size_t O = A.extent(1);

#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t x = 0; x < M; x += TM) {
    const size_t tx = std::min(TM, M - x);
    for (size_t y = 0; y < N; y += TN) {
      const size_t ty = std::min(TN, N - y);
      auto tC         = CTile(C.accessor().offset(C.data_handle(), C.mapping().tile_offset_outer(x, y)));
      for (size_t i = 0; i < tx; ++i) {
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t j = 0; j < ty; ++j) {
          tC[i, j] = 0.0;
        }
      }
      for (size_t z = 0; z < O; z += TO) {
        const size_t tz = std::min(TO, O - z);
        const auto tA   = ATile(A.accessor().offset(A.data_handle(), A.mapping().tile_offset_outer(x, z)));
        const auto tB   = BTile(B.accessor().offset(B.data_handle(), B.mapping().tile_offset_outer(z, y)));
        for (size_t i = 0; i < tx; ++i) {
          for (size_t k = 0; k < tz; ++k) {
            const Type a = tA[i, k];
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
            for (size_t j = 0; j < ty; ++j) {
              tC[i, j] += a * tB[k, j];
            }
          }
        }
      }
    }
  }
}

template <
  iai::detail::native_tiled_reduction_override Override = iai::detail::native_tiled_reduction_override::automatic,
  class MdSpanA,
  class MdSpanB,
  class MdSpanC>
  requires IsMdSpan2D<MdSpanA> && IsMdSpan2D<MdSpanB> && IsMdSpan2D<MdSpanC>
auto layout_aware_reduce(const MdSpanA A, const MdSpanB B, MdSpanC C) -> void {
  assert(A.extent(1) == B.extent(0));
  assert(A.extent(0) == C.extent(0));
  assert(B.extent(1) == C.extent(1));

  constexpr size_t I = 0;
  constexpr size_t J = 1;
  constexpr size_t K = 2;
  auto output        = iai::out<I, J>(C, Type{0});
  auto lhs           = iai::in<I, K>(A);
  auto rhs           = iai::in<K, J>(B);
  if constexpr (Override == iai::detail::native_tiled_reduction_override::automatic) {
    iai::md_reduce<K>(output, lhs, rhs, [](auto& result, auto lhs_value, auto rhs_value) -> void {
      result += lhs_value * rhs_value;
    });
  } else {
    auto updater = [](auto& result, auto lhs_value, auto rhs_value) -> void {
      result += lhs_value * rhs_value;
    };
    auto arguments = std::forward_as_tuple(output, lhs, rhs, updater);
    iai::detail::dispatch_native_tiled_reduce<iai::detail::axis_list<K>, Override>(
      arguments,
      std::index_sequence<0, 1>{}
    );
  }
}

#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
template <class MdSpanA, class MdSpanB, class MdSpanC>
  requires IsMdSpan2D<MdSpanA> && IsMdSpan2D<MdSpanB> && IsMdSpan2D<MdSpanC> && IsLayoutRight<MdSpanA>
           && IsLayoutRight<MdSpanB> && IsLayoutRight<MdSpanC>
auto blas(const MdSpanA A, const MdSpanB B, MdSpanC C) -> void {
  assert(A.extent(0) == C.extent(0));
  assert(A.extent(1) == B.extent(0));
  assert(B.extent(1) == C.extent(1));

  const int M            = static_cast<int>(A.extent(0));
  const int N            = static_cast<int>(B.extent(1));
  const int O            = static_cast<int>(A.extent(1));
  const double alpha     = 1.0;
  const double* A_handle = A.data_handle();
  const int lda          = static_cast<int>(A.stride(0));
  const double* B_handle = B.data_handle();
  const int ldb          = static_cast<int>(B.stride(0));
  const double beta      = 0.0;
  double* C_handle       = C.data_handle();
  const int ldc          = static_cast<int>(C.stride(0));

  cblas_dgemm(
    CblasRowMajor,
    CblasNoTrans,
    CblasNoTrans,
    M,
    N,
    O,
    alpha,
    A_handle,
    lda,
    B_handle,
    ldb,
    beta,
    C_handle,
    ldc
  );
}
#endif

auto run_bench(const Config& cfg) -> int {
  fmt::println(stderr, "GEMM tiled layout: I={} J={} K={}", TILE_I, TILE_J, TILE_K);
#if defined(LAYOUT_TILED_BENCH_OPENBLAS) && !defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  if (cfg.implementation_.empty() || cfg.implementation_ == "blas") {
    fmt::println(stderr, "OpenBLAS threads: {}", openblas_get_num_threads());
  }
#endif

  // Standard layout matrices
  auto rA = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto rB = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto rC = MemorySlice<Type>(cfg.n_ * cfg.n_);
#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  auto rC_ref = MemorySlice<Type>(cfg.n_ * cfg.n_);
#endif
  // Tiled layout matrices
  auto trA = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trB = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trC = MemorySlice<Type>(cfg.n_ * cfg.n_);

  // Associated mdspans
  auto mrA = std::mdspan<Type, Exts>(rA.get(), cfg.n_, cfg.n_);
  auto mrB = std::mdspan<Type, Exts>(rB.get(), cfg.n_, cfg.n_);
  auto mrC = std::mdspan<Type, Exts>(rC.get(), cfg.n_, cfg.n_);
#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  auto mrC_ref = std::mdspan<Type, Exts>(rC_ref.get(), cfg.n_, cfg.n_);
#endif
  auto mtrA = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_I, TILE_K>>(trA.get(), cfg.n_, cfg.n_);
  auto mtrB = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_K, TILE_J>>(trB.get(), cfg.n_, cfg.n_);
  auto mtrC = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_I, TILE_J>>(trC.get(), cfg.n_, cfg.n_);

  // Matrix initializations (parallel first-touch when OpenMP is enabled)
  ankerl::nanobench::Rng rng(42);
  benchmark_utils::fill_2d_uniform01(mrA, rng);
  benchmark_utils::fill_2d_uniform01(mrB, rng);
  benchmark_utils::fill_zeroes(mrC);
#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  benchmark_utils::fill_zeroes(mrC_ref);
#endif
  benchmark_utils::fill_2d_copy(mtrA, mrA);
  benchmark_utils::fill_2d_copy(mtrB, mrB);
  benchmark_utils::fill_zeroes(mtrC);

#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  const auto n       = static_cast<double>(cfg.n_);
  const double big_o = 2.0 * n * n * n;
  bool failed        = false;

  naive(mrA, mrB, mrC_ref);
  const double ref          = benchmark_utils::l2_norm(mrC_ref);
  const auto check_elements = [&](const auto& result, const char* name) -> int {
    for (size_t i = 0; i < cfg.n_; ++i) {
      for (size_t j = 0; j < cfg.n_; ++j) {
        const double expected = mrC_ref[i, j];
        if (!std::isfinite(result[i, j])
            || std::abs(result[i, j] - expected) > 1e-10 * std::max(1.0, std::abs(expected))) {
          fmt::println(stderr, "{} mismatch at ({}, {})", name, i, j);
          return 1;
        }
      }
    }
    return 0;
  };

#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
  blas(mrA, mrB, mrC);
  failed = failed || (0 != benchmark_utils::check(ref, benchmark_utils::l2_norm(mrC), "BLAS-R", big_o));
#endif

  loop_blocked<TILE_I, TILE_J, TILE_K>(mrA, mrB, mrC);
  failed = failed || (0 != benchmark_utils::check(ref, benchmark_utils::l2_norm(mrC), "LB-R", big_o));

  naive(mtrA, mtrB, mtrC);
  failed = failed || (0 != benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC), "N-RTR", big_o));

  loop_blocked_tiled<TILE_I, TILE_J, TILE_K>(mtrA, mtrB, mtrC);
  failed = failed || (0 != benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC), "LB-RTR", big_o));

  layout_aware_reduce(mtrA, mtrB, mtrC);
  failed = failed || (0 != check_elements(mtrC, "IAI-AUTO"));

  layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_complete_fragment>(mtrA, mtrB, mtrC);
  failed = failed || (0 != check_elements(mtrC, "IAI-COMPLETE"));

  layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_reduction_blocked_fragment>(
    mtrA,
    mtrB,
    mtrC
  );
  failed = failed || (0 != check_elements(mtrC, "IAI-BLOCKED"));

  layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_staged_fragment>(mtrA, mtrB, mtrC);
  failed = failed || (0 != check_elements(mtrC, "IAI-STAGED"));

  return failed ? 1 : 0;
#else
  ankerl::nanobench::Bench bs;
  bs.output(nullptr);
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
  bs.title(fmt::format("{0}x{0} {1}C tiles={2}x{3}x{4}", cfg.n_, omp_get_max_threads(), TILE_I, TILE_J, TILE_K))
    .timeUnit(1s, "s")
    .relative(true);
#else
  bs.title(fmt::format("{0}x{0} 1C tiles={1}x{2}x{3}", cfg.n_, TILE_I, TILE_J, TILE_K))
    .timeUnit(1s, "s")
    .relative(true);
#endif
  std::ostream* out_stream = &std::cout;
  std::ofstream file_stream;
  if (!cfg.output_.empty()) {
    file_stream.open(cfg.output_, std::ios::app | std::ios::binary);
    out_stream = &file_stream;
  }

  const auto selected = [&](const std::string_view implementation) -> bool {
    return cfg.implementation_.empty() || cfg.implementation_ == implementation;
  };

  if ((cfg.implementation_.empty() && cfg.n_ <= 4096) || cfg.implementation_ == "naive") {
    bs.run("N-R", [&]() -> void { naive(mrA, mrB, mrC); });
  }
#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
  if (selected("blas")) {
    bs.run("BLAS-R", [&]() -> void { blas(mrA, mrB, mrC); });
  }
#endif
  if ((cfg.implementation_.empty() && cfg.n_ <= 4096) || cfg.implementation_ == "lb") {
    bs.run("LB-R", [&]() -> void { loop_blocked<TILE_I, TILE_J, TILE_K>(mrA, mrB, mrC); });
  }
  if (selected("dt")) {
    bs.run("LB-RTR", [&]() -> void { loop_blocked_tiled<TILE_I, TILE_J, TILE_K>(mtrA, mtrB, mtrC); });
  }
  if (selected("iai-auto") || cfg.implementation_ == "reduce") {
    bs.run("IAI-AUTO-RTR", [&]() -> void { layout_aware_reduce(mtrA, mtrB, mtrC); });
  }
  if (selected("iai-complete")) {
    bs.run("IAI-COMPLETE-RTR", [&]() -> void {
      layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_complete_fragment>(mtrA, mtrB, mtrC);
    });
  }
  if (selected("iai-blocked")) {
    bs.run("IAI-BLOCKED-RTR", [&]() -> void {
      layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_reduction_blocked_fragment>(
        mtrA,
        mtrB,
        mtrC
      );
    });
  }
  if (selected("iai-staged")) {
    bs.run("IAI-STAGED-RTR", [&]() -> void {
      layout_aware_reduce<iai::detail::native_tiled_reduction_override::force_staged_fragment>(mtrA, mtrB, mtrC);
    });
  }

  bs.render(ankerl::nanobench::templates::csv(), *out_stream);
  file_stream.close();

  return 0;
#endif
}

} // namespace

auto main(int argc, char* argv[]) -> int {
  static std::string HELP_MSG = "Execute GEMM benchmark\n\n"
                                "Usage: layout_tiled.benchmarks.gemm [OPTIONS]\n\n"
                                "Options:\n"
                                "  -n, --size <SIZE>             Matrix size [default: 512]\n"
                                "  -i, --implementation <NAME>   Run one of: naive, lb, dt, iai-auto, iai-complete, "
                                "iai-blocked, iai-staged, blas\n"
                                "  -o, --output <FILENAME>       Output file name\n"
                                "  -h, --help                    Show this help\n";

  static constexpr std::array<option, 5> long_options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};

  Config cfg;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:i:o:h", long_options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n':
      cfg.n_ = std::stoul(optarg);
      if (0 == cfg.n_) {
        fmt::println(stderr, "error: matrix size must be a positive integer (got {})", optarg);
        return 1;
      }
      break;
    case 'i':
      cfg.implementation_ = optarg;
      if (cfg.implementation_ != "naive" && cfg.implementation_ != "lb" && cfg.implementation_ != "dt"
          && cfg.implementation_ != "reduce" && cfg.implementation_ != "iai-auto"
          && cfg.implementation_ != "iai-complete" && cfg.implementation_ != "iai-blocked"
          && cfg.implementation_ != "iai-staged" && cfg.implementation_ != "blas") {
        fmt::println(stderr, "error: unknown implementation '{}'", cfg.implementation_);
        return 1;
      }
      break;
    case 'o':
      cfg.output_ = optarg;
      break;
    case 'h':
      fmt::print("{}", HELP_MSG);
      return 0;
    default:
      fmt::print("{}", HELP_MSG);
      return 1;
    }
  }

  if (0 != cfg.n_ % TILE_I || 0 != cfg.n_ % TILE_J || 0 != cfg.n_ % TILE_K) {
    fmt::println(
      stderr,
      "error: matrix size must be divisible by all instantiated tile extents ({}, {}, {}) (got {})",
      TILE_I,
      TILE_J,
      TILE_K,
      cfg.n_
    );
    return 1;
  }
#if !defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
  if (cfg.implementation_ == "blas") {
    fmt::println(stderr, "error: this build has no BLAS support");
    return 1;
  }
#endif

  return run_bench(cfg);
}
