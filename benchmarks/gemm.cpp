// benchmarks/gemm.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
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

#include <fmt/core.h>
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

constexpr size_t TILE_L1 = 32;
constexpr size_t TILE_L2 = 128;

namespace {

struct Config {
  std::uint64_t n_ = 512;
  std::string output_;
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
  // Standard layout matrices
  auto rA = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto rB = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto rC = MemorySlice<Type>(cfg.n_ * cfg.n_);
  // Tiled layout matrices (L1 tiles)
  auto trA_l1 = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trB_l1 = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trC_l1 = MemorySlice<Type>(cfg.n_ * cfg.n_);
  // Tiled layout matrices (L2 tiles)
  auto trA_l2 = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trB_l2 = MemorySlice<Type>(cfg.n_ * cfg.n_);
  auto trC_l2 = MemorySlice<Type>(cfg.n_ * cfg.n_);

  // Associated mdspans
  auto mrA     = std::mdspan<Type, Exts>(rA.get(), cfg.n_, cfg.n_);
  auto mrB     = std::mdspan<Type, Exts>(rB.get(), cfg.n_, cfg.n_);
  auto mrC     = std::mdspan<Type, Exts>(rC.get(), cfg.n_, cfg.n_);
  auto mtrA_l1 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1>>(trA_l1.get(), cfg.n_, cfg.n_);
  auto mtrB_l1 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1>>(trB_l1.get(), cfg.n_, cfg.n_);
  auto mtrC_l1 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L1, TILE_L1>>(trC_l1.get(), cfg.n_, cfg.n_);
  auto mtrA_l2 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(trA_l2.get(), cfg.n_, cfg.n_);
  auto mtrB_l2 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(trB_l2.get(), cfg.n_, cfg.n_);
  auto mtrC_l2 = std::mdspan<Type, Exts, layout_tiled::layout_rtr<TILE_L2, TILE_L2>>(trC_l2.get(), cfg.n_, cfg.n_);

  // Matrix initializations (parallel first-touch when OpenMP is enabled)
  ankerl::nanobench::Rng rng(42);
  benchmark_utils::fill_2d_uniform01(mrA, rng);
  benchmark_utils::fill_2d_uniform01(mrB, rng);
  benchmark_utils::fill_zeroes(mrC);
  benchmark_utils::fill_2d_copy(mtrA_l1, mrA);
  benchmark_utils::fill_2d_copy(mtrB_l1, mrB);
  benchmark_utils::fill_zeroes(mtrC_l1);
  benchmark_utils::fill_2d_copy(mtrA_l2, mrA);
  benchmark_utils::fill_2d_copy(mtrB_l2, mrB);
  benchmark_utils::fill_zeroes(mtrC_l2);

#if defined(LAYOUT_TILED_BENCH_ENABLE_CHECKS)
  const auto n       = static_cast<double>(cfg.n_);
  const double big_o = 2.0 * n * n * n;
  int res            = 0;

  naive(mrA, mrB, mrC);
  const double ref = benchmark_utils::l2_norm(mrC);

#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
  blas(mrA, mrB, mrC);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mrC), "BLAS-R", big_o);
#endif

  loop_blocked<TILE_L1, TILE_L1, TILE_L1>(mrA, mrB, mrC);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mrC), "LB-R-L1", big_o);
  loop_blocked<TILE_L2, TILE_L2, TILE_L2>(mrA, mrB, mrC);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mrC), "LB-R-L2", big_o);

  naive(mtrA_l1, mtrB_l1, mtrC_l1);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC_l1), "N-RTR-L1", big_o);
  naive(mtrA_l2, mtrB_l2, mtrC_l2);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC_l2), "N-RTR-L2", big_o);

  loop_blocked_tiled<TILE_L1, TILE_L1, TILE_L1>(mtrA_l1, mtrB_l1, mtrC_l1);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC_l1), "LB-RTR-L1", big_o);
  loop_blocked_tiled<TILE_L2, TILE_L2, TILE_L2>(mtrA_l2, mtrB_l2, mtrC_l2);
  res |= benchmark_utils::check(ref, benchmark_utils::l2_norm(mtrC_l2), "LB-RTR-L2", big_o);

  return res;
#else
  ankerl::nanobench::Bench bs;
  bs.output(nullptr);
#if defined(LAYOUT_TILED_BENCH_ENABLE_OMP)
  bs.title(fmt::format("{0}x{0} {1}C", cfg.n_, omp_get_max_threads())).timeUnit(1s, "s").relative(true);
#else
  bs.title(fmt::format("{0}x{0} 1C", cfg.n_)).timeUnit(1s, "s").relative(true);
#endif
  std::ostream* out_stream = &std::cout;
  std::ofstream file_stream;
  if (!cfg.output_.empty()) {
    file_stream.open(cfg.output_, std::ios::app | std::ios::binary);
    out_stream = &file_stream;
  }

  bs.run("N-R", [&]() -> void { naive(mrA, mrB, mrC); });
#if defined(LAYOUT_TILED_BENCH_ENABLE_BLAS)
  bs.run("BLAS-R", [&]() -> void { blas(mrA, mrB, mrC); });
#endif
  bs.run("LB-R-L1", [&]() -> void { loop_blocked<TILE_L1, TILE_L1, TILE_L1>(mrA, mrB, mrC); });
  bs.run("LB-R-L2", [&]() -> void { loop_blocked<TILE_L2, TILE_L2, TILE_L2>(mrA, mrB, mrC); });
  bs.run("N-RTR-L1", [&]() -> void { naive(mtrA_l1, mtrB_l1, mtrC_l1); });
  bs.run("N-RTR-L2", [&]() -> void { naive(mtrA_l2, mtrB_l2, mtrC_l2); });
  bs.run("LB-RTR-L1", [&]() -> void { loop_blocked_tiled<TILE_L1, TILE_L1, TILE_L1>(mtrA_l1, mtrB_l1, mtrC_l1); });
  bs.run("LB-RTR-L2", [&]() -> void { loop_blocked_tiled<TILE_L2, TILE_L2, TILE_L2>(mtrA_l2, mtrB_l2, mtrC_l2); });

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
                                "  -o, --output <FILENAME>       Output file name\n"
                                "  -h, --help                    Show this help\n";

  static constexpr std::array<option, 4> long_options{{
    {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
    {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
    {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
    {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
  }};

  Config cfg;
  int opt{};
  while ((opt = getopt_long(argc, argv, "n:o:h", long_options.data(), nullptr)) != -1) {
    switch (opt) {
    case 'n':
      cfg.n_ = std::stoul(optarg);
      if (0 == cfg.n_) {
        fmt::println(stderr, "error: matrix size must be a positive integer (got {})", optarg);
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

  if (0 != cfg.n_ % TILE_L1 || 0 != cfg.n_ % TILE_L2) {
    fmt::println(
      stderr,
      "error: matrix size must be divisible by the tile extents {} and {} (got {})",
      TILE_L1,
      TILE_L2,
      cfg.n_
    );
    return 1;
  }

  return run_bench(cfg);
}
