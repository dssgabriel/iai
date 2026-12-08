// benchmarks/md_copy.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <fstream>
#include <iostream>
#include <limits>
#include <print>
#include <string>
#include <string_view>
#include <utility>

#include <iai/md_copy.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(IAI_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

#include "utils.hpp"

using namespace std::chrono_literals;
using Type   = double;
using Exts2D = std::dextents<size_t, 2>;
using Exts3D = std::dextents<size_t, 3>;
using Exts4D = std::dextents<size_t, 4>;

namespace {

constexpr size_t AX_I = 0;
constexpr size_t AX_J = 1;
constexpr size_t AX_K = 2;
constexpr size_t AX_B = 0;
constexpr size_t AX_C = 1;
constexpr size_t AX_H = 2;
constexpr size_t AX_W = 3;

constexpr size_t GEMM_TI = 64;
constexpr size_t GEMM_TJ = 32;
constexpr size_t STEN_T0 = 4;
constexpr size_t STEN_T1 = 4;
constexpr size_t STEN_T2 = 8;
constexpr size_t TR_BLK  = 32;

struct Config {
  std::uint64_t rows_         = 384;
  std::uint64_t cols_         = 384;
  std::uint64_t n3d_          = 64;
  bool rows_set_              = false;
  std::string kernel_         = "all";
  std::string implementation_ = "all";
  std::string output_;
};

#if !defined(IAI_BENCH_ENABLE_CHECKS)
auto thread_count() noexcept -> int {
#if defined(IAI_BENCH_ENABLE_OMP)
  return omp_get_max_threads();
#else
  return 1;
#endif
}
#endif

auto stream_copy(Type* __restrict dst, const Type* __restrict src, const size_t count) noexcept -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = src[i];
  }
}

auto bulk_memcpy_baseline(Type* dst, const Type* src, const size_t count) noexcept -> void {
  if (count == 0 || dst == src) {
    return;
  }
#if defined(IAI_BENCH_ENABLE_OMP)
  constexpr size_t min_bytes = size_t{256} * 1024;
  if (count * sizeof(Type) >= min_bytes) {
#pragma omp parallel
    {
      const auto tid      = static_cast<size_t>(omp_get_thread_num());
      const auto nthreads = static_cast<size_t>(omp_get_num_threads());
      const size_t chunk  = (count + nthreads - 1) / nthreads;
      const size_t begin  = std::min(count, tid * chunk);
      const size_t end    = std::min(count, begin + chunk);
      if (begin < end) {
        std::memcpy(dst + begin, src + begin, (end - begin) * sizeof(Type));
      }
    }
    return;
  }
#endif
  std::memcpy(dst, src, count * sizeof(Type));
}

template <class DstSpan, class SrcSpan>
auto naive_copy_2d(DstSpan dst, const SrcSpan src) -> void {
  const size_t M = dst.extent(0);
  const size_t N = dst.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      dst[i, j] = src[i, j];
    }
  }
}

template <class DstSpan, class SrcSpan>
auto naive_copy_3d(DstSpan dst, const SrcSpan src) -> void {
  const size_t D0 = dst.extent(0);
  const size_t D1 = dst.extent(1);
  const size_t D2 = dst.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < D0; ++i) {
    for (size_t j = 0; j < D1; ++j) {
      for (size_t k = 0; k < D2; ++k) {
        dst[i, j, k] = src[i, j, k];
      }
    }
  }
}

template <size_t TM, size_t TN, class DstSpan, class SrcSpan>
auto hand_pack_2d(DstSpan dst, const SrcSpan src) -> void {
  const size_t M = dst.extent(0);
  const size_t N = dst.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t ti = 0; ti < M; ti += TM) {
    for (size_t tj = 0; tj < N; tj += TN) {
      auto* const dst_tile = dst.data_handle() + dst.mapping().tile_offset_outer(ti, tj);
      for (size_t li = 0; li < TM; ++li) {
        const auto* const src_row = src.data_handle() + (ti + li) * N + tj;
        auto* const dst_row       = dst_tile + li * TN;
        for (size_t lj = 0; lj < TN; ++lj) {
          dst_row[lj] = src_row[lj];
        }
      }
    }
  }
}

template <size_t TM, size_t TN, class DstSpan, class SrcSpan>
auto hand_unpack_2d(DstSpan dst, const SrcSpan src) -> void {
  const size_t M = dst.extent(0);
  const size_t N = dst.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t ti = 0; ti < M; ti += TM) {
    for (size_t tj = 0; tj < N; tj += TN) {
      const auto* const src_tile = src.data_handle() + src.mapping().tile_offset_outer(ti, tj);
      for (size_t li = 0; li < TM; ++li) {
        const auto* const src_row = src_tile + li * TN;
        auto* const dst_row       = dst.data_handle() + (ti + li) * N + tj;
        for (size_t lj = 0; lj < TN; ++lj) {
          dst_row[lj] = src_row[lj];
        }
      }
    }
  }
}

template <size_t T0, size_t T1, size_t T2, class DstSpan, class SrcSpan>
auto hand_pack_3d(DstSpan dst, const SrcSpan src) -> void {
  const size_t D0 = dst.extent(0);
  const size_t D1 = dst.extent(1);
  const size_t D2 = dst.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t t0 = 0; t0 < D0; t0 += T0) {
    for (size_t t1 = 0; t1 < D1; t1 += T1) {
      for (size_t t2 = 0; t2 < D2; t2 += T2) {
        auto* const dst_tile = dst.data_handle() + dst.mapping().tile_offset_outer(t0, t1, t2);
        for (size_t l0 = 0; l0 < T0; ++l0) {
          for (size_t l1 = 0; l1 < T1; ++l1) {
            const auto* const src_row = src.data_handle() + ((t0 + l0) * D1 + (t1 + l1)) * D2 + t2;
            auto* const dst_row       = dst_tile + (l0 * T1 + l1) * T2;
            for (size_t l2 = 0; l2 < T2; ++l2) {
              dst_row[l2] = src_row[l2];
            }
          }
        }
      }
    }
  }
}

template <size_t T0, size_t T1, size_t T2, class DstSpan, class SrcSpan>
auto hand_unpack_3d(DstSpan dst, const SrcSpan src) -> void {
  const size_t D0 = dst.extent(0);
  const size_t D1 = dst.extent(1);
  const size_t D2 = dst.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t t0 = 0; t0 < D0; t0 += T0) {
    for (size_t t1 = 0; t1 < D1; t1 += T1) {
      for (size_t t2 = 0; t2 < D2; t2 += T2) {
        const auto* const src_tile = src.data_handle() + src.mapping().tile_offset_outer(t0, t1, t2);
        for (size_t l0 = 0; l0 < T0; ++l0) {
          for (size_t l1 = 0; l1 < T1; ++l1) {
            const auto* const src_row = src_tile + (l0 * T1 + l1) * T2;
            auto* const dst_row       = dst.data_handle() + ((t0 + l0) * D1 + (t1 + l1)) * D2 + t2;
            for (size_t l2 = 0; l2 < T2; ++l2) {
              dst_row[l2] = src_row[l2];
            }
          }
        }
      }
    }
  }
}

template <class DstSpan, class SrcSpan>
auto naive_transpose_2d(DstSpan dst, const SrcSpan src) -> void {
  const size_t M = src.extent(0);
  const size_t N = src.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t j = 0; j < N; ++j) {
    for (size_t i = 0; i < M; ++i) {
      dst[j, i] = src[i, j];
    }
  }
}

template <size_t B, class DstSpan, class SrcSpan>
auto hand_blocked_transpose_2d(DstSpan dst, const SrcSpan src) -> void {
  const size_t M = src.extent(0);
  const size_t N = src.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t j0 = 0; j0 < N; j0 += B) {
    for (size_t i0 = 0; i0 < M; i0 += B) {
      const size_t j_end = std::min(j0 + B, N);
      const size_t i_end = std::min(i0 + B, M);
      for (size_t j = j0; j < j_end; ++j) {
        for (size_t i = i0; i < i_end; ++i) {
          dst[j, i] = src[i, j];
        }
      }
    }
  }
}

template <class DstSpan, class SrcSpan>
auto naive_perm_3d_kij(DstSpan dst, const SrcSpan src) -> void {
  const size_t D0 = src.extent(0);
  const size_t D1 = src.extent(1);
  const size_t D2 = src.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t k = 0; k < D2; ++k) {
    for (size_t i = 0; i < D0; ++i) {
      for (size_t j = 0; j < D1; ++j) {
        dst[k, i, j] = src[i, j, k];
      }
    }
  }
}

template <size_t B, class DstSpan, class SrcSpan>
auto hand_blocked_perm_3d_kij(DstSpan dst, const SrcSpan src) -> void {
  const size_t D0 = src.extent(0);
  const size_t D1 = src.extent(1);
  const size_t D2 = src.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t i = 0; i < D0; ++i) {
    for (size_t k0 = 0; k0 < D2; k0 += B) {
      for (size_t j0 = 0; j0 < D1; j0 += B) {
        const size_t k_end = std::min(k0 + B, D2);
        const size_t j_end = std::min(j0 + B, D1);
        for (size_t k = k0; k < k_end; ++k) {
          for (size_t j = j0; j < j_end; ++j) {
            dst[k, i, j] = src[i, j, k];
          }
        }
      }
    }
  }
}

template <class DstSpan, class SrcSpan>
auto naive_nchw_to_nhwc(DstSpan dst, const SrcSpan src) -> void {
  const size_t B = src.extent(0);
  const size_t C = src.extent(1);
  const size_t H = src.extent(2);
  const size_t W = src.extent(3);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t b = 0; b < B; ++b) {
    for (size_t h = 0; h < H; ++h) {
      for (size_t w = 0; w < W; ++w) {
        for (size_t c = 0; c < C; ++c) {
          dst[b, h, w, c] = src[b, c, h, w];
        }
      }
    }
  }
}

template <class DstSpan, class SrcSpan>
auto naive_nhwc_to_nchw(DstSpan dst, const SrcSpan src) -> void {
  const size_t B = src.extent(0);
  const size_t H = src.extent(1);
  const size_t W = src.extent(2);
  const size_t C = src.extent(3);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t b = 0; b < B; ++b) {
    for (size_t c = 0; c < C; ++c) {
      for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
          dst[b, c, h, w] = src[b, h, w, c];
        }
      }
    }
  }
}

#if !defined(IAI_BENCH_ENABLE_CHECKS)
auto render_bench(ankerl::nanobench::Bench& bs, const Config& cfg) -> int {
  if (cfg.output_.empty()) {
    bs.render(ankerl::nanobench::templates::csv(), std::cout);
    return 0;
  }
  std::ofstream stream(cfg.output_, std::ios::app | std::ios::binary);
  if (!stream) {
    std::println(stderr, "error: cannot open output file '{}'", cfg.output_);
    return 1;
  }
  bs.render(ankerl::nanobench::templates::csv(), stream);
  if (!stream) {
    std::println(stderr, "error: cannot write output file '{}'", cfg.output_);
    return 1;
  }
  return 0;
}

auto make_bench(const std::string& title) -> ankerl::nanobench::Bench {
  ankerl::nanobench::Bench bs;
  bs.output(nullptr).title(title).timeUnit(1s, "s").relative(true).epochs(11).minEpochTime(50ms).warmup(3);
  return bs;
}
#endif

auto should_run_kernel(const Config& cfg, std::string_view name) noexcept -> bool {
  return cfg.kernel_ == "all" || cfg.kernel_ == name;
}

auto should_run_impl(const Config& cfg, std::string_view label) noexcept -> bool {
  return cfg.implementation_ == "all" || cfg.implementation_ == label;
}

// ---------------------------------------------------------------------------
// Kernel 1: Identical dense copy (STREAM Copy ceiling)
// ---------------------------------------------------------------------------

auto bench_dense(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % GEMM_TI != 0 || N % GEMM_TJ != 0) {
    std::println(stderr, "error(dense): rows must be multiple of {} and cols multiple of {}", GEMM_TI, GEMM_TJ);
    return 1;
  }

  const size_t total = M * N;
  auto src_r_mem     = MemorySlice<Type>(total);
  auto dst_r_mem     = MemorySlice<Type>(total);
  auto src_t_mem     = MemorySlice<Type>(total);
  auto dst_t_mem     = MemorySlice<Type>(total);

  auto src_r = std::mdspan<Type, Exts2D>(src_r_mem.get(), M, N);
  auto dst_r = std::mdspan<Type, Exts2D>(dst_r_mem.get(), M, N);
  auto src_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<GEMM_TI, GEMM_TJ>>(src_t_mem.get(), M, N);
  auto dst_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<GEMM_TI, GEMM_TJ>>(dst_t_mem.get(), M, N);

  ankerl::nanobench::Rng rng(42);
  benchmark_utils::fill_2d_uniform01(src_r, rng);
  benchmark_utils::fill_zeroes(dst_r);
  benchmark_utils::fill_2d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_t);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (dst[i, j] != src_r[i, j]) {
          std::println(stderr, "error(dense/{}): [{},{}] mismatch", label, i, j);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "dense/{}: passed ({}x{})", label, M, N);
  };
  test("STREAM-COPY", dst_r, [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  test("MEMCPY", dst_r, [&]() -> void { bulk_memcpy_baseline(dst_r.data_handle(), src_r.data_handle(), total); });
  test("N-R", dst_r, [&]() -> void { naive_copy_2d(dst_r, src_r); });
  test("N-RTR", dst_t, [&]() -> void { naive_copy_2d(dst_t, src_t); });
  test("IAI-R", dst_r, [&]() -> void { iai::md_copy(dst_r, src_r); });
  test("IAI-RTR", dst_t, [&]() -> void { iai::md_copy(dst_t, src_t); });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("dense {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  run("MEMCPY", [&]() -> void { bulk_memcpy_baseline(dst_r.data_handle(), src_r.data_handle(), total); });
  run("N-R", [&]() -> void { naive_copy_2d(dst_r, src_r); });
  run("N-RTR", [&]() -> void { naive_copy_2d(dst_t, src_t); });
  run("IAI-R", [&]() -> void { iai::md_copy(dst_r, src_r); });
  run("IAI-RTR", [&]() -> void { iai::md_copy(dst_t, src_t); });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: 2D Pack / Unpack (layout_right <-> layout_rtr<64, 32>)
// ---------------------------------------------------------------------------

auto bench_pack2d(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % GEMM_TI != 0 || N % GEMM_TJ != 0) {
    std::println(stderr, "error(pack2d): rows must be multiple of {} and cols multiple of {}", GEMM_TI, GEMM_TJ);
    return 1;
  }

  const size_t total = M * N;
  auto src_r_mem     = MemorySlice<Type>(total);
  auto dst_r_mem     = MemorySlice<Type>(total);
  auto src_t_mem     = MemorySlice<Type>(total);
  auto dst_t_mem     = MemorySlice<Type>(total);

  auto src_r = std::mdspan<Type, Exts2D>(src_r_mem.get(), M, N);
  auto dst_r = std::mdspan<Type, Exts2D>(dst_r_mem.get(), M, N);
  auto src_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<GEMM_TI, GEMM_TJ>>(src_t_mem.get(), M, N);
  auto dst_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<GEMM_TI, GEMM_TJ>>(dst_t_mem.get(), M, N);

  ankerl::nanobench::Rng rng(43);
  benchmark_utils::fill_2d_uniform01(src_r, rng);
  benchmark_utils::fill_zeroes(dst_r);
  benchmark_utils::fill_2d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_t);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (dst[i, j] != src_r[i, j]) {
          std::println(stderr, "error(pack2d/{}): [{},{}] mismatch", label, i, j);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "pack2d/{}: passed ({}x{})", label, M, N);
  };
  test("STREAM-COPY", dst_r, [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  test("N-PACK", dst_t, [&]() -> void { naive_copy_2d(dst_t, src_r); });
  test("HB-PACK", dst_t, [&]() -> void { hand_pack_2d<GEMM_TI, GEMM_TJ>(dst_t, src_r); });
  test("IAI-PACK", dst_t, [&]() -> void { iai::md_copy(dst_t, src_r); });
  test("N-UNPACK", dst_r, [&]() -> void { naive_copy_2d(dst_r, src_t); });
  test("HB-UNPACK", dst_r, [&]() -> void { hand_unpack_2d<GEMM_TI, GEMM_TJ>(dst_r, src_t); });
  test("IAI-UNPACK", dst_r, [&]() -> void { iai::md_copy(dst_r, src_t); });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("pack2d {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  run("N-PACK", [&]() -> void { naive_copy_2d(dst_t, src_r); });
  run("HB-PACK", [&]() -> void { hand_pack_2d<GEMM_TI, GEMM_TJ>(dst_t, src_r); });
  run("IAI-PACK", [&]() -> void { iai::md_copy(dst_t, src_r); });
  run("N-UNPACK", [&]() -> void { naive_copy_2d(dst_r, src_t); });
  run("HB-UNPACK", [&]() -> void { hand_unpack_2d<GEMM_TI, GEMM_TJ>(dst_r, src_t); });
  run("IAI-UNPACK", [&]() -> void { iai::md_copy(dst_r, src_t); });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: 3D Pack / Unpack (layout_right <-> layout_rtr<4, 4, 8>)
// ---------------------------------------------------------------------------

auto bench_pack3d(const Config& cfg) -> int {
  const auto D = static_cast<size_t>(cfg.n3d_);
  if (D % STEN_T2 != 0) {
    std::println(stderr, "error(pack3d): n3d must be multiple of {}", STEN_T2);
    return 1;
  }

  const size_t total = D * D * D;
  auto src_r_mem     = MemorySlice<Type>(total);
  auto dst_r_mem     = MemorySlice<Type>(total);
  auto src_t_mem     = MemorySlice<Type>(total);
  auto dst_t_mem     = MemorySlice<Type>(total);

  auto src_r = std::mdspan<Type, Exts3D>(src_r_mem.get(), D, D, D);
  auto dst_r = std::mdspan<Type, Exts3D>(dst_r_mem.get(), D, D, D);
  auto src_t
    = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(src_t_mem.get(), D, D, D);
  auto dst_t
    = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(dst_t_mem.get(), D, D, D);

  ankerl::nanobench::Rng rng(44);
  benchmark_utils::fill_3d_uniform01(src_r, rng);
  benchmark_utils::fill_zeroes(dst_r);
  benchmark_utils::fill_3d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_t);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < D; ++i) {
      for (size_t j = 0; j < D; ++j) {
        for (size_t k = 0; k < D; ++k) {
          if (dst[i, j, k] != src_r[i, j, k]) {
            std::println(stderr, "error(pack3d/{}): [{},{},{}] mismatch", label, i, j, k);
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "pack3d/{}: passed ({}x{}x{})", label, D, D, D);
  };
  test("STREAM-COPY", dst_r, [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  test("N-PACK-3D", dst_t, [&]() -> void { naive_copy_3d(dst_t, src_r); });
  test("HB-PACK-3D", dst_t, [&]() -> void { hand_pack_3d<STEN_T0, STEN_T1, STEN_T2>(dst_t, src_r); });
  test("IAI-PACK-3D", dst_t, [&]() -> void { iai::md_copy(dst_t, src_r); });
  test("N-UNPACK-3D", dst_r, [&]() -> void { naive_copy_3d(dst_r, src_t); });
  test("HB-UNPACK-3D", dst_r, [&]() -> void { hand_unpack_3d<STEN_T0, STEN_T1, STEN_T2>(dst_r, src_t); });
  test("IAI-UNPACK-3D", dst_r, [&]() -> void { iai::md_copy(dst_r, src_t); });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs        = make_bench(std::format("pack3d {}x{}x{} ({}B) {}C", D, D, D, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  run("N-PACK-3D", [&]() -> void { naive_copy_3d(dst_t, src_r); });
  run("HB-PACK-3D", [&]() -> void { hand_pack_3d<STEN_T0, STEN_T1, STEN_T2>(dst_t, src_r); });
  run("IAI-PACK-3D", [&]() -> void { iai::md_copy(dst_t, src_r); });
  run("N-UNPACK-3D", [&]() -> void { naive_copy_3d(dst_r, src_t); });
  run("HB-UNPACK-3D", [&]() -> void { hand_unpack_3d<STEN_T0, STEN_T1, STEN_T2>(dst_r, src_t); });
  run("IAI-UNPACK-3D", [&]() -> void { iai::md_copy(dst_r, src_t); });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 4: Non-divisible Retiling (<8,12> -> <12,8>, <4,6> -> ltl<6,4>)
// ---------------------------------------------------------------------------

auto bench_retile(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % 24 != 0 || N % 24 != 0) {
    std::println(stderr, "error(retile): rows and cols must be multiples of 24");
    return 1;
  }

  const size_t total = M * N;
  auto ref_mem       = MemorySlice<Type>(total);
  auto s812_mem      = MemorySlice<Type>(total);
  auto d128_mem      = MemorySlice<Type>(total);
  auto s46_mem       = MemorySlice<Type>(total);
  auto d64_mem       = MemorySlice<Type>(total);

  auto ref  = std::mdspan<Type, Exts2D>(ref_mem.get(), M, N);
  auto s812 = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<8, 12>>(s812_mem.get(), M, N);
  auto d128 = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<12, 8>>(d128_mem.get(), M, N);
  auto s46  = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<4, 6>>(s46_mem.get(), M, N);
  auto d64  = std::mdspan<Type, Exts2D, layout_tiled::layout_ltl<6, 4>>(d64_mem.get(), M, N);

  ankerl::nanobench::Rng rng(45);
  benchmark_utils::fill_2d_uniform01(ref, rng);
  benchmark_utils::fill_2d_copy(s812, ref);
  benchmark_utils::fill_zeroes(d128);
  benchmark_utils::fill_2d_copy(s46, ref);
  benchmark_utils::fill_zeroes(d64);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (dst[i, j] != ref[i, j]) {
          std::println(stderr, "error(retile/{}): [{},{}] mismatch", label, i, j);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "retile/{}: passed ({}x{})", label, M, N);
  };
  test("N-8x12-TO-12x8", d128, [&]() -> void { naive_copy_2d(d128, s812); });
  test("IAI-8x12-TO-12x8", d128, [&]() -> void { iai::md_copy(d128, s812); });
  test("N-4x6-TO-LTL6x4", d64, [&]() -> void { naive_copy_2d(d64, s46); });
  test("IAI-4x6-TO-LTL6x4", d64, [&]() -> void { iai::md_copy(d64, s46); });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("retile {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(d128.data_handle(), s812.data_handle(), total); });
  run("N-8x12-TO-12x8", [&]() -> void { naive_copy_2d(d128, s812); });
  run("IAI-8x12-TO-12x8", [&]() -> void { iai::md_copy(d128, s812); });
  run("N-4x6-TO-LTL6x4", [&]() -> void { naive_copy_2d(d64, s46); });
  run("IAI-4x6-TO-LTL6x4", [&]() -> void { iai::md_copy(d64, s46); });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 5: 2D Out-of-Place Transpose
// ---------------------------------------------------------------------------

auto bench_transpose(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % TR_BLK != 0 || N % TR_BLK != 0) {
    std::println(stderr, "error(transpose): rows and cols must be multiples of {}", TR_BLK);
    return 1;
  }

  const size_t total = M * N;
  auto src_r_mem     = MemorySlice<Type>(total);
  auto dst_r_mem     = MemorySlice<Type>(total);
  auto dst_l_mem     = MemorySlice<Type>(total);
  auto src_t_mem     = MemorySlice<Type>(total);
  auto dst_t_mem     = MemorySlice<Type>(total);

  auto src_r = std::mdspan<Type, Exts2D>(src_r_mem.get(), M, N);
  auto dst_r = std::mdspan<Type, Exts2D>(dst_r_mem.get(), N, M);
  auto dst_l = std::mdspan<Type, Exts2D, std::layout_left>(dst_l_mem.get(), M, N);
  auto src_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TR_BLK, TR_BLK>>(src_t_mem.get(), M, N);
  auto dst_t = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TR_BLK, TR_BLK>>(dst_t_mem.get(), N, M);

  ankerl::nanobench::Rng rng(46);
  benchmark_utils::fill_2d_uniform01(src_r, rng);
  benchmark_utils::fill_zeroes(dst_r);
  benchmark_utils::fill_zeroes(dst_l);
  benchmark_utils::fill_2d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_t);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result         = 0;
  const auto test_tr = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (dst[j, i] != src_r[i, j]) {
          std::println(stderr, "error(transpose/{}): [{},{}] mismatch", label, j, i);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "transpose/{}: passed ({}x{})", label, M, N);
  };
  test_tr("N-TR-R", dst_r, [&]() -> void { naive_transpose_2d(dst_r, src_r); });
  test_tr("HB-TR-R", dst_r, [&]() -> void { hand_blocked_transpose_2d<TR_BLK>(dst_r, src_r); });
  test_tr("IAI-TR-R", dst_r, [&]() -> void { iai::md_copy(iai::out<AX_J, AX_I>(dst_r), iai::in<AX_I, AX_J>(src_r)); });
  test_tr("N-TR-RTR", dst_t, [&]() -> void { naive_transpose_2d(dst_t, src_t); });
  test_tr("IAI-TR-RTR", dst_t, [&]() -> void {
    iai::md_copy(iai::out<AX_J, AX_I>(dst_t), iai::in<AX_I, AX_J>(src_t));
  });

  if (should_run_impl(cfg, "IAI-R-TO-L")) {
    benchmark_utils::fill_zeroes(dst_l);
    iai::md_copy(dst_l, src_r);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (dst_l[i, j] != src_r[i, j]) {
          std::println(stderr, "error(transpose/IAI-R-TO-L): [{},{}] mismatch", i, j);
          return 1;
        }
      }
    }
    std::println(stderr, "transpose/IAI-R-TO-L: passed ({}x{})", M, N);
  }
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("transpose {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  run("N-TR-R", [&]() -> void { naive_transpose_2d(dst_r, src_r); });
  run("HB-TR-R", [&]() -> void { hand_blocked_transpose_2d<TR_BLK>(dst_r, src_r); });
  run("IAI-TR-R", [&]() -> void { iai::md_copy(iai::out<AX_J, AX_I>(dst_r), iai::in<AX_I, AX_J>(src_r)); });
  run("IAI-R-TO-L", [&]() -> void { iai::md_copy(dst_l, src_r); });
  run("N-TR-RTR", [&]() -> void { naive_transpose_2d(dst_t, src_t); });
  run("IAI-TR-RTR", [&]() -> void { iai::md_copy(iai::out<AX_J, AX_I>(dst_t), iai::in<AX_I, AX_J>(src_t)); });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 6: 3D Tensor Permutation (i,j,k) -> (k,i,j)
// ---------------------------------------------------------------------------

auto bench_perm3d(const Config& cfg) -> int {
  const auto D = static_cast<size_t>(cfg.n3d_);
  if (D % STEN_T2 != 0) {
    std::println(stderr, "error(perm3d): n3d must be multiple of {}", STEN_T2);
    return 1;
  }

  const size_t total = D * D * D;
  auto src_r_mem     = MemorySlice<Type>(total);
  auto dst_r_mem     = MemorySlice<Type>(total);
  auto src_t_mem     = MemorySlice<Type>(total);
  auto dst_t_mem     = MemorySlice<Type>(total);

  auto src_r = std::mdspan<Type, Exts3D>(src_r_mem.get(), D, D, D);
  auto dst_r = std::mdspan<Type, Exts3D>(dst_r_mem.get(), D, D, D);
  auto src_t
    = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(src_t_mem.get(), D, D, D);
  auto dst_t
    = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(dst_t_mem.get(), D, D, D);

  ankerl::nanobench::Rng rng(47);
  benchmark_utils::fill_3d_uniform01(src_r, rng);
  benchmark_utils::fill_zeroes(dst_r);
  benchmark_utils::fill_3d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_t);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < D; ++i) {
      for (size_t j = 0; j < D; ++j) {
        for (size_t k = 0; k < D; ++k) {
          if (dst[k, i, j] != src_r[i, j, k]) {
            std::println(stderr, "error(perm3d/{}): [{},{},{}] mismatch", label, k, i, j);
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "perm3d/{}: passed ({}x{}x{})", label, D, D, D);
  };
  test("N-PERM-R", dst_r, [&]() -> void { naive_perm_3d_kij(dst_r, src_r); });
  test("HB-PERM-R", dst_r, [&]() -> void { hand_blocked_perm_3d_kij<TR_BLK>(dst_r, src_r); });
  test("IAI-PERM-R", dst_r, [&]() -> void {
    iai::md_copy(iai::out<AX_K, AX_I, AX_J>(dst_r), iai::in<AX_I, AX_J, AX_K>(src_r));
  });
  test("N-PERM-RTR", dst_t, [&]() -> void { naive_perm_3d_kij(dst_t, src_t); });
  test("IAI-PERM-RTR", dst_t, [&]() -> void {
    iai::md_copy(iai::out<AX_K, AX_I, AX_J>(dst_t), iai::in<AX_I, AX_J, AX_K>(src_t));
  });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs        = make_bench(std::format("perm3d {}x{}x{} ({}B) {}C", D, D, D, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_r.data_handle(), src_r.data_handle(), total); });
  run("N-PERM-R", [&]() -> void { naive_perm_3d_kij(dst_r, src_r); });
  run("HB-PERM-R", [&]() -> void { hand_blocked_perm_3d_kij<TR_BLK>(dst_r, src_r); });
  run("IAI-PERM-R", [&]() -> void {
    iai::md_copy(iai::out<AX_K, AX_I, AX_J>(dst_r), iai::in<AX_I, AX_J, AX_K>(src_r));
  });
  run("N-PERM-RTR", [&]() -> void { naive_perm_3d_kij(dst_t, src_t); });
  run("IAI-PERM-RTR", [&]() -> void {
    iai::md_copy(iai::out<AX_K, AX_I, AX_J>(dst_t), iai::in<AX_I, AX_J, AX_K>(src_t));
  });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 7: 4D Tensor Permutation (NCHW <-> NHWC)
// ---------------------------------------------------------------------------

auto bench_perm4d(const Config& cfg) -> int {
  constexpr size_t B = 8;
  constexpr size_t C = 32;
  const auto H       = static_cast<size_t>(cfg.n3d_);
  const auto W       = static_cast<size_t>(cfg.n3d_);
  const size_t total = B * C * H * W;

  auto nchw_mem = MemorySlice<Type>(total);
  auto nhwc_mem = MemorySlice<Type>(total);
  auto back_mem = MemorySlice<Type>(total);

  auto nchw = std::mdspan<Type, Exts4D>(nchw_mem.get(), B, C, H, W);
  auto nhwc = std::mdspan<Type, Exts4D>(nhwc_mem.get(), B, H, W, C);
  auto back = std::mdspan<Type, Exts4D>(back_mem.get(), B, C, H, W);

  ankerl::nanobench::Rng rng(48);
  const std::uint64_t seed = rng();
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t idx = 0; idx < total; ++idx) {
    ankerl::nanobench::Rng elem_rng(seed ^ (static_cast<std::uint64_t>(idx) * 0x9e3779b97f4a7c15ULL));
    nchw_mem.get()[idx] = elem_rng.uniform01();
  }
  benchmark_utils::fill_zeroes(nhwc);
  benchmark_utils::fill_zeroes(back);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result = 0;
  if (should_run_impl(cfg, "N-NCHW-TO-NHWC")) {
    benchmark_utils::fill_zeroes(nhwc);
    naive_nchw_to_nhwc(nhwc, nchw);
    for (size_t b = 0; b < B; ++b) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            if (nhwc[b, h, w, c] != nchw[b, c, h, w]) {
              std::println(stderr, "error(perm4d/N-NCHW-TO-NHWC): mismatch");
              return 1;
            }
          }
        }
      }
    }
    std::println(stderr, "perm4d/N-NCHW-TO-NHWC: passed ({}x{}x{}x{})", B, C, H, W);
  }
  if (should_run_impl(cfg, "IAI-NCHW-TO-NHWC")) {
    benchmark_utils::fill_zeroes(nhwc);
    iai::md_copy(iai::out<AX_B, AX_H, AX_W, AX_C>(nhwc), iai::in<AX_B, AX_C, AX_H, AX_W>(nchw));
    for (size_t b = 0; b < B; ++b) {
      for (size_t c = 0; c < C; ++c) {
        for (size_t h = 0; h < H; ++h) {
          for (size_t w = 0; w < W; ++w) {
            if (nhwc[b, h, w, c] != nchw[b, c, h, w]) {
              std::println(stderr, "error(perm4d/IAI-NCHW-TO-NHWC): mismatch");
              return 1;
            }
          }
        }
      }
    }
    std::println(stderr, "perm4d/IAI-NCHW-TO-NHWC: passed ({}x{}x{}x{})", B, C, H, W);
  } else {
    naive_nchw_to_nhwc(nhwc, nchw);
  }
  if (should_run_impl(cfg, "N-NHWC-TO-NCHW")) {
    benchmark_utils::fill_zeroes(back);
    naive_nhwc_to_nchw(back, nhwc);
    for (size_t idx = 0; idx < total; ++idx) {
      if (back_mem.get()[idx] != nchw_mem.get()[idx]) {
        std::println(stderr, "error(perm4d/N-NHWC-TO-NCHW): mismatch at {}", idx);
        return 1;
      }
    }
    std::println(stderr, "perm4d/N-NHWC-TO-NCHW: passed ({}x{}x{}x{})", B, C, H, W);
  }
  if (should_run_impl(cfg, "IAI-NHWC-TO-NCHW")) {
    benchmark_utils::fill_zeroes(back);
    iai::md_copy(iai::out<AX_B, AX_C, AX_H, AX_W>(back), iai::in<AX_B, AX_H, AX_W, AX_C>(nhwc));
    for (size_t idx = 0; idx < total; ++idx) {
      if (back_mem.get()[idx] != nchw_mem.get()[idx]) {
        std::println(stderr, "error(perm4d/IAI-NHWC-TO-NCHW): mismatch at {}", idx);
        return 1;
      }
    }
    std::println(stderr, "perm4d/IAI-NHWC-TO-NCHW: passed ({}x{}x{}x{})", B, C, H, W);
  }
  return result;
#else
  naive_nchw_to_nhwc(nhwc, nchw);
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs        = make_bench(std::format("perm4d {}x{}x{}x{} ({}B) {}C", B, C, H, W, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(back.data_handle(), nchw.data_handle(), total); });
  run("N-NCHW-TO-NHWC", [&]() -> void { naive_nchw_to_nhwc(nhwc, nchw); });
  run("IAI-NCHW-TO-NHWC", [&]() -> void {
    iai::md_copy(iai::out<AX_B, AX_H, AX_W, AX_C>(nhwc), iai::in<AX_B, AX_C, AX_H, AX_W>(nchw));
  });
  run("N-NHWC-TO-NCHW", [&]() -> void { naive_nhwc_to_nchw(back, nhwc); });
  run("IAI-NHWC-TO-NCHW", [&]() -> void {
    iai::md_copy(iai::out<AX_B, AX_C, AX_H, AX_W>(back), iai::in<AX_B, AX_H, AX_W, AX_C>(nhwc));
  });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 8: Subdomain / Halo Pack (submdspan on layout_rtr<4, 4, 8>)
// ---------------------------------------------------------------------------

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
auto bench_halo3d(const Config& cfg) -> int {
  const auto D = static_cast<size_t>(cfg.n3d_);
  if (D < 4 || D % STEN_T2 != 0) {
    std::println(stderr, "error(halo3d): n3d must be >= 4 and multiple of {}", STEN_T2);
    return 1;
  }

  const size_t total = D * D * D;
  const size_t inner = D - 2;
  const size_t in_sz = inner * inner * inner;

  auto src_r_mem = MemorySlice<Type>(total);
  auto src_t_mem = MemorySlice<Type>(total);
  auto dst_i_mem = MemorySlice<Type>(in_sz);
  auto tmp_i_mem = MemorySlice<Type>(in_sz);

  auto src_r = std::mdspan<Type, Exts3D>(src_r_mem.get(), D, D, D);
  auto src_t
    = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(src_t_mem.get(), D, D, D);
  auto dst_i = std::mdspan<Type, Exts3D>(dst_i_mem.get(), inner, inner, inner);
  auto tmp_i = std::mdspan<Type, Exts3D>(tmp_i_mem.get(), inner, inner, inner);

  ankerl::nanobench::Rng rng(49);
  benchmark_utils::fill_3d_uniform01(src_r, rng);
  benchmark_utils::fill_3d_copy(src_t, src_r);
  benchmark_utils::fill_zeroes(dst_i);
  benchmark_utils::fill_zeroes(tmp_i);

  const std::pair<size_t, size_t> slice{1, D - 1};
  auto sub_src = std::submdspan(src_t, slice, slice, slice);

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst_i);
    op();
    for (size_t i = 0; i < inner; ++i) {
      for (size_t j = 0; j < inner; ++j) {
        for (size_t k = 0; k < inner; ++k) {
          if (dst_i[i, j, k] != src_r[i + 1, j + 1, k + 1]) {
            std::println(stderr, "error(halo3d/{}): [{},{},{}] mismatch", label, i, j, k);
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "halo3d/{}: passed ({}x{}x{})", label, inner, inner, inner);
  };
  test("N-SUB-INTERIOR", [&]() -> void { naive_copy_3d(dst_i, sub_src); });
  test("IAI-SUB-INTERIOR", [&]() -> void { iai::md_copy(dst_i, sub_src); });

  // Also check 2D face extraction (halo slab with fixed last coordinate).
  auto face_mem = MemorySlice<Type>(inner * inner);
  auto dst_face = std::mdspan<Type, Exts2D>(face_mem.get(), inner, inner);
  auto sub_face = std::submdspan(src_t, slice, slice, size_t{1});
  if (should_run_impl(cfg, "IAI-SUB-FACE")) {
    benchmark_utils::fill_zeroes(dst_face);
    iai::md_copy(dst_face, sub_face);
    for (size_t i = 0; i < inner; ++i) {
      for (size_t j = 0; j < inner; ++j) {
        if (dst_face[i, j] != src_r[i + 1, j + 1, 1]) {
          std::println(stderr, "error(halo3d/IAI-SUB-FACE): [{},{}] mismatch", i, j);
          return 1;
        }
      }
    }
    std::println(stderr, "halo3d/IAI-SUB-FACE: passed ({}x{})", inner, inner);
  }
  return result;
#else
  naive_copy_3d(tmp_i, sub_src);
  const size_t useful_bytes = 2 * in_sz * sizeof(Type);
  auto bs = make_bench(std::format("halo3d {}x{}x{} ({}B) {}C", inner, inner, inner, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(dst_i.data_handle(), tmp_i.data_handle(), in_sz); });
  run("N-SUB-INTERIOR", [&]() -> void { naive_copy_3d(dst_i, sub_src); });
  run("IAI-SUB-INTERIOR", [&]() -> void { iai::md_copy(dst_i, sub_src); });
  return render_bench(bs, cfg);
#endif
}
#endif

auto run_all(const Config& cfg) -> int {
  int status = 0;
  if (should_run_kernel(cfg, "dense") && bench_dense(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "pack2d") && bench_pack2d(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "pack3d") && bench_pack3d(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "retile") && bench_retile(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "transpose") && bench_transpose(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "perm3d") && bench_perm3d(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "perm4d") && bench_perm4d(cfg) != 0) {
    status = 1;
  }
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  if (should_run_kernel(cfg, "halo3d") && bench_halo3d(cfg) != 0) {
    status = 1;
  }
#endif
  return status;
}

} // namespace

auto main(int argc, char* argv[]) -> int {
  try {
    constexpr auto help
      = "Execute layout-aware md_copy benchmarks\n\n"
        "Usage: layout_tiled.benchmarks.md_copy [OPTIONS]\n\n"
        "  -n, --size <N>                2D extent (sets cols, and rows if -m unset) [default: 384]\n"
        "  -m, --rows <M>                2D row extent (for rectangular matrices) [default: N]\n"
        "  -d, --n3d <D>                 3D/4D spatial extent [default: 64]\n"
        "  -k, --kernel <NAME>           Kernel name or all [default: all]\n"
        "  -i, --implementation <NAME>   Variant name or all [default: all]\n"
        "  -o, --output <FILENAME>       Append CSV to file\n"
        "  -h, --help                    Show this help\n\n"
        "Kernels: dense, pack2d, pack3d, retile, transpose, perm3d, perm4d, halo3d\n";
    static constexpr std::array<option, 8> long_options{{
      {.name = "size", .has_arg = required_argument, .flag = nullptr, .val = 'n'},
      {.name = "rows", .has_arg = required_argument, .flag = nullptr, .val = 'm'},
      {.name = "n3d", .has_arg = required_argument, .flag = nullptr, .val = 'd'},
      {.name = "kernel", .has_arg = required_argument, .flag = nullptr, .val = 'k'},
      {.name = "implementation", .has_arg = required_argument, .flag = nullptr, .val = 'i'},
      {.name = "output", .has_arg = required_argument, .flag = nullptr, .val = 'o'},
      {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
      {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
    }};

    Config cfg;
    int opt{};
    while ((opt = getopt_long(argc, argv, "n:m:d:k:i:o:h", long_options.data(), nullptr)) != -1) {
      switch (opt) {
      case 'n':
      case 'm':
      case 'd': {
        const std::string_view argument(optarg);
        std::uint64_t parsed    = 0;
        const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), parsed);
        if (error != std::errc{} || end != argument.data() + argument.size() || parsed == 0) {
          std::println(stderr, "error: -{} requires a positive integer (got '{}')", static_cast<char>(opt), argument);
          return 1;
        }
        if (opt == 'n') {
          cfg.cols_ = parsed;
          if (!cfg.rows_set_) {
            cfg.rows_ = parsed;
          }
        } else if (opt == 'm') {
          cfg.rows_     = parsed;
          cfg.rows_set_ = true;
        } else {
          cfg.n3d_ = parsed;
        }
        break;
      }
      case 'k':
        cfg.kernel_ = optarg;
        break;
      case 'i':
        cfg.implementation_ = optarg;
        break;
      case 'o':
        cfg.output_ = optarg;
        break;
      case 'h':
        std::print("{}", help);
        return 0;
      default:
        std::print(stderr, "{}", help);
        return 1;
      }
    }
    if (optind != argc) {
      std::print(stderr, "{}", help);
      return 1;
    }
    return run_all(cfg);
  } catch (const std::exception& e) {
    std::println(stderr, "error: {}", e.what());
    return 1;
  }
}
