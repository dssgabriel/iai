// benchmarks/md_map.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <getopt.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

#include <iai/md_map.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>
#include <nanobench.h>
#if defined(IAI_BENCH_ENABLE_OMP)
#include <omp.h>
#endif

#include "utils.hpp"

using namespace std::chrono_literals;
using Type   = double;
using Exts1D = std::dextents<size_t, 1>;
using Exts2D = std::dextents<size_t, 2>;
using Exts3D = std::dextents<size_t, 3>;

namespace {

constexpr size_t AX_I = 0;
constexpr size_t AX_J = 1;
constexpr size_t AX_K = 2;

constexpr size_t TILE_M  = 64;
constexpr size_t TILE_N  = 32;
constexpr size_t STEN_T0 = 4;
constexpr size_t STEN_T1 = 4;
constexpr size_t STEN_T2 = 8;

constexpr Type TRIAD_ALPHA = 2.5;
constexpr Type PHYSICS_DT  = 0.125;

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

auto stream_copy(Type* __restrict dst, const Type* __restrict src, const size_t count) noexcept -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = src[i];
  }
}
#endif

auto stream_triad(
  Type* __restrict c,
  const Type* __restrict a,
  const Type* __restrict b,
  const Type alpha,
  const size_t count
) noexcept -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    c[i] = alpha * a[i] + b[i];
  }
}

#if !defined(IAI_BENCH_ENABLE_CHECKS)
auto stream_four_stream_update(
  Type* __restrict u,
  const Type* __restrict f,
  const Type* __restrict g,
  const Type dt,
  const size_t count
) noexcept -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    u[i] = u[i] + dt * (f[i] - g[i]);
  }
}
#endif

constexpr auto horner_poly(const Type x) noexcept -> Type {
  constexpr Type c0 = 1.0000000000000000;
  constexpr Type c1 = -0.5000000000000000;
  constexpr Type c2 = 0.1666666666666667;
  constexpr Type c3 = -0.0416666666666667;
  constexpr Type c4 = 0.0083333333333333;
  return x * (c0 + x * (c1 + x * (c2 + x * (c3 + x * c4))));
}

auto flat_horner_poly(Type* __restrict dst, const Type* __restrict src, const size_t count) noexcept -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for simd schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = horner_poly(src[i]);
  }
}

template <class CSpan, class ASpan, class BSpan>
auto naive_triad_2d(CSpan c, const ASpan a, const BSpan b, const Type alpha) -> void {
  const size_t M = c.extent(0);
  const size_t N = c.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      c[i, j] = alpha * a[i, j] + b[i, j];
    }
  }
}

template <class CSpan, class ASpan, class ScaleSpan, class BiasSpan>
auto naive_broadcast_2d(CSpan c, const ASpan a, const ScaleSpan scale, const BiasSpan bias) -> void {
  const size_t M = c.extent(0);
  const size_t N = c.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      c[i, j] = a[i, j] * scale[j] + bias[i];
    }
  }
}

template <size_t TM, size_t TN, class CSpan, class ASpan, class ScaleSpan, class BiasSpan>
auto hand_tiled_broadcast_2d(CSpan c, const ASpan a, const ScaleSpan scale, const BiasSpan bias) -> void {
  const size_t M = c.extent(0);
  const size_t N = c.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t ti = 0; ti < M; ti += TM) {
    for (size_t tj = 0; tj < N; tj += TN) {
      const auto* const a_tile = a.data_handle() + a.mapping().tile_offset_outer(ti, tj);
      auto* const c_tile       = c.data_handle() + c.mapping().tile_offset_outer(ti, tj);
      const auto* const s_ptr  = scale.data_handle() + tj;
      for (size_t li = 0; li < TM; ++li) {
        const Type b_val        = bias[ti + li];
        const auto* const a_row = a_tile + li * TN;
        auto* const c_row       = c_tile + li * TN;
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
        for (size_t lj = 0; lj < TN; ++lj) {
          c_row[lj] = a_row[lj] * s_ptr[lj] + b_val;
        }
      }
    }
  }
}

template <class USpan, class FSpan, class GSpan, class InvDzSpan>
auto naive_physics_3d(USpan u, const FSpan f, const GSpan g, const InvDzSpan inv_dz, const Type dt) -> void {
  const size_t D0 = u.extent(0);
  const size_t D1 = u.extent(1);
  const size_t D2 = u.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < D0; ++i) {
    for (size_t j = 0; j < D1; ++j) {
      for (size_t k = 0; k < D2; ++k) {
        u[i, j, k] = u[i, j, k] + dt * (f[i, j, k] - g[i, j, k]) * inv_dz[k];
      }
    }
  }
}

template <size_t T0, size_t T1, size_t T2, class USpan, class FSpan, class GSpan, class InvDzSpan>
auto hand_tiled_physics_3d(USpan u, const FSpan f, const GSpan g, const InvDzSpan inv_dz, const Type dt) -> void {
  const size_t D0 = u.extent(0);
  const size_t D1 = u.extent(1);
  const size_t D2 = u.extent(2);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (size_t t0 = 0; t0 < D0; t0 += T0) {
    for (size_t t1 = 0; t1 < D1; t1 += T1) {
      for (size_t t2 = 0; t2 < D2; t2 += T2) {
        const size_t off      = u.mapping().tile_offset_outer(t0, t1, t2);
        auto* const u_tile    = u.data_handle() + off;
        const auto* const f_t = f.data_handle() + off;
        const auto* const g_t = g.data_handle() + off;
        const auto* const iz  = inv_dz.data_handle() + t2;
        for (size_t l0 = 0; l0 < T0; ++l0) {
          for (size_t l1 = 0; l1 < T1; ++l1) {
            const size_t row = (l0 * T1 + l1) * T2;
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp simd
#endif
            for (size_t l2 = 0; l2 < T2; ++l2) {
              u_tile[row + l2] = u_tile[row + l2] + dt * (f_t[row + l2] - g_t[row + l2]) * iz[l2];
            }
          }
        }
      }
    }
  }
}

template <class CSpan, class ASpan>
auto naive_horner_2d(CSpan c, const ASpan a) -> void {
  const size_t M = c.extent(0);
  const size_t N = c.extent(1);
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      c[i, j] = horner_poly(a[i, j]);
    }
  }
}

#if defined(IAI_BENCH_ENABLE_CHECKS)
auto approx_equal(const Type a, const Type b, const Type tol = 1e-12) noexcept -> bool {
  return std::abs(a - b) <= tol * std::max<Type>({1.0, std::abs(a), std::abs(b)});
}
#else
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
// Kernel 1: STREAM Triad / AXPY: C(i,j) = alpha * A(i,j) + B(i,j)
// ---------------------------------------------------------------------------

auto bench_triad(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % TILE_M != 0 || N % TILE_N != 0) {
    std::println(stderr, "error(triad): rows must be multiple of {} and cols multiple of {}", TILE_M, TILE_N);
    return 1;
  }

  const size_t total = M * N;
  auto ar_mem        = MemorySlice<Type>(total);
  auto br_mem        = MemorySlice<Type>(total);
  auto cr_mem        = MemorySlice<Type>(total);
  auto at_mem        = MemorySlice<Type>(total);
  auto bt_mem        = MemorySlice<Type>(total);
  auto ct_mem        = MemorySlice<Type>(total);

  auto ar = std::mdspan<Type, Exts2D>(ar_mem.get(), M, N);
  auto br = std::mdspan<Type, Exts2D>(br_mem.get(), M, N);
  auto cr = std::mdspan<Type, Exts2D>(cr_mem.get(), M, N);
  auto at = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(at_mem.get(), M, N);
  auto bt = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(bt_mem.get(), M, N);
  auto ct = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(ct_mem.get(), M, N);

  ankerl::nanobench::Rng rng(101);
  benchmark_utils::fill_2d_uniform01(ar, rng);
  benchmark_utils::fill_2d_uniform01(br, rng);
  benchmark_utils::fill_zeroes(cr);
  benchmark_utils::fill_2d_copy(at, ar);
  benchmark_utils::fill_2d_copy(bt, br);
  benchmark_utils::fill_zeroes(ct);

  constexpr auto triad_fn = [](const Type a, const Type b) noexcept -> Type {
    return TRIAD_ALPHA * a + b;
  };

#if defined(IAI_BENCH_ENABLE_CHECKS)
  auto ref_mem = MemorySlice<Type>(total);
  auto ref     = std::mdspan<Type, Exts2D>(ref_mem.get(), M, N);
  naive_triad_2d(ref, ar, br, TRIAD_ALPHA);

  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (!approx_equal(dst[i, j], ref[i, j])) {
          std::println(stderr, "error(triad/{}): [{},{}] expected {}, got {}", label, i, j, ref[i, j], dst[i, j]);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "triad/{}: passed ({}x{})", label, M, N);
  };
  test("STREAM-TRIAD", cr, [&]() -> void {
    stream_triad(cr.data_handle(), ar.data_handle(), br.data_handle(), TRIAD_ALPHA, total);
  });
  test("N-R", cr, [&]() -> void { naive_triad_2d(cr, ar, br, TRIAD_ALPHA); });
  test("N-RTR", ct, [&]() -> void { naive_triad_2d(ct, at, bt, TRIAD_ALPHA); });
  test("IAI-R", cr, [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(cr), iai::in<AX_I, AX_J>(ar), iai::in<AX_I, AX_J>(br), triad_fn);
  });
  test("IAI-RTR", ct, [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(at), iai::in<AX_I, AX_J>(bt), triad_fn);
  });
  test("N-MIXED", ct, [&]() -> void { naive_triad_2d(ct, ar, bt, TRIAD_ALPHA); });
  test("IAI-MIXED", ct, [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(ar), iai::in<AX_I, AX_J>(bt), triad_fn);
  });
  return result;
#else
  const size_t useful_bytes = 3 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("triad {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-TRIAD", [&]() -> void {
    stream_triad(cr.data_handle(), ar.data_handle(), br.data_handle(), TRIAD_ALPHA, total);
  });
  run("N-R", [&]() -> void { naive_triad_2d(cr, ar, br, TRIAD_ALPHA); });
  run("N-RTR", [&]() -> void { naive_triad_2d(ct, at, bt, TRIAD_ALPHA); });
  run("IAI-R", [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(cr), iai::in<AX_I, AX_J>(ar), iai::in<AX_I, AX_J>(br), triad_fn);
  });
  run("IAI-RTR", [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(at), iai::in<AX_I, AX_J>(bt), triad_fn);
  });
  run("N-MIXED", [&]() -> void { naive_triad_2d(ct, ar, bt, TRIAD_ALPHA); });
  run("IAI-MIXED", [&]() -> void {
    iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(ar), iai::in<AX_I, AX_J>(bt), triad_fn);
  });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: 2D Broadcasted Affine: C(i,j) = A(i,j) * scale(j) + bias(i)
// ---------------------------------------------------------------------------

auto bench_broadcast(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % TILE_M != 0 || N % TILE_N != 0) {
    std::println(stderr, "error(broadcast): rows must be multiple of {} and cols multiple of {}", TILE_M, TILE_N);
    return 1;
  }

  const size_t total = M * N;
  auto ar_mem        = MemorySlice<Type>(total);
  auto cr_mem        = MemorySlice<Type>(total);
  auto artr_mem      = MemorySlice<Type>(total);
  auto crtr_mem      = MemorySlice<Type>(total);
  auto artl_mem      = MemorySlice<Type>(total);
  auto crtl_mem      = MemorySlice<Type>(total);
  auto altl_mem      = MemorySlice<Type>(total);
  auto cltl_mem      = MemorySlice<Type>(total);
  auto scale_mem     = MemorySlice<Type>(N);
  auto bias_mem      = MemorySlice<Type>(M);

  auto ar    = std::mdspan<Type, Exts2D>(ar_mem.get(), M, N);
  auto cr    = std::mdspan<Type, Exts2D>(cr_mem.get(), M, N);
  auto artr  = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(artr_mem.get(), M, N);
  auto crtr  = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(crtr_mem.get(), M, N);
  auto artl  = std::mdspan<Type, Exts2D, layout_tiled::layout_rtl<TILE_M, TILE_N>>(artl_mem.get(), M, N);
  auto crtl  = std::mdspan<Type, Exts2D, layout_tiled::layout_rtl<TILE_M, TILE_N>>(crtl_mem.get(), M, N);
  auto altl  = std::mdspan<Type, Exts2D, layout_tiled::layout_ltl<TILE_M, TILE_N>>(altl_mem.get(), M, N);
  auto cltl  = std::mdspan<Type, Exts2D, layout_tiled::layout_ltl<TILE_M, TILE_N>>(cltl_mem.get(), M, N);
  auto scale = std::mdspan<Type, Exts1D>(scale_mem.get(), N);
  auto bias  = std::mdspan<Type, Exts1D>(bias_mem.get(), M);

  ankerl::nanobench::Rng rng(102);
  benchmark_utils::fill_2d_uniform01(ar, rng);
  benchmark_utils::fill_1d_uniform01(scale, rng);
  benchmark_utils::fill_1d_uniform01(bias, rng);
  benchmark_utils::fill_zeroes(cr);
  benchmark_utils::fill_2d_copy(artr, ar);
  benchmark_utils::fill_zeroes(crtr);
  benchmark_utils::fill_2d_copy(artl, ar);
  benchmark_utils::fill_zeroes(crtl);
  benchmark_utils::fill_2d_copy(altl, ar);
  benchmark_utils::fill_zeroes(cltl);

  constexpr auto affine_fn = [](const Type a, const Type s, const Type b) noexcept -> Type {
    return a * s + b;
  };

#if defined(IAI_BENCH_ENABLE_CHECKS)
  auto ref_mem = MemorySlice<Type>(total);
  auto ref     = std::mdspan<Type, Exts2D>(ref_mem.get(), M, N);
  naive_broadcast_2d(ref, ar, scale, bias);

  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (!approx_equal(dst[i, j], ref[i, j])) {
          std::println(stderr, "error(broadcast/{}): [{},{}] expected {}, got {}", label, i, j, ref[i, j], dst[i, j]);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "broadcast/{}: passed ({}x{})", label, M, N);
  };
  test("N-R", cr, [&]() -> void { naive_broadcast_2d(cr, ar, scale, bias); });
  test("N-RTR", crtr, [&]() -> void { naive_broadcast_2d(crtr, artr, scale, bias); });
  test("HB-RTR", crtr, [&]() -> void { hand_tiled_broadcast_2d<TILE_M, TILE_N>(crtr, artr, scale, bias); });
  test("IAI-R", cr, [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(cr),
      iai::in<AX_I, AX_J>(ar),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  test("IAI-RTR", crtr, [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtr),
      iai::in<AX_I, AX_J>(artr),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  test("IAI-RTL", crtl, [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtl),
      iai::in<AX_I, AX_J>(artl),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  test("IAI-LTL", cltl, [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(cltl),
      iai::in<AX_I, AX_J>(altl),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  test("IAI-MIXED", crtr, [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtr),
      iai::in<AX_I, AX_J>(ar),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  return result;
#else
  const size_t useful_bytes = (2 * total + M + N) * sizeof(Type);
  auto bs                   = make_bench(std::format("broadcast {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-COPY", [&]() -> void { stream_copy(cr.data_handle(), ar.data_handle(), total); });
  run("N-R", [&]() -> void { naive_broadcast_2d(cr, ar, scale, bias); });
  run("N-RTR", [&]() -> void { naive_broadcast_2d(crtr, artr, scale, bias); });
  run("HB-RTR", [&]() -> void { hand_tiled_broadcast_2d<TILE_M, TILE_N>(crtr, artr, scale, bias); });
  run("IAI-R", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(cr),
      iai::in<AX_I, AX_J>(ar),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  run("IAI-RTR", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtr),
      iai::in<AX_I, AX_J>(artr),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  run("IAI-RTL", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtl),
      iai::in<AX_I, AX_J>(artl),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  run("IAI-LTL", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(cltl),
      iai::in<AX_I, AX_J>(altl),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  run("IAI-MIXED", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J>(crtr),
      iai::in<AX_I, AX_J>(ar),
      iai::in<AX_J>(scale),
      iai::in<AX_I>(bias),
      affine_fn
    );
  });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: 3D Fused Physics Update (inout):
//   U(i,j,k) = U(i,j,k) + dt * (F(i,j,k) - G(i,j,k)) * inv_dz(k)
// ---------------------------------------------------------------------------

auto bench_physics3d(const Config& cfg) -> int {
  const auto D = static_cast<size_t>(cfg.n3d_);
  if (D % STEN_T2 != 0) {
    std::println(stderr, "error(physics3d): n3d must be multiple of {}", STEN_T2);
    return 1;
  }

  const size_t total = D * D * D;
  auto u0_mem        = MemorySlice<Type>(total);
  auto ur_mem        = MemorySlice<Type>(total);
  auto fr_mem        = MemorySlice<Type>(total);
  auto gr_mem        = MemorySlice<Type>(total);
  auto ut_mem        = MemorySlice<Type>(total);
  auto ft_mem        = MemorySlice<Type>(total);
  auto gt_mem        = MemorySlice<Type>(total);
  auto dz_mem        = MemorySlice<Type>(D);

  auto u0     = std::mdspan<Type, Exts3D>(u0_mem.get(), D, D, D);
  auto ur     = std::mdspan<Type, Exts3D>(ur_mem.get(), D, D, D);
  auto fr     = std::mdspan<Type, Exts3D>(fr_mem.get(), D, D, D);
  auto gr     = std::mdspan<Type, Exts3D>(gr_mem.get(), D, D, D);
  auto ut     = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(ut_mem.get(), D, D, D);
  auto ft     = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(ft_mem.get(), D, D, D);
  auto gt     = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(gt_mem.get(), D, D, D);
  auto inv_dz = std::mdspan<Type, Exts1D>(dz_mem.get(), D);

  ankerl::nanobench::Rng rng(103);
  benchmark_utils::fill_3d_uniform01(u0, rng);
  benchmark_utils::fill_3d_uniform01(fr, rng);
  benchmark_utils::fill_3d_uniform01(gr, rng);
  benchmark_utils::fill_1d_uniform01(inv_dz, rng);
  benchmark_utils::fill_3d_copy(ur, u0);
  benchmark_utils::fill_3d_copy(ut, u0);
  benchmark_utils::fill_3d_copy(ft, fr);
  benchmark_utils::fill_3d_copy(gt, gr);

  constexpr auto physics_fn = [](const Type cur, const Type f, const Type g, const Type iz) noexcept -> Type {
    return cur + PHYSICS_DT * (f - g) * iz;
  };

#if defined(IAI_BENCH_ENABLE_CHECKS)
  auto ref_mem = MemorySlice<Type>(total);
  auto ref     = std::mdspan<Type, Exts3D>(ref_mem.get(), D, D, D);
  benchmark_utils::fill_3d_copy(ref, u0);
  naive_physics_3d(ref, fr, gr, inv_dz, PHYSICS_DT);

  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_3d_copy(dst, u0);
    op();
    for (size_t i = 0; i < D; ++i) {
      for (size_t j = 0; j < D; ++j) {
        for (size_t k = 0; k < D; ++k) {
          if (!approx_equal(dst[i, j, k], ref[i, j, k])) {
            std::println(
              stderr,
              "error(physics3d/{}): [{},{},{}] expected {}, got {}",
              label,
              i,
              j,
              k,
              ref[i, j, k],
              dst[i, j, k]
            );
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "physics3d/{}: passed ({}x{}x{})", label, D, D, D);
  };
  test("N-R", ur, [&]() -> void { naive_physics_3d(ur, fr, gr, inv_dz, PHYSICS_DT); });
  test("N-RTR", ut, [&]() -> void { naive_physics_3d(ut, ft, gt, inv_dz, PHYSICS_DT); });
  test("HB-RTR", ut, [&]() -> void {
    hand_tiled_physics_3d<STEN_T0, STEN_T1, STEN_T2>(ut, ft, gt, inv_dz, PHYSICS_DT);
  });
  test("IAI-R", ur, [&]() -> void {
    iai::md_map(
      iai::inout<AX_I, AX_J, AX_K>(ur),
      iai::in<AX_I, AX_J, AX_K>(fr),
      iai::in<AX_I, AX_J, AX_K>(gr),
      iai::in<AX_K>(inv_dz),
      physics_fn
    );
  });
  test("IAI-RTR", ut, [&]() -> void {
    iai::md_map(
      iai::inout<AX_I, AX_J, AX_K>(ut),
      iai::in<AX_I, AX_J, AX_K>(ft),
      iai::in<AX_I, AX_J, AX_K>(gt),
      iai::in<AX_K>(inv_dz),
      physics_fn
    );
  });
  return result;
#else
  const size_t useful_bytes = (4 * total + D) * sizeof(Type);
  auto bs        = make_bench(std::format("physics3d {}x{}x{} ({}B) {}C", D, D, D, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-4S", [&]() -> void {
    stream_four_stream_update(ur.data_handle(), fr.data_handle(), gr.data_handle(), PHYSICS_DT, total);
  });
  run("N-R", [&]() -> void { naive_physics_3d(ur, fr, gr, inv_dz, PHYSICS_DT); });
  run("N-RTR", [&]() -> void { naive_physics_3d(ut, ft, gt, inv_dz, PHYSICS_DT); });
  run("HB-RTR", [&]() -> void { hand_tiled_physics_3d<STEN_T0, STEN_T1, STEN_T2>(ut, ft, gt, inv_dz, PHYSICS_DT); });
  run("IAI-R", [&]() -> void {
    iai::md_map(
      iai::inout<AX_I, AX_J, AX_K>(ur),
      iai::in<AX_I, AX_J, AX_K>(fr),
      iai::in<AX_I, AX_J, AX_K>(gr),
      iai::in<AX_K>(inv_dz),
      physics_fn
    );
  });
  run("IAI-RTR", [&]() -> void {
    iai::md_map(
      iai::inout<AX_I, AX_J, AX_K>(ut),
      iai::in<AX_I, AX_J, AX_K>(ft),
      iai::in<AX_I, AX_J, AX_K>(gt),
      iai::in<AX_K>(inv_dz),
      physics_fn
    );
  });
  return render_bench(bs, cfg);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 4: 3D Subdomain Interior Pointwise Update (submdspan)
// ---------------------------------------------------------------------------

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
auto bench_subdomain3d(const Config& cfg) -> int {
  const auto D = static_cast<size_t>(cfg.n3d_);
  if (D < 4 || D % STEN_T2 != 0) {
    std::println(stderr, "error(subdomain3d): n3d must be >= 4 and multiple of {}", STEN_T2);
    return 1;
  }

  const size_t total = D * D * D;
  const size_t inner = D - 2;

  auto ar_mem = MemorySlice<Type>(total);
  auto br_mem = MemorySlice<Type>(total);
  auto at_mem = MemorySlice<Type>(total);
  auto bt_mem = MemorySlice<Type>(total);
  auto ct_mem = MemorySlice<Type>(total);

  auto ar = std::mdspan<Type, Exts3D>(ar_mem.get(), D, D, D);
  auto br = std::mdspan<Type, Exts3D>(br_mem.get(), D, D, D);
  auto at = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(at_mem.get(), D, D, D);
  auto bt = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(bt_mem.get(), D, D, D);
  auto ct = std::mdspan<Type, Exts3D, layout_tiled::layout_rtr<STEN_T0, STEN_T1, STEN_T2>>(ct_mem.get(), D, D, D);

  ankerl::nanobench::Rng rng(104);
  benchmark_utils::fill_3d_uniform01(ar, rng);
  benchmark_utils::fill_3d_uniform01(br, rng);
  benchmark_utils::fill_3d_copy(at, ar);
  benchmark_utils::fill_3d_copy(bt, br);
  benchmark_utils::fill_zeroes(ct);

  const std::pair<size_t, size_t> slice{1, D - 1};
  auto sub_a = std::submdspan(at, slice, slice, slice);
  auto sub_b = std::submdspan(bt, slice, slice, slice);
  auto sub_c = std::submdspan(ct, slice, slice, slice);

  auto naive_sub = [&]() -> void {
#if defined(IAI_BENCH_ENABLE_OMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (size_t i = 0; i < inner; ++i) {
      for (size_t j = 0; j < inner; ++j) {
        for (size_t k = 0; k < inner; ++k) {
          sub_c[i, j, k] = TRIAD_ALPHA * sub_a[i, j, k] + sub_b[i, j, k];
        }
      }
    }
  };
  constexpr auto triad_fn = [](const Type a, const Type b) noexcept -> Type {
    return TRIAD_ALPHA * a + b;
  };

#if defined(IAI_BENCH_ENABLE_CHECKS)
  int result      = 0;
  const auto test = [&](std::string_view label, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(ct);
    op();
    for (size_t i = 0; i < inner; ++i) {
      for (size_t j = 0; j < inner; ++j) {
        for (size_t k = 0; k < inner; ++k) {
          const Type expected = TRIAD_ALPHA * ar[i + 1, j + 1, k + 1] + br[i + 1, j + 1, k + 1];
          if (!approx_equal(sub_c[i, j, k], expected)) {
            std::println(
              stderr,
              "error(subdomain3d/{}): [{},{},{}] expected {}, got {}",
              label,
              i,
              j,
              k,
              expected,
              sub_c[i, j, k]
            );
            result = 1;
            return;
          }
        }
      }
    }
    std::println(stderr, "subdomain3d/{}: passed ({}x{}x{})", label, inner, inner, inner);
  };
  test("N-SUB-RTR", naive_sub);
  test("IAI-SUB-RTR", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J, AX_K>(sub_c),
      iai::in<AX_I, AX_J, AX_K>(sub_a),
      iai::in<AX_I, AX_J, AX_K>(sub_b),
      triad_fn
    );
  });
  return result;
#else
  const size_t in_sz = inner * inner * inner;
  auto cr_mem        = MemorySlice<Type>(in_sz);
  auto fa_mem        = MemorySlice<Type>(in_sz);
  auto fb_mem        = MemorySlice<Type>(in_sz);
  benchmark_utils::fill_zeroes(std::mdspan<Type, Exts1D>(cr_mem.get(), in_sz));
  benchmark_utils::fill_1d_uniform01(std::mdspan<Type, Exts1D>(fa_mem.get(), in_sz), rng);
  benchmark_utils::fill_1d_uniform01(std::mdspan<Type, Exts1D>(fb_mem.get(), in_sz), rng);

  const size_t useful_bytes = 3 * in_sz * sizeof(Type);
  auto bs
    = make_bench(std::format("subdomain3d {}x{}x{} ({}B) {}C", inner, inner, inner, useful_bytes, thread_count()));
  const auto run = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("STREAM-TRIAD", [&]() -> void { stream_triad(cr_mem.get(), fa_mem.get(), fb_mem.get(), TRIAD_ALPHA, in_sz); });
  run("N-SUB-RTR", naive_sub);
  run("IAI-SUB-RTR", [&]() -> void {
    iai::md_map(
      iai::out<AX_I, AX_J, AX_K>(sub_c),
      iai::in<AX_I, AX_J, AX_K>(sub_a),
      iai::in<AX_I, AX_J, AX_K>(sub_b),
      triad_fn
    );
  });
  return render_bench(bs, cfg);
#endif
}
#endif

// ---------------------------------------------------------------------------
// Kernel 5: Compute-heavier Fused Pointwise (Horner degree-5 polynomial)
// ---------------------------------------------------------------------------

auto bench_compute(const Config& cfg) -> int {
  const auto M = static_cast<size_t>(cfg.rows_);
  const auto N = static_cast<size_t>(cfg.cols_);
  if (M % TILE_M != 0 || N % TILE_N != 0) {
    std::println(stderr, "error(compute): rows must be multiple of {} and cols multiple of {}", TILE_M, TILE_N);
    return 1;
  }

  const size_t total = M * N;
  auto ar_mem        = MemorySlice<Type>(total);
  auto cr_mem        = MemorySlice<Type>(total);
  auto at_mem        = MemorySlice<Type>(total);
  auto ct_mem        = MemorySlice<Type>(total);

  auto ar = std::mdspan<Type, Exts2D>(ar_mem.get(), M, N);
  auto cr = std::mdspan<Type, Exts2D>(cr_mem.get(), M, N);
  auto at = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(at_mem.get(), M, N);
  auto ct = std::mdspan<Type, Exts2D, layout_tiled::layout_rtr<TILE_M, TILE_N>>(ct_mem.get(), M, N);

  ankerl::nanobench::Rng rng(105);
  benchmark_utils::fill_2d_uniform01(ar, rng);
  benchmark_utils::fill_zeroes(cr);
  benchmark_utils::fill_2d_copy(at, ar);
  benchmark_utils::fill_zeroes(ct);

  constexpr auto poly_fn = [](const Type x) noexcept -> Type {
    return horner_poly(x);
  };

#if defined(IAI_BENCH_ENABLE_CHECKS)
  auto ref_mem = MemorySlice<Type>(total);
  auto ref     = std::mdspan<Type, Exts2D>(ref_mem.get(), M, N);
  naive_horner_2d(ref, ar);

  int result      = 0;
  const auto test = [&](std::string_view label, auto dst, auto op) -> void {
    if (!should_run_impl(cfg, label)) {
      return;
    }
    benchmark_utils::fill_zeroes(dst);
    op();
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (!approx_equal(dst[i, j], ref[i, j])) {
          std::println(stderr, "error(compute/{}): [{},{}] expected {}, got {}", label, i, j, ref[i, j], dst[i, j]);
          result = 1;
          return;
        }
      }
    }
    std::println(stderr, "compute/{}: passed ({}x{})", label, M, N);
  };
  test("FLAT-VEC", cr, [&]() -> void { flat_horner_poly(cr.data_handle(), ar.data_handle(), total); });
  test("N-R", cr, [&]() -> void { naive_horner_2d(cr, ar); });
  test("N-RTR", ct, [&]() -> void { naive_horner_2d(ct, at); });
  test("IAI-R", cr, [&]() -> void { iai::md_map(iai::out<AX_I, AX_J>(cr), iai::in<AX_I, AX_J>(ar), poly_fn); });
  test("IAI-RTR", ct, [&]() -> void { iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(at), poly_fn); });
  return result;
#else
  const size_t useful_bytes = 2 * total * sizeof(Type);
  auto bs                   = make_bench(std::format("compute {}x{} ({}B) {}C", M, N, useful_bytes, thread_count()));
  const auto run            = [&](std::string_view label, auto op) -> void {
    if (should_run_impl(cfg, label)) {
      bs.run(std::string(label), op);
    }
  };
  run("FLAT-VEC", [&]() -> void { flat_horner_poly(cr.data_handle(), ar.data_handle(), total); });
  run("N-R", [&]() -> void { naive_horner_2d(cr, ar); });
  run("N-RTR", [&]() -> void { naive_horner_2d(ct, at); });
  run("IAI-R", [&]() -> void { iai::md_map(iai::out<AX_I, AX_J>(cr), iai::in<AX_I, AX_J>(ar), poly_fn); });
  run("IAI-RTR", [&]() -> void { iai::md_map(iai::out<AX_I, AX_J>(ct), iai::in<AX_I, AX_J>(at), poly_fn); });
  return render_bench(bs, cfg);
#endif
}

auto run_all(const Config& cfg) -> int {
  int status = 0;
  if (should_run_kernel(cfg, "triad") && bench_triad(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "broadcast") && bench_broadcast(cfg) != 0) {
    status = 1;
  }
  if (should_run_kernel(cfg, "physics3d") && bench_physics3d(cfg) != 0) {
    status = 1;
  }
#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
  if (should_run_kernel(cfg, "subdomain3d") && bench_subdomain3d(cfg) != 0) {
    status = 1;
  }
#endif
  if (should_run_kernel(cfg, "compute") && bench_compute(cfg) != 0) {
    status = 1;
  }
  return status;
}

} // namespace

auto main(int argc, char* argv[]) -> int {
  try {
    constexpr auto help
      = "Execute layout-aware md_map benchmarks\n\n"
        "Usage: layout_tiled.benchmarks.md_map [OPTIONS]\n\n"
        "  -n, --size <N>                2D extent (sets cols, and rows if -m unset) [default: 384]\n"
        "  -m, --rows <M>                2D row extent (for rectangular matrices) [default: N]\n"
        "  -d, --n3d <D>                 3D spatial extent [default: 64]\n"
        "  -k, --kernel <NAME>           Kernel name or all [default: all]\n"
        "  -i, --implementation <NAME>   Variant name or all [default: all]\n"
        "  -o, --output <FILENAME>       Append CSV to file\n"
        "  -h, --help                    Show this help\n\n"
        "Kernels: triad, broadcast, physics3d, subdomain3d, compute\n";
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
