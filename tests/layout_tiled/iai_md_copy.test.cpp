// tests/layout_tiled/iai_md_copy.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <iai/bindings.hpp>
#include <iai/md_copy.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>

namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

template <class... Args>
concept can_md_copy = requires(Args&&... args) { iai::md_copy(std::forward<Args>(args)...); };

struct NonDefaultCopyable {
private:
  int v_;

public:
  NonDefaultCopyable() = delete;
  explicit constexpr NonDefaultCopyable(int x) noexcept : v_(x) {}
  [[nodiscard]] constexpr auto value() const noexcept -> int {
    return v_;
  }
};

template <class T>
struct CountingAccessor {
  using offset_policy    = CountingAccessor;
  using element_type     = T;
  using reference        = T&;
  using data_handle_type = T*;

private:
  std::atomic<std::size_t>* count_ = nullptr;

public:
  constexpr CountingAccessor() noexcept = default;
  explicit constexpr CountingAccessor(std::atomic<std::size_t>* count) noexcept : count_(count) {}

  constexpr auto access(data_handle_type p, std::size_t i) const noexcept -> reference {
    if (count_ != nullptr) {
      count_->fetch_add(1, std::memory_order_relaxed);
    }
    return p[i];
  }

  constexpr auto offset(data_handle_type p, std::size_t i) const noexcept -> data_handle_type {
    return p + i;
  }
};

TEST_CASE("iai-md-copy.compile-time-contracts", "[iai-md-copy]") {
  using Mat      = std::mdspan<double, std::dextents<std::size_t, 2>>;
  using ConstMat = std::mdspan<const double, std::dextents<std::size_t, 2>>;
  using Vec      = std::mdspan<double, std::dextents<std::size_t, 1>>;
  using St8      = std::mdspan<double, std::extents<std::size_t, 8, 8>>;
  using St6      = std::mdspan<double, std::extents<std::size_t, 6, 8>>;

  auto out_ij   = iai::out<I, J>(Mat{});
  auto out_ji   = iai::out<J, I>(Mat{});
  auto out_id   = iai::out<I, J>(Mat{}, 0.0);
  auto inout_ij = iai::inout<I, J>(Mat{});
  auto in_ij    = iai::in<I, J>(Mat{});
  auto in_cij   = iai::in<I, J>(ConstMat{});
  auto in_j     = iai::in<J>(Vec{});
  auto in_ik    = iai::in<I, K>(Mat{});

  // Valid projected and direct forms.
  static_assert(can_md_copy<decltype(out_ij), decltype(in_ij)>);
  static_assert(can_md_copy<decltype(out_ij), decltype(in_cij)>);
  static_assert(can_md_copy<decltype(out_ji), decltype(in_ij)>);
  static_assert(can_md_copy<Mat, Mat>);
  static_assert(can_md_copy<Mat, ConstMat>);
  static_assert(can_md_copy<St8, Mat>);

  // Rejects inout, 2-arg out(view, identity), broadcasts, mismatched axes/ranks, const dst, and static mismatches.
  static_assert(!can_md_copy<decltype(inout_ij), decltype(in_ij)>);
  static_assert(!can_md_copy<decltype(out_id), decltype(in_ij)>);
  static_assert(!can_md_copy<decltype(out_ij), decltype(in_j)>);
  static_assert(!can_md_copy<decltype(out_ij), decltype(in_ik)>);
  static_assert(!can_md_copy<ConstMat, Mat>);
  static_assert(!can_md_copy<Mat, Vec>);
  static_assert(!can_md_copy<St8, St6>);
  static_assert(!can_md_copy<decltype(iai::out<I, J>(St8{nullptr})), decltype(iai::in<I, J>(St6{nullptr}))>);
}

template <class Layout>
auto verify_bulk_memcpy_layout() -> void {
  constexpr std::size_t M = 16;
  constexpr std::size_t N = 12;
  using Exts              = std::dextents<std::size_t, 2>;
  using Span              = std::mdspan<double, Exts, Layout>;
  using ConstSpan         = std::mdspan<const double, Exts, Layout>;

  std::vector<double> src_buf(M * N);
  std::vector<double> dst_buf(M * N, -1.0);
  const Span src(src_buf.data(), M, N);
  const ConstSpan csrc(src_buf.data(), M, N);
  const Span dst(dst_buf.data(), M, N);

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      src[i, j] = static_cast<double>(i * 100 + j) + 0.25;
    }
  }

  CHECK(
    iai::detail::inspect_md_copy_path(iai::out<I, J>(dst), iai::in<I, J>(src))
    == iai::detail::md_copy_path::bulk_memcpy
  );
  CHECK(iai::detail::inspect_md_copy_path(dst, csrc) == iai::detail::md_copy_path::bulk_memcpy);

  // Projected copy.
  iai::md_copy(iai::out<I, J>(dst), iai::in<I, J>(csrc));
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((dst[i, j]), Catch::Matchers::WithinULP((src[i, j]), 4));
    }
  }

  // Direct mdspan copy.
  std::ranges::fill(dst_buf, -2.0);
  iai::md_copy(dst, src);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((dst[i, j]), Catch::Matchers::WithinULP((src[i, j]), 4));
    }
  }

  // Self-copy no-op (must not invoke UB memcpy on identical pointers).
  iai::md_copy(dst, dst);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((dst[i, j]), Catch::Matchers::WithinULP((src[i, j]), 4));
    }
  }
}

TEST_CASE("iai-md-copy.projection-controls-bulk-copy-on-square-tiles", "[iai-md-copy][execution]") {
  using view = std::mdspan<int, std::extents<std::size_t, 8, 8>, layout_tiled::layout_rtl<2, 2>>;
  std::array<int, 64> src{}, dst{};
  const auto output     = iai::out<I, J>(view(dst.data()));
  const auto same       = iai::in<I, J>(view(src.data()));
  const auto transposed = iai::in<J, I>(view(src.data()));

  CHECK(iai::detail::inspect_md_copy_path(output, same) == iai::detail::md_copy_path::bulk_memcpy);
  CHECK(iai::detail::inspect_md_map_path(output, same) == iai::detail::md_map_path::flat_dense);
  CHECK(iai::detail::inspect_md_copy_path(output, transposed) == iai::detail::md_copy_path::map_conversion);
  CHECK(iai::detail::inspect_md_map_path(output, transposed) == iai::detail::md_map_path::blocked_conversion);
}

TEST_CASE("iai-md-copy.bulk-memcpy-all-dense-layouts-and-large-buffer", "[iai-md-copy]") {
  verify_bulk_memcpy_layout<std::layout_right>();
  verify_bulk_memcpy_layout<std::layout_left>();
  verify_bulk_memcpy_layout<layout_tiled::layout_rtr<4, 4>>();
  verify_bulk_memcpy_layout<layout_tiled::layout_rtl<4, 4>>();
  verify_bulk_memcpy_layout<layout_tiled::layout_ltr<4, 4>>();
  verify_bulk_memcpy_layout<layout_tiled::layout_ltl<4, 4>>();

  // Large buffer (>= 512 KiB) exercises the parallel OpenMP chunked memcpy branch when enabled.
  constexpr std::size_t M = 256;
  constexpr std::size_t N = 256;
  std::vector<double> src_buf(M * N);
  std::vector<double> dst_buf(M * N, 0.0);
  for (std::size_t idx = 0; idx < M * N; ++idx) {
    src_buf[idx] = static_cast<double>(idx) * 0.125;
  }
  const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<8, 8>> src(src_buf.data(), M, N);
  const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<8, 8>> dst(dst_buf.data(), M, N);
  CHECK(iai::detail::inspect_md_copy_path(dst, src) == iai::detail::md_copy_path::bulk_memcpy);
  iai::md_copy(dst, src);
  for (std::size_t idx = 0; idx < M * N; ++idx) {
    CHECK_THAT(dst_buf[idx], Catch::Matchers::WithinULP(src_buf[idx], 4));
  }
}

TEST_CASE("iai-md-copy.layout-conversion-retiling-transpose-and-type-conversion", "[iai-md-copy]") {
  constexpr std::size_t M = 24;
  constexpr std::size_t N = 24;
  std::vector<double> row_buf(M * N);
  std::vector<double> t46_buf(M * N, 0.0);
  std::vector<double> t64_buf(M * N, 0.0);
  std::vector<double> tr_buf(N * M, 0.0);
  std::vector<float> flt_buf(M * N, 0.0F);

  const std::mdspan<double, std::dextents<std::size_t, 2>> row(row_buf.data(), M, N);
  const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 6>> t46(t46_buf.data(), M, N);
  const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_ltl<6, 4>> t64(t64_buf.data(), M, N);
  const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtl<4, 6>> tr(tr_buf.data(), N, M);
  const std::mdspan<float, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 6>> flt(flt_buf.data(), M, N);

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      row[i, j] = static_cast<double>(i * 31 + j) * 0.5;
    }
  }

  // 1. Direct mdspan layout conversion: layout_right -> layout_rtr<4, 6>.
  CHECK(iai::detail::inspect_md_copy_path(t46, row) == iai::detail::md_copy_path::map_conversion);
  iai::md_copy(t46, row);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((t46[i, j]), Catch::Matchers::WithinULP((row[i, j]), 4));
    }
  }

  // 2. Non-divisible retiling + outer/inner order change: layout_rtr<4, 6> -> layout_ltl<6, 4>.
  CHECK(iai::detail::inspect_md_copy_path(t64, t46) == iai::detail::md_copy_path::map_conversion);
  iai::md_copy(t64, t46);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((t64[i, j]), Catch::Matchers::WithinULP((row[i, j]), 4));
    }
  }

  // 3. Projected transpose: out<J, I>(tr), in<I, J>(t64).
  CHECK(
    iai::detail::inspect_md_copy_path(iai::out<J, I>(tr), iai::in<I, J>(t64))
    == iai::detail::md_copy_path::map_conversion
  );
  iai::md_copy(iai::out<J, I>(tr), iai::in<I, J>(t64));
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((tr[j, i]), Catch::Matchers::WithinULP((row[i, j]), 4));
    }
  }

  // 4. Cross-type conversion on identical tiled mapping (must NOT memcpy; converts double -> float).
  CHECK(iai::detail::inspect_md_copy_path(flt, t46) == iai::detail::md_copy_path::map_conversion);
  iai::md_copy(flt, t46);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((flt[i, j]), Catch::Matchers::WithinULP(static_cast<float>(row[i, j]), 4));
    }
  }
}

TEST_CASE("iai-md-copy.non-trivial-types-custom-accessor-and-empty", "[iai-md-copy]") {
  // 1. Non-trivially-copyable type (std::string) must use map_conversion, not memcpy.
  {
    std::vector<std::string> src_buf = {"a", "bb", "ccc", "dddd", "eeeee", "ffffff"};
    std::vector<std::string> dst_buf(6);
    const std::mdspan<std::string, std::dextents<std::size_t, 2>> src(src_buf.data(), 2, 3);
    const std::mdspan<std::string, std::dextents<std::size_t, 2>> dst(dst_buf.data(), 2, 3);
    CHECK(iai::detail::inspect_md_copy_path(dst, src) == iai::detail::md_copy_path::map_conversion);
    iai::md_copy(dst, src);
    for (std::size_t i = 0; i < 2; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        CHECK((dst[i, j]) == (src[i, j]));
      }
    }
  }

  // 2. Non-default-constructible trivially copyable type works on both bulk_memcpy and conversion.
  {
    std::vector<NonDefaultCopyable> src_buf(16, NonDefaultCopyable{0});
    std::vector<NonDefaultCopyable> dst_buf(16, NonDefaultCopyable{-1});
    for (std::size_t idx = 0; idx < 16; ++idx) {
      src_buf[idx] = NonDefaultCopyable{static_cast<int>(idx + 1)};
    }
    const std::mdspan<NonDefaultCopyable, std::dextents<std::size_t, 2>> src(src_buf.data(), 4, 4);
    const std::mdspan<NonDefaultCopyable, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<2, 2>> dst(
      dst_buf.data(),
      4,
      4
    );
    iai::md_copy(dst, src);
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        CHECK((dst[i, j].value()) == (src[i, j].value()));
      }
    }
  }

  // 3. Custom accessor is respected (must NOT bypass via bulk_memcpy).
  {
    std::atomic<std::size_t> reads{0};
    std::atomic<std::size_t> writes{0};
    std::vector<double> src_buf(16, 4.5);
    std::vector<double> dst_buf(16, 0.0);
    const layout_tiled::layout_rtr<4, 4>::mapping<std::dextents<std::size_t, 2>> map(
      std::dextents<std::size_t, 2>{4, 4}
    );
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>, CountingAccessor<double>>
      src(src_buf.data(), map, CountingAccessor<double>{&reads});
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>, CountingAccessor<double>>
      dst(dst_buf.data(), map, CountingAccessor<double>{&writes});
    CHECK(iai::detail::inspect_md_copy_path(dst, src) == iai::detail::md_copy_path::map_conversion);
    iai::md_copy(dst, src);
    CHECK(reads.load() == 16U);
    CHECK(writes.load() == 16U);
    for (double v : dst_buf) {
      CHECK_THAT(v, Catch::Matchers::WithinULP(4.5, 4));
    }
  }

  // 4. Empty mdspans (0 extent) do not dereference null or crash.
  {
    const std::mdspan<double, std::dextents<std::size_t, 2>> empty_src(nullptr, 0, 8);
    const std::mdspan<double, std::dextents<std::size_t, 2>> empty_dst(nullptr, 0, 8);
    iai::md_copy(empty_dst, empty_src);
  }
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
TEST_CASE("iai-md-copy.submdspan-and-strided-views", "[iai-md-copy]") {
  constexpr std::size_t M = 16;
  constexpr std::size_t N = 16;
  using TSpan             = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>>;
  std::vector<double> src_buf(M * N);
  std::vector<double> dst_buf(M * N, -1.0);
  const TSpan src(src_buf.data(), M, N);
  const TSpan dst(dst_buf.data(), M, N);

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      src[i, j] = static_cast<double>(i * 100 + j);
    }
  }

  // 1. Unaligned tiled subview -> dense layout_right buffer.
  {
    const auto sub_src = std::submdspan(src, std::pair{1, 13}, std::pair{2, 14});
    std::vector<double> dense_buf(std::size_t{12} * 12, 0.0);
    const std::mdspan<double, std::dextents<std::size_t, 2>> dense_dst(dense_buf.data(), 12, 12);
    CHECK(iai::detail::inspect_md_copy_path(dense_dst, sub_src) == iai::detail::md_copy_path::map_conversion);
    iai::md_copy(dense_dst, sub_src);
    for (std::size_t i = 0; i < 12; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        CHECK_THAT((dense_dst[i, j]), Catch::Matchers::WithinULP((src[i + 1, j + 2]), 4));
      }
    }
  }

  // 2. Mismatched phase tiled subviews.
  {
    const auto sub_src = std::submdspan(src, std::pair{1, 11}, std::pair{2, 12});
    const auto sub_dst = std::submdspan(dst, std::pair{3, 13}, std::pair{1, 11});
    CHECK(iai::detail::inspect_md_copy_path(sub_dst, sub_src) == iai::detail::md_copy_path::map_conversion);
    iai::md_copy(sub_dst, sub_src);
    for (std::size_t i = 0; i < 10; ++i) {
      for (std::size_t j = 0; j < 10; ++j) {
        CHECK_THAT((sub_dst[i, j]), Catch::Matchers::WithinULP((sub_src[i, j]), 4));
      }
    }
  }

  // 3. Strided slice copy.
  {
    const auto strided_src = std::submdspan(
      src,
      std::range_slice<std::size_t, std::size_t, std::size_t>{1, 12, 2},
      std::range_slice<std::size_t, std::size_t, std::size_t>{0, 14, 2}
    );
    std::vector<double> out_buf(std::size_t{6} * 7, 0.0);
    const std::mdspan<double, std::dextents<std::size_t, 2>> out_v(out_buf.data(), 6, 7);
    iai::md_copy(out_v, strided_src);
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 7; ++j) {
        CHECK_THAT((out_v[i, j]), Catch::Matchers::WithinULP((strided_src[i, j]), 4));
      }
    }
  }
}
#endif

} // namespace
