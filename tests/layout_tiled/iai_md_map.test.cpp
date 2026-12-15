// tests/layout_tiled/iai_md_map.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <iai/md_map.hpp>
#include <iai/md_reduce.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_ltr.hpp>
#include <layout_tiled/layout_rtl.hpp>
#include <layout_tiled/layout_rtr.hpp>

namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;

template <class... Args>
concept can_md_map = requires(Args&&... args) { iai::md_map(std::forward<Args>(args)...); };

template <std::size_t RedAxis, class... Args>
concept can_md_reduce = requires(Args&&... args) { iai::md_reduce<RedAxis>(std::forward<Args>(args)...); };

struct NonDefaultValue {
private:
  int v_;

public:
  NonDefaultValue() = delete;
  explicit constexpr NonDefaultValue(int x) noexcept : v_(x) {}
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

struct CustomRowMajorLayout {
  template <class Extents>
  struct mapping {
    using extents_type = Extents;
    using index_type   = typename extents_type::index_type;
    using size_type    = typename extents_type::size_type;
    using rank_type    = typename extents_type::rank_type;
    using layout_type  = CustomRowMajorLayout;

  private:
    extents_type exts_;

  public:
    constexpr explicit mapping(extents_type exts) noexcept : exts_(exts) {}

    [[nodiscard]] constexpr auto extents() const noexcept -> const extents_type& {
      return exts_;
    }
    [[nodiscard]] constexpr auto required_span_size() const noexcept -> size_type {
      size_type prod = 1;
      for (rank_type r = 0; r < extents_type::rank(); ++r) {
        prod *= static_cast<size_type>(exts_.extent(r));
      }
      return prod;
    }
    [[nodiscard]] constexpr auto operator()(index_type i, index_type j) const noexcept -> index_type {
      return i * exts_.extent(1) + j;
    }
    [[nodiscard]] static constexpr auto is_always_unique() noexcept -> bool {
      return true;
    }
    [[nodiscard]] static constexpr auto is_always_exhaustive() noexcept -> bool {
      return true;
    }
    [[nodiscard]] static constexpr auto is_always_strided() noexcept -> bool {
      return false;
    }
    [[nodiscard]] static constexpr auto is_unique() noexcept -> bool {
      return true;
    }
    [[nodiscard]] static constexpr auto is_exhaustive() noexcept -> bool {
      return true;
    }
    [[nodiscard]] static constexpr auto is_strided() noexcept -> bool {
      return false;
    }
  };
};

TEST_CASE("iai-md-map.compile-time-contracts", "[iai-md-map]") {
  using Mat  = std::mdspan<double, std::dextents<std::size_t, 2>>;
  using Vec  = std::mdspan<double, std::dextents<std::size_t, 1>>;
  using St8  = std::mdspan<double, std::extents<std::size_t, 8, 8>>;
  using St6  = std::mdspan<double, std::extents<std::size_t, 6, 8>>;
  using TMat = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>>;

  auto out_no_id = iai::out<I, J>(Mat{});
  auto out_id    = iai::out<I, J>(Mat{}, 0.0);
  auto inout_v   = iai::inout<I, J>(Mat{});
  auto in_ij     = iai::in<I, J>(Mat{});
  auto in_j      = iai::in<J>(Vec{});
  auto in_k      = iai::in<K>(Vec{});

  auto pure_0 = []() {
    return 1.0;
  };
  auto pure_1 = [](double a) {
    return a * 2.0;
  };
  auto pure_2 = [](double a, double b) {
    return a + b;
  };
  auto mut_1 = [](double& dst, double a) {
    dst = a;
  };

  // Pure value-returning out / inout accepted.
  static_assert(can_md_map<decltype(out_no_id), decltype(pure_0)>);
  static_assert(can_md_map<decltype(out_no_id), decltype(in_ij), decltype(pure_1)>);
  static_assert(can_md_map<decltype(out_no_id), decltype(in_ij), decltype(in_j), decltype(pure_2)>);
  static_assert(can_md_map<decltype(inout_v), decltype(pure_1)>);
  static_assert(can_md_map<decltype(inout_v), decltype(in_ij), decltype(pure_2)>);

  // 2-arg iai::out(view, init) is statically rejected by md_map.
  static_assert(!can_md_map<decltype(out_id), decltype(in_ij), decltype(pure_1)>);
  // Mutating void callbacks are statically rejected by md_map.
  static_assert(!can_md_map<decltype(out_no_id), decltype(in_ij), decltype(mut_1)>);
  static_assert(!can_md_map<decltype(inout_v), decltype(in_ij), decltype(mut_1)>);
  // Input axis not present in output is statically rejected.
  static_assert(!can_md_map<decltype(out_no_id), decltype(in_k), decltype(pure_1)>);
  // Static extent mismatch is statically rejected.
  static_assert(
    !can_md_map<decltype(iai::out<I, J>(St8{nullptr})), decltype(iai::in<I, J>(St6{nullptr})), decltype(pure_1)>
  );

  // md_reduce rejects 1-arg identity-less iai::out(view) and still accepts 2-arg iai::out(view, init).
  auto t_out_no_id = iai::out<I, J>(TMat{});
  auto t_out_id    = iai::out<I, J>(TMat{}, 0.0);
  auto t_in_ik     = iai::in<I, K>(TMat{});
  auto t_in_kj     = iai::in<K, J>(TMat{});
  auto red_upd     = [](double& acc, double a, double b) {
    acc += a * b;
  };
  static_assert(!can_md_reduce<K, decltype(t_out_no_id), decltype(t_in_ik), decltype(t_in_kj), decltype(red_upd)>);
  static_assert(can_md_reduce<K, decltype(t_out_id), decltype(t_in_ik), decltype(t_in_kj), decltype(red_upd)>);
}

template <class Layout>
auto verify_flat_dense_and_broadcast_tiled() -> void {
  constexpr std::size_t M = 16;
  constexpr std::size_t N = 12;
  using Exts              = std::dextents<std::size_t, 2>;
  using Span              = std::mdspan<double, Exts, Layout>;
  using Vec               = std::mdspan<double, std::dextents<std::size_t, 1>>;

  std::vector<double> a_buf(M * N);
  std::vector<double> b_buf(M * N);
  std::vector<double> c_buf(M * N, -1.0);
  std::vector<double> scale_buf(N);
  std::vector<double> bias_buf(M);

  const Span A(a_buf.data(), M, N);
  const Span B(b_buf.data(), M, N);
  const Span C(c_buf.data(), M, N);
  const Vec scale(scale_buf.data(), N);
  const Vec bias(bias_buf.data(), M);

  for (std::size_t i = 0; i < M; ++i) {
    bias[i] = 0.5 * static_cast<double>(i) - 3.0;
    for (std::size_t j = 0; j < N; ++j) {
      A[i, j] = static_cast<double>(i * 17 + j * 3) * 0.25;
      B[i, j] = (static_cast<double>(i) * 5 - static_cast<double>(j) * 7) * 0.125;
    }
  }
  for (std::size_t j = 0; j < N; ++j) {
    scale[j] = 1.5 + 0.1 * static_cast<double>(j);
  }

  // 1. Flat dense identical mappings (0, 1, 2 inputs + inout + in-place).
  CHECK(iai::detail::inspect_md_map_path(iai::out<I, J>(C)) == iai::detail::md_map_path::flat_dense);
  iai::md_map(iai::out<I, J>(C), []() { return 7.5; });
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP(7.5, 4));
    }
  }

  CHECK(
    iai::detail::inspect_md_map_path(iai::out<I, J>(C), iai::in<I, J>(A), iai::in<I, J>(B))
    == iai::detail::md_map_path::flat_dense
  );
  iai::md_map(iai::out<I, J>(C), iai::in<I, J>(A), iai::in<I, J>(B), [](double a, double b) {
    return 2.0 * a - 3.0 * b;
  });
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP((2.0 * A[i, j] - 3.0 * B[i, j]), 4));
    }
  }

  // Exact in-place out(C), in(C) + inout(C).
  iai::md_map(iai::out<I, J>(C), iai::in<I, J>(C), [](double c) { return c + 1.0; });
  iai::md_map(iai::inout<I, J>(C), [](double cur) { return cur * 0.5; });
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP((0.5 * (2.0 * A[i, j] - 3.0 * B[i, j] + 1.0)), 4));
    }
  }

  // 2. Broadcasted affine transform: C(i, j) = A(i, j) * scale(j) + bias(i).
  const auto bcast_path
    = iai::detail::inspect_md_map_path(iai::out<I, J>(C), iai::in<I, J>(A), iai::in<J>(scale), iai::in<I>(bias));
  if constexpr (iai::detail::recognized_layout_tiled_mdspan<Span>) {
    CHECK(bcast_path == iai::detail::md_map_path::tiled_aligned);
  } else {
    CHECK(bcast_path == iai::detail::md_map_path::affine_strided);
  }
  iai::md_map(
    iai::out<I, J>(C),
    iai::in<I, J>(A),
    iai::in<J>(scale),
    iai::in<I>(bias),
    [](double a, double s, double bi) { return a * s + bi; }
  );
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP((A[i, j] * scale[j] + bias[i]), 4));
    }
  }

  // 3. In-place inout with broadcast inputs: C(i, j) += scale(j) - bias(i).
  iai::md_map(iai::inout<I, J>(C), iai::in<J>(scale), iai::in<I>(bias), [](double cur, double s, double bi) {
    return cur + s - bi;
  });
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP((A[i, j] * scale[j] + scale[j]), 4));
    }
  }
}

TEST_CASE("iai-md-map.tile-order-and-inner-order-are-independent", "[iai-md-map][execution]") {
  using shape = std::extents<std::size_t, 6, 8>;
  std::array<int, 48> src{}, dst{};
  const auto input = iai::in<I, J>(std::mdspan<int, shape, std::layout_left>(src.data()));
  const auto check = [&]<class Layout>(bool outer_left) {
    using view        = std::mdspan<int, shape, Layout>;
    const auto output = iai::out<I, J>(view(dst.data()));
    CHECK(iai::detail::inspect_md_map_path(output, input) == iai::detail::md_map_path::tiled_aligned);
    CHECK(iai::detail::md_map_view_outer_is_left(output.view()) == outer_left);
    const auto strides = iai::detail::md_map_binding_strides<decltype(output)>(output);
    CHECK(strides == (std::array<std::size_t, 2>{1, 2}));
    const auto order = iai::detail::md_map_choose_inner_order(strides, iai::detail::md_map_view_inner_is_left<view>());
    CHECK(order == (std::array<std::size_t, 2>{1, 0}));
  };
  check.template operator()<layout_tiled::layout_rtl<2, 4>>(false);
  check.template operator()<layout_tiled::layout_ltl<2, 4>>(true);
}

TEST_CASE("iai-md-map.flat-dense-and-broadcast-all-layouts", "[iai-md-map]") {
  verify_flat_dense_and_broadcast_tiled<std::layout_right>();
  verify_flat_dense_and_broadcast_tiled<std::layout_left>();
  verify_flat_dense_and_broadcast_tiled<layout_tiled::layout_rtr<4, 4>>();
  verify_flat_dense_and_broadcast_tiled<layout_tiled::layout_rtl<4, 4>>();
  verify_flat_dense_and_broadcast_tiled<layout_tiled::layout_ltr<4, 4>>();
  verify_flat_dense_and_broadcast_tiled<layout_tiled::layout_ltl<4, 4>>();
}

TEST_CASE("iai-md-map.layout-conversion-retiling-and-transpose", "[iai-md-map]") {
  // 1. Non-square affine transpose (37 x 53).
  {
    constexpr std::size_t M = 37;
    constexpr std::size_t N = 53;
    std::vector<double> src_buf(M * N);
    std::vector<double> dst_buf(N * M, 0.0);
    const std::mdspan<double, std::dextents<std::size_t, 2>> src(src_buf.data(), M, N);
    const std::mdspan<double, std::dextents<std::size_t, 2>> dst(dst_buf.data(), N, M);
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        src[i, j] = static_cast<double>(i * 100 + j);
      }
    }
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<J, I>(dst), iai::in<I, J>(src))
      == iai::detail::md_map_path::blocked_conversion
    );
    iai::md_map(iai::out<J, I>(dst), iai::in<I, J>(src), [](double x) { return x * 3.0 + 1.0; });
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        CHECK_THAT((dst[j, i]), Catch::Matchers::WithinULP((src[i, j] * 3.0 + 1.0), 4));
      }
    }
  }

  // 2. Non-divisible retiling: layout_rtr<4, 6> -> layout_rtr<6, 4> (24 x 24).
  {
    constexpr std::size_t M = 24;
    constexpr std::size_t N = 24;
    std::vector<double> src_buf(M * N);
    std::vector<double> dst_buf(M * N, 0.0);
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 6>> src(src_buf.data(), M, N);
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<6, 4>> dst(dst_buf.data(), M, N);
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        src[i, j] = static_cast<double>(i * 31 + j * 7);
      }
    }
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(dst), iai::in<I, J>(src))
      == iai::detail::md_map_path::blocked_conversion
    );
    iai::md_map(iai::out<I, J>(dst), iai::in<I, J>(src), [](double x) { return -x; });
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        CHECK_THAT((dst[i, j]), Catch::Matchers::WithinULP((-src[i, j]), 4));
      }
    }
  }

  // 3. Tiled <-> layout_right & layout_left & tiled transpose (32 x 48).
  {
    constexpr std::size_t M = 32;
    constexpr std::size_t N = 48;
    std::vector<double> row_buf(M * N);
    std::vector<double> col_buf(M * N, 0.0);
    std::vector<double> rtr_buf(M * N, 0.0);
    std::vector<double> rtl_buf(M * N, 0.0);
    std::vector<double> tr_buf(N * M, 0.0);
    const std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_right> row_v(row_buf.data(), M, N);
    const std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left> col_v(col_buf.data(), M, N);
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<8, 8>> rtr_v(
      rtr_buf.data(),
      M,
      N
    );
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtl<8, 8>> rtl_v(
      rtl_buf.data(),
      M,
      N
    );
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<8, 8>> tr_v(tr_buf.data(), N, M);

    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        row_v[i, j] = static_cast<double>(i) * 1.25 - static_cast<double>(j) * 0.5;
      }
    }
    // layout_right -> layout_rtr<8, 8> (matching unit-stride J axis -> tiled_aligned).
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(rtr_v), iai::in<I, J>(row_v))
      == iai::detail::md_map_path::tiled_aligned
    );
    iai::md_map(iai::out<I, J>(rtr_v), iai::in<I, J>(row_v), [](double x) { return x + 2.0; });

    // layout_rtr<8, 8> -> layout_rtl<8, 8> (transposed inner axis -> blocked_conversion).
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(rtl_v), iai::in<I, J>(rtr_v))
      == iai::detail::md_map_path::blocked_conversion
    );
    iai::md_map(iai::out<I, J>(rtl_v), iai::in<I, J>(rtr_v), [](double x) { return x * 2.0; });

    // layout_rtl<8, 8> -> layout_left (blocked_conversion).
    iai::md_map(iai::out<I, J>(col_v), iai::in<I, J>(rtl_v), [](double x) { return x - 1.0; });

    // Tiled transpose: rtr_v(I, J) -> tr_v(J, I).
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<J, I>(tr_v), iai::in<I, J>(rtr_v))
      == iai::detail::md_map_path::blocked_conversion
    );
    iai::md_map(iai::out<J, I>(tr_v), iai::in<I, J>(rtr_v), [](double x) { return x; });

    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        const double expected_rtr = row_v[i, j] + 2.0;
        CHECK_THAT((rtr_v[i, j]), Catch::Matchers::WithinULP(expected_rtr, 4));
        CHECK_THAT((rtl_v[i, j]), Catch::Matchers::WithinULP(expected_rtr * 2.0, 4));
        CHECK_THAT((col_v[i, j]), Catch::Matchers::WithinULP(expected_rtr * 2.0 - 1.0, 4));
        CHECK_THAT((tr_v[j, i]), Catch::Matchers::WithinULP(expected_rtr, 4));
      }
    }
  }
}

TEST_CASE("iai-md-map.rank3-and-non-zero-axes-and-strided", "[iai-md-map]") {
  constexpr std::size_t B  = 2;
  constexpr std::size_t X  = 5;
  constexpr std::size_t Y  = 9;
  constexpr std::size_t NB = 8;
  constexpr std::size_t NX = 12;
  constexpr std::size_t NY = 8;
  std::vector<double> in_buf(NB * NX * NY);
  std::vector<double> out_buf(NB * NX * NY, 0.0);
  std::vector<double> bias_buf(NB);

  const std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<4, 4, 4>>
    in_v(in_buf.data(), NB, NX, NY);
  const std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtl<2, 4, 2>>
    out_v(out_buf.data(), NB, NX, NY);
  const std::mdspan<double, std::dextents<std::size_t, 1>> bias_v(bias_buf.data(), NB);

  for (std::size_t b = 0; b < NB; ++b) {
    bias_v[b] = 10.0 * static_cast<double>(b);
    for (std::size_t x = 0; x < NX; ++x) {
      for (std::size_t y = 0; y < NY; ++y) {
        in_v[b, x, y] = static_cast<double>(b * 100 + x * 10 + y);
      }
    }
  }

  iai::md_map(iai::out<B, X, Y>(out_v), iai::in<B, X, Y>(in_v), iai::in<B>(bias_v), [](double v, double bi) {
    return v + bi;
  });
  for (std::size_t b = 0; b < NB; ++b) {
    for (std::size_t x = 0; x < NX; ++x) {
      for (std::size_t y = 0; y < NY; ++y) {
        CHECK_THAT((out_v[b, x, y]), Catch::Matchers::WithinULP((in_v[b, x, y] + bias_v[b]), 4));
      }
    }
  }

  // Non-unit layout_stride 1D & 2D.
  std::vector<double> s_in(24, 0.0);
  std::vector<double> s_out(24, -1.0);
  for (std::size_t idx = 0; idx < s_in.size(); ++idx) {
    s_in[idx] = static_cast<double>(idx);
  }
  const std::layout_stride::mapping<std::dextents<std::size_t, 1>> map1(
    std::dextents<std::size_t, 1>{10},
    std::array<std::size_t, 1>{2}
  );
  const std::mdspan<double, std::dextents<std::size_t, 1>, std::layout_stride> sv_in(s_in.data(), map1);
  const std::mdspan<double, std::dextents<std::size_t, 1>, std::layout_stride> sv_out(s_out.data(), map1);
  CHECK(
    iai::detail::inspect_md_map_path(iai::out<I>(sv_out), iai::in<I>(sv_in))
    == iai::detail::md_map_path::affine_strided
  );
  iai::md_map(iai::out<I>(sv_out), iai::in<I>(sv_in), [](double x) { return x * 4.0; });
  for (std::size_t idx = 0; idx < 10; ++idx) {
    CHECK_THAT(sv_out[idx], Catch::Matchers::WithinULP(sv_in[idx] * 4.0, 4));
    CHECK_THAT(s_out[2 * idx + 1], Catch::Matchers::WithinULP(-1.0, 4));
  }
}

TEST_CASE("iai-md-map.custom-layout-custom-accessor-non-default-and-empty", "[iai-md-map]") {
  // 1. Custom layout -> direct_fallback + non-default-constructible value type.
  {
    std::vector<NonDefaultValue> src_buf(12, NonDefaultValue{0});
    std::vector<NonDefaultValue> dst_buf(12, NonDefaultValue{-1});
    for (std::size_t idx = 0; idx < 12; ++idx) {
      src_buf[idx] = NonDefaultValue{static_cast<int>(idx + 1)};
    }
    const CustomRowMajorLayout::mapping<std::dextents<std::size_t, 2>> map(std::dextents<std::size_t, 2>{3, 4});
    const std::mdspan<NonDefaultValue, std::dextents<std::size_t, 2>, CustomRowMajorLayout> src(src_buf.data(), map);
    const std::mdspan<NonDefaultValue, std::dextents<std::size_t, 2>, CustomRowMajorLayout> dst(dst_buf.data(), map);

    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(dst), iai::in<I, J>(src))
      == iai::detail::md_map_path::direct_fallback
    );
    iai::md_map(iai::out<I, J>(dst), iai::in<I, J>(src), [](const NonDefaultValue& x) {
      return NonDefaultValue{x.value() * 10};
    });
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        CHECK((dst[i, j].value()) == (src[i, j].value() * 10));
      }
    }
  }

  // 2. Custom accessor is respected.
  {
    std::atomic<std::size_t> in_reads{0};
    std::atomic<std::size_t> out_writes{0};
    std::vector<double> a_buf(16, 2.0);
    std::vector<double> c_buf(16, 0.0);
    const layout_tiled::layout_rtr<4, 4>::mapping<std::dextents<std::size_t, 2>> map(
      std::dextents<std::size_t, 2>{4, 4}
    );
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>, CountingAccessor<double>>
      A(a_buf.data(), map, CountingAccessor<double>{&in_reads});
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>, CountingAccessor<double>>
      C(c_buf.data(), map, CountingAccessor<double>{&out_writes});
    iai::md_map(iai::out<I, J>(C), iai::in<I, J>(A), [](double x) { return x + 5.0; });
    CHECK(in_reads.load() == 16U);
    CHECK(out_writes.load() == 16U);
    for (double v : c_buf) {
      CHECK_THAT(v, Catch::Matchers::WithinULP(7.0, 4));
    }
  }

  // 3. Empty (0-extent) mdspans do not crash or dereference null.
  {
    const std::mdspan<double, std::dextents<std::size_t, 2>> empty_a(nullptr, 0, 8);
    const std::mdspan<double, std::dextents<std::size_t, 2>> empty_c(nullptr, 0, 8);
    iai::md_map(iai::out<I, J>(empty_c), iai::in<I, J>(empty_a), [](double x) { return x; });
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>> empty_ta(nullptr, 0, 8);
    const std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>> empty_tc(nullptr, 0, 8);
    iai::md_map(iai::out<I, J>(empty_tc), iai::in<I, J>(empty_ta), [](double x) { return x; });
  }
}

#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)
TEST_CASE("iai-md-map.submdspan-aligned-unaligned-and-strided", "[iai-md-map]") {
  constexpr std::size_t M = 16;
  constexpr std::size_t N = 16;
  using TSpan             = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 4>>;
  std::vector<double> a_buf(M * N);
  std::vector<double> c_buf(M * N, -99.0);
  const TSpan A(a_buf.data(), M, N);
  const TSpan C(c_buf.data(), M, N);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      A[i, j] = static_cast<double>(i * 100 + j);
    }
  }

  // 1. Unaligned Tier 2 submdspan [1..15, 1..15) with matching phases -> tiled_aligned.
  {
    auto subA
      = std::submdspan(A, std::pair<std::size_t, std::size_t>{1, 15}, std::pair<std::size_t, std::size_t>{1, 15});
    auto subC
      = std::submdspan(C, std::pair<std::size_t, std::size_t>{1, 15}, std::pair<std::size_t, std::size_t>{1, 15});
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(subC), iai::in<I, J>(subA))
      == iai::detail::md_map_path::tiled_aligned
    );
    iai::md_map(iai::out<I, J>(subC), iai::in<I, J>(subA), [](double x) { return x + 1.5; });
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        if (i >= 1 && i < 15 && j >= 1 && j < 15) {
          CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP((A[i, j] + 1.5), 4));
        } else {
          CHECK_THAT((C[i, j]), Catch::Matchers::WithinULP(-99.0, 4));
        }
      }
    }
  }

  // 2. Mismatched phases: A[1..13, 2..14) -> C[2..14, 1..13) -> blocked_conversion.
  {
    std::ranges::fill(c_buf, -50.0);
    auto subA
      = std::submdspan(A, std::pair<std::size_t, std::size_t>{1, 13}, std::pair<std::size_t, std::size_t>{2, 14});
    auto subC
      = std::submdspan(C, std::pair<std::size_t, std::size_t>{2, 14}, std::pair<std::size_t, std::size_t>{1, 13});
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(subC), iai::in<I, J>(subA))
      == iai::detail::md_map_path::blocked_conversion
    );
    iai::md_map(iai::out<I, J>(subC), iai::in<I, J>(subA), [](double x) { return x * 2.0; });
    for (std::size_t i = 0; i < 12; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        CHECK_THAT((subC[i, j]), Catch::Matchers::WithinULP((subA[i, j] * 2.0), 4));
      }
    }
  }

  // 3. Complete single-tile submdspan -> flat_dense; partial single-tile submdspan -> affine_strided.
  {
    auto tileA
      = std::submdspan(A, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{8, 12});
    auto tileC
      = std::submdspan(C, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{8, 12});
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(tileC), iai::in<I, J>(tileA))
      == iai::detail::md_map_path::flat_dense
    );
    iai::md_map(iai::out<I, J>(tileC), iai::in<I, J>(tileA), [](double x) { return x - 5.0; });
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        CHECK_THAT((tileC[i, j]), Catch::Matchers::WithinULP((tileA[i, j] - 5.0), 4));
      }
    }

    auto partA
      = std::submdspan(A, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{8, 11});
    auto partC
      = std::submdspan(C, std::pair<std::size_t, std::size_t>{4, 8}, std::pair<std::size_t, std::size_t>{8, 11});
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(partC), iai::in<I, J>(partA))
      == iai::detail::md_map_path::affine_strided
    );
    iai::md_map(iai::out<I, J>(partC), iai::in<I, J>(partA), [](double x) { return x - 2.0; });
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        CHECK_THAT((partC[i, j]), Catch::Matchers::WithinULP((partA[i, j] - 2.0), 4));
      }
    }
  }

  // 4. Non-unit stride range_slice -> direct_fallback.
  {
    std::ranges::fill(c_buf, -7.0);
    auto stridedA = std::submdspan(
      A,
      std::range_slice<std::size_t, std::size_t, std::size_t>{0, 16, 2},
      std::range_slice<std::size_t, std::size_t, std::size_t>{0, 16, 2}
    );
    auto stridedC = std::submdspan(
      C,
      std::range_slice<std::size_t, std::size_t, std::size_t>{0, 16, 2},
      std::range_slice<std::size_t, std::size_t, std::size_t>{0, 16, 2}
    );
    CHECK(
      iai::detail::inspect_md_map_path(iai::out<I, J>(stridedC), iai::in<I, J>(stridedA))
      == iai::detail::md_map_path::direct_fallback
    );
    iai::md_map(iai::out<I, J>(stridedC), iai::in<I, J>(stridedA), [](double x) { return x + 3.0; });
    for (std::size_t i = 0; i < 8; ++i) {
      for (std::size_t j = 0; j < 8; ++j) {
        CHECK_THAT((stridedC[i, j]), Catch::Matchers::WithinULP((stridedA[i, j] + 3.0), 4));
      }
    }
  }
}
#endif

} // namespace
