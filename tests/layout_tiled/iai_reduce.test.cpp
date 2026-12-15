// tests/layout_tiled/iai_reduce.test.cpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <iai/md_reduce.hpp>
#include <layout_tiled/layout_ltl.hpp>
#include <layout_tiled/layout_rtr.hpp>

#include "check_assertion.hpp"

namespace {

constexpr std::size_t I = 0;
constexpr std::size_t J = 1;
constexpr std::size_t K = 2;
constexpr std::size_t L = 3;

template <class Layout, std::size_t Rank>
using dynamic_mdspan = std::mdspan<double, std::dextents<std::size_t, Rank>, Layout>;

template <class... Arguments>
concept can_reduce_k = requires(Arguments... arguments) { iai::md_reduce<K>(arguments...); };

template <class... Arguments>
concept can_reduce_kk = requires(Arguments... arguments) { iai::md_reduce<K, K>(arguments...); };

template <class View>
concept can_bind_one_axis = requires(View view) { iai::in<I>(view); };

template <class View>
concept can_bind_duplicate_axes = requires(View view) { iai::in<I, I>(view); };

TEST_CASE("iai-reduce.gemm-out-and-inout-inner-right", "[iai-reduce]") {
  using layout = layout_tiled::layout_rtr<2, 2>;
  std::array<double, 16> a_storage{};
  std::array<double, 16> b_storage{};
  std::array<double, 16> c_storage{};
  auto a = dynamic_mdspan<layout, 2>(a_storage.data(), 4, 4);
  auto b = dynamic_mdspan<layout, 2>(b_storage.data(), 4, 4);
  auto c = dynamic_mdspan<layout, 2>(c_storage.data(), 4, 4);

  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      a[i, j] = static_cast<double>(2 * i + j + 1);
      b[i, j] = static_cast<double>(i == j ? 2 : 0);
      c[i, j] = -1.0;
    }
  }

  iai::md_reduce<K>(iai::out<I, J>(c, 0.0), iai::in<I, K>(a), iai::in<K, J>(b), [](auto& result, auto lhs, auto rhs) {
    result += lhs * rhs;
  });
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK_THAT((c[i, j]), Catch::Matchers::WithinULP((2.0 * a[i, j]), 4));
      c[i, j] = 3.0;
    }
  }

  iai::md_reduce<K>(iai::inout<I, J>(c), iai::in<I, K>(a), iai::in<K, J>(b), [](auto& result, auto lhs, auto rhs) {
    result += lhs * rhs;
  });
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK_THAT((c[i, j]), Catch::Matchers::WithinULP((3.0 + 2.0 * a[i, j]), 4));
    }
  }
}

TEST_CASE("iai-reduce.batched-rank-three-contraction", "[iai-reduce]") {
  using layout = layout_tiled::layout_rtr<1, 2, 2>;
  std::array<double, 32> a_storage{};
  std::array<double, 32> b_storage{};
  std::array<double, 32> c_storage{};
  auto a = dynamic_mdspan<layout, 3>(a_storage.data(), 2, 4, 4);
  auto b = dynamic_mdspan<layout, 3>(b_storage.data(), 2, 4, 4);
  auto c = dynamic_mdspan<layout, 3>(c_storage.data(), 2, 4, 4);

  for (std::size_t batch = 0; batch < 2; ++batch) {
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        a[batch, i, j] = static_cast<double>(batch + i + j);
        b[batch, i, j] = static_cast<double>(i == j);
      }
    }
  }

  iai::md_reduce<K>(
    iai::out<I, J, L>(c, 0.0),
    iai::in<I, J, K>(a),
    iai::in<I, K, L>(b),
    [](auto& result, auto lhs, auto rhs) { result += lhs * rhs; }
  );
  for (std::size_t batch = 0; batch < 2; ++batch) {
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 0; j < 4; ++j) {
        CHECK_THAT((c[batch, i, j]), Catch::Matchers::WithinULP((a[batch, i, j]), 4));
      }
    }
  }
}

TEST_CASE("iai-reduce.rank-four-with-two-reduction-axes", "[iai-reduce]") {
  using output_layout = layout_tiled::layout_rtr<1, 2>;
  using lhs_layout    = layout_tiled::layout_rtr<1, 2, 2>;
  using rhs_layout    = layout_tiled::layout_rtr<2, 2, 2>;
  std::array<double, 8> output_storage{};
  std::array<double, 64> lhs_storage{};
  std::array<double, 64> rhs_storage{};
  auto output = dynamic_mdspan<output_layout, 2>(output_storage.data(), 2, 4);
  auto lhs    = dynamic_mdspan<lhs_layout, 3>(lhs_storage.data(), 2, 4, 4);
  auto rhs    = dynamic_mdspan<rhs_layout, 3>(rhs_storage.data(), 4, 4, 4);

  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t k = 0; k < 4; ++k) {
      for (std::size_t l_idx = 0; l_idx < 4; ++l_idx) {
        lhs[i, k, l_idx] = static_cast<double>(i + k + l_idx);
      }
    }
  }
  for (std::size_t k = 0; k < 4; ++k) {
    for (std::size_t l_idx = 0; l_idx < 4; ++l_idx) {
      for (std::size_t j = 0; j < 4; ++j) {
        rhs[k, l_idx, j] = static_cast<double>(j + 1);
      }
    }
  }

  iai::md_reduce<K, L>(
    iai::out<I, J>(output, 0.0),
    iai::in<I, K, L>(lhs),
    iai::in<K, L, J>(rhs),
    [](auto& result, auto lhs_value, auto rhs_value) { result += lhs_value * rhs_value; }
  );
  for (std::size_t i = 0; i < 2; ++i) {
    double sum = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
      for (std::size_t l_idx = 0; l_idx < 4; ++l_idx) {
        sum += lhs[i, k, l_idx];
      }
    }
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK_THAT((output[i, j]), Catch::Matchers::WithinULP(sum * static_cast<double>(j + 1), 4));
    }
  }
}

TEST_CASE("iai-reduce.unary-and-heterogeneous-inputs", "[iai-reduce]") {
  using output_layout = layout_tiled::layout_rtr<2>;
  using input_layout  = layout_tiled::layout_rtr<2, 2>;
  std::array<double, 4> output_storage{};
  std::array<int, 16> integer_storage{};
  std::array<float, 16> float_storage{};
  auto output   = dynamic_mdspan<output_layout, 1>(output_storage.data(), 4);
  auto integers = std::mdspan<int, std::dextents<std::size_t, 2>, input_layout>(integer_storage.data(), 4, 4);
  auto floats   = std::mdspan<float, std::dextents<std::size_t, 2>, input_layout>(float_storage.data(), 4, 4);
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t k = 0; k < 4; ++k) {
      integers[i, k] = static_cast<int>(i + k);
      floats[i, k]   = 0.5F;
    }
  }

  iai::md_reduce<J>(iai::out<I>(output, 0.0), iai::in<I, J>(integers), [](double& result, int value) {
    result += static_cast<double>(value);
  });
  for (std::size_t i = 0; i < 4; ++i) {
    CHECK_THAT(output[i], Catch::Matchers::WithinULP(static_cast<double>(4 * i + 6), 4));
  }

  iai::md_reduce<J>(
    iai::out<I>(output, 0.0),
    iai::in<I, J>(integers),
    iai::in<I, J>(floats),
    [](double& result, int integer, float fraction) { result += static_cast<double>(integer) * fraction; }
  );
  for (std::size_t i = 0; i < 4; ++i) {
    CHECK_THAT(output[i], Catch::Matchers::WithinULP(static_cast<double>(2 * i + 3), 4));
  }
}

TEST_CASE("iai-reduce.inner-left-layout-and-non-fragment-aligned-tile-extents", "[iai-reduce]") {
  using output_layout = layout_tiled::layout_ltl<3, 2>;
  using lhs_layout    = layout_tiled::layout_ltl<3, 2>;
  using rhs_layout    = layout_tiled::layout_ltl<2, 2>;
  std::array<double, 36> a_storage{};
  std::array<double, 36> b_storage{};
  std::array<double, 36> c_storage{};
  auto a = dynamic_mdspan<lhs_layout, 2>(a_storage.data(), 6, 6);
  auto b = dynamic_mdspan<rhs_layout, 2>(b_storage.data(), 6, 6);
  auto c = dynamic_mdspan<output_layout, 2>(c_storage.data(), 6, 6);
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      a[i, j] = static_cast<double>(i * 6 + j);
      b[i, j] = static_cast<double>(i == j);
    }
  }

  iai::md_reduce<K>(iai::out<I, J>(c, 0.0), iai::in<I, K>(a), iai::in<K, J>(b), [](auto& result, auto lhs, auto rhs) {
    result += lhs * rhs;
  });
  for (std::size_t i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < 6; ++j) {
      CHECK_THAT((c[i, j]), Catch::Matchers::WithinULP((a[i, j]), 4));
    }
  }
}

TEST_CASE("iai-reduce.broadcast-output-axis-with-strided-input-projection", "[iai-reduce]") {
  using output_layout = layout_tiled::layout_rtr<2, 2>;
  using input_layout  = layout_tiled::layout_rtr<2, 2>;
  std::array<double, 16> output_storage{};
  std::array<double, 16> input_storage{};
  auto output = dynamic_mdspan<output_layout, 2>(output_storage.data(), 4, 4);
  auto input  = dynamic_mdspan<input_layout, 2>(input_storage.data(), 4, 4);
  for (std::size_t j = 0; j < 4; ++j) {
    for (std::size_t k = 0; k < 4; ++k) {
      input[j, k] = static_cast<double>(j + k);
    }
  }

  iai::md_reduce<K>(iai::out<I, J>(output, 0.0), iai::in<J, K>(input), [](auto& result, auto value) {
    result += value;
  });
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK_THAT((output[i, j]), Catch::Matchers::WithinULP(static_cast<double>(4 * j + 6), 4));
    }
  }
}

using dynamic_rank_two   = dynamic_mdspan<layout_tiled::layout_rtr<2, 2>, 2>;
using output_ok          = decltype(iai::out<I, J>(std::declval<dynamic_rank_two>(), 0.0));
using lhs_ok             = decltype(iai::in<I, K>(std::declval<dynamic_rank_two>()));
using rhs_ok             = decltype(iai::in<K, J>(std::declval<dynamic_rank_two>()));
using updater_ok         = decltype([](double& result, double lhs, double rhs) { result += lhs * rhs; });
using updater_bad_return = decltype([](double&, double, double) { return 0; });

static_assert(!can_bind_one_axis<dynamic_rank_two>);
static_assert(!can_bind_duplicate_axes<dynamic_rank_two>);
static_assert(can_reduce_k<output_ok, lhs_ok, rhs_ok, updater_ok>);
static_assert(!can_reduce_kk<output_ok, lhs_ok, rhs_ok, updater_ok>);
static_assert(!can_reduce_k<output_ok, lhs_ok, rhs_ok, updater_bad_return>);

using nondense_output = decltype(iai::out<I>(std::declval<dynamic_mdspan<layout_tiled::layout_rtr<2>, 1>>(), 0.0));
using nondense_input  = decltype(iai::in<I, K>(std::declval<dynamic_rank_two>()));
using unary_updater   = decltype([](double& result, double value) { result += value; });
static_assert(!can_reduce_k<nondense_output, nondense_input, unary_updater>);

using reduction_output = decltype(iai::out<I, K>(std::declval<dynamic_rank_two>(), 0.0));
static_assert(!can_reduce_k<reduction_output, lhs_ok, rhs_ok, updater_ok>);

using incompatible_tile_lhs
  = decltype(iai::in<I, K>(std::declval<dynamic_mdspan<layout_tiled::layout_rtr<4, 2>, 2>>()));
static_assert(!can_reduce_k<output_ok, incompatible_tile_lhs, rhs_ok, updater_ok>);

using static_output_view = std::mdspan<double, std::extents<std::size_t, 4, 4>, layout_tiled::layout_rtr<2, 2>>;
using static_lhs_view    = std::mdspan<double, std::extents<std::size_t, 6, 4>, layout_tiled::layout_rtr<2, 2>>;
using static_output      = decltype(iai::out<I, J>(std::declval<static_output_view>(), 0.0));
using static_lhs         = decltype(iai::in<I, K>(std::declval<static_lhs_view>()));
static_assert(!can_reduce_k<static_output, static_lhs, rhs_ok, updater_ok>);

#ifndef NDEBUG
TEST_CASE("iai-reduce.rejects-incompatible-dynamic-logical-extents", "[iai-reduce]") {
  using layout = layout_tiled::layout_rtr<2, 2>;
  std::array<double, 16> output_storage{};
  std::array<double, 24> lhs_storage{};
  std::array<double, 16> rhs_storage{};
  auto output = dynamic_mdspan<layout, 2>(output_storage.data(), 4, 4);
  auto lhs    = dynamic_mdspan<layout, 2>(lhs_storage.data(), 6, 4);
  auto rhs    = dynamic_mdspan<layout, 2>(rhs_storage.data(), 4, 4);

  check_assertion(
    [&]() {
      iai::md_reduce<K>(
        iai::out<I, J>(output, 0.0),
        iai::in<I, K>(lhs),
        iai::in<K, J>(rhs),
        [](auto& result, auto lhs_value, auto rhs_value) { result += lhs_value * rhs_value; }
      );
    },
    "incompatible logical extents"
  );
}
#endif

struct staged_test_policy : iai::detail::host_native_tiled_schedule_policy {
  static constexpr std::size_t VECTOR_BYTES          = 16;
  static constexpr std::size_t FRAGMENT_ROWS         = 2;
  static constexpr std::size_t FRAGMENT_VECTORS      = 2;
  static constexpr std::size_t MIN_OUTPUT_WORK_ITEMS = 1;
};

template <class Output, class... Inputs>
auto staged_sum_product(const Output& output, const Inputs&... inputs) -> void {
  auto updater = [](double& result, auto... values) {
    result += (values * ...);
  };
  auto args = std::forward_as_tuple(output, inputs..., updater);
  iai::detail::dispatch_native_tiled_reduce<
    iai::detail::axis_list<K, L>,
    iai::detail::native_tiled_reduction_override::force_staged_fragment,
    staged_test_policy>(args, std::make_index_sequence<sizeof...(Inputs)>());
}

TEST_CASE("iai-reduce.arithmetic-paths-non-power-of-two-tiles-and-all-stage-lengths", "[iai-reduce]") {
  auto run = []<class Value>() {
    using Extents           = std::dextents<std::size_t, 2>;
    using A                 = std::mdspan<Value, Extents, layout_tiled::layout_rtr<12, 24>>;
    using B                 = std::mdspan<Value, Extents, layout_tiled::layout_rtr<24, 20>>;
    using C                 = std::mdspan<Value, Extents, layout_tiled::layout_rtr<12, 20>>;
    constexpr std::size_t m = 24, n = 40;
    for (std::size_t count = 1; count <= 8; ++count) {
      const auto k = count * 24;
      std::vector<Value> as(m * k), bs(k * n), cs(m * n);
      A a(as.data(), m, k);
      B b(bs.data(), k, n);
      C c(cs.data(), m, n);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t x = 0; x < k; ++x) {
          a[i, x] = Value(static_cast<int>((i + x * 3) % 13) - 6) / Value(16);
        }
      }
      for (std::size_t x = 0; x < k; ++x) {
        for (std::size_t j = 0; j < n; ++j) {
          b[x, j] = Value(static_cast<int>((j * 3 + x) % 11) - 5) / Value(16);
        }
      }
      auto inputs = std::tuple{iai::in<I, K>(a), iai::in<K, J>(b)};
      auto update = [](auto& r, const auto& lhs, const auto& rhs) {
        r += lhs * rhs;
      };
      iai::detail::native_tile_block_shape<3> shape{{1, 1, 4}};
      auto check = [&](Value initial) {
        for (std::size_t i = 0; i < m; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            Value expected = initial;
            for (std::size_t x = 0; x < k; ++x) {
              expected += a[i, x] * b[x, j];
            }
            CHECK((c[i, j]) == expected);
          }
        }
      };
      for (int path = 0; path < 4; ++path) {
        auto execute = [&](const auto& output) {
          using Axes = iai::detail::axis_list<K>;
          if (path == 0) {
            iai::detail::host_complete_native_fragment_reduce<Axes>(output, inputs, update);
          } else if (path == 1) {
            iai::detail::host_reduction_blocked_native_fragment_reduce<Axes>(output, inputs, update);
          } else if (path == 2) {
            iai::detail::host_rectangular_reduction_blocked_native_fragment_reduce<Axes>(
              output,
              inputs,
              update,
              shape
            );
          } else {
            iai::detail::host_staged_native_fragment_reduce<Axes>(output, inputs, update, shape);
          }
        };
        std::fill(cs.begin(), cs.end(), Value(-99));
        execute(iai::out<I, J>(c, Value(0.5)));
        check(Value(0.5));
        std::fill(cs.begin(), cs.end(), Value(0.25));
        execute(iai::inout<I, J>(c));
        check(Value(0.25));
      }
    }
  };
  run.template operator()<float>();
  run.template operator()<double>();
}

TEST_CASE("iai-reduce.staged-multiple-axes-broadcasts-mixed-types-and-static-fragment-tails", "[iai-reduce]") {
  using CView             = dynamic_mdspan<layout_tiled::layout_rtr<3, 5>, 2>;
  using AView             = std::mdspan<float, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<3, 2, 2>>;
  using BView             = std::mdspan<int, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<2, 2, 5>>;
  using Bias              = dynamic_mdspan<layout_tiled::layout_rtr<5>, 1>;
  constexpr std::size_t m = 9, n = 15, k = 10, l_ext = 6;
  std::vector<double> cs(m * n), bias_storage(n);
  std::vector<float> as(m * k * l_ext);
  std::vector<int> bs(k * l_ext * n);
  CView c(cs.data(), m, n);
  AView a(as.data(), m, k, l_ext);
  BView b(bs.data(), k, l_ext, n);
  Bias bias(bias_storage.data(), n);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t x = 0; x < k; ++x) {
      for (std::size_t y = 0; y < l_ext; ++y) {
        a[i, x, y] = static_cast<float>(static_cast<int>((i + 2 * x + y) % 7) - 3);
      }
    }
  }
  for (std::size_t x = 0; x < k; ++x) {
    for (std::size_t y = 0; y < l_ext; ++y) {
      for (std::size_t j = 0; j < n; ++j) {
        b[x, y, j] = static_cast<int>((3 * x + y + j) % 5) - 2;
      }
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    bias[j] = static_cast<double>(j % 3 + 1);
  }
  auto check = [&](double initial) {
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double expected = initial;
        for (std::size_t x = 0; x < k; ++x) {
          for (std::size_t y = 0; y < l_ext; ++y) {
            expected += static_cast<double>(a[i, x, y]) * b[x, y, j] * bias[j];
          }
        }
        CHECK_THAT((c[i, j]), Catch::Matchers::WithinULP(expected, 4));
      }
    }
  };
  staged_sum_product(iai::out<I, J>(c, 2.), iai::in<I, K, L>(a), iai::in<K, L, J>(b), iai::in<J>(bias));
  check(2.);
  std::ranges::fill(cs, 3.);
  staged_sum_product(iai::inout<I, J>(c), iai::in<I, K, L>(a), iai::in<K, L, J>(b), iai::in<J>(bias));
  check(3.);
}

TEST_CASE("iai-reduce.staged-column-major-and-aliased-inputs", "[iai-reduce]") {
  using View = dynamic_mdspan<layout_tiled::layout_ltl<3, 3>, 2>;
  std::array<double, 81> input{}, result{};
  View a(input.data(), 9, 9), c(result.data(), 9, 9);
  for (std::size_t i = 0; i < 9; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      a[i, j] = static_cast<double>(static_cast<int>((i + 2 * j) % 5) - 2);
    }
  }
  auto out    = iai::out<I, J>(c, 0.);
  auto lhs    = iai::in<I, K>(a);
  auto rhs    = iai::in<K, J>(a);
  auto update = [](auto& value, auto x, auto y) {
    value += x * y;
  };
  auto arguments = std::forward_as_tuple(out, lhs, rhs, update);
  iai::detail::dispatch_native_tiled_reduce<
    iai::detail::axis_list<K>,
    iai::detail::native_tiled_reduction_override::force_staged_fragment,
    staged_test_policy>(arguments, std::index_sequence<0, 1>{});
  for (std::size_t i = 0; i < 9; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      double expected = 0;
      for (std::size_t x = 0; x < 9; ++x) {
        expected += a[i, x] * a[x, j];
      }
      CHECK_THAT((c[i, j]), Catch::Matchers::WithinULP(expected, 4));
    }
  }
}

} // namespace
