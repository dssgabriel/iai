// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <concepts>
#include <cstddef>

#include <catch2/catch_test_macros.hpp>
#include <iai/tuning.hpp>

namespace {

namespace tuning = iai::tuning;
using tuning::layout_order;

constexpr std::size_t I = 0, J = 1, K = 2;
using problem = tuning::reduction_workload<
  std::array<std::size_t, 3>{16, 32, 128},
  tuning::axes<K>,
  tuning::operand<double, I, J>,
  tuning::operand<double, I, K>,
  tuning::operand<double, K, J>>;

constexpr auto tiles = std::array<std::size_t, 3>{2, 4, 8};
constexpr auto packed
  = tuning::storage_candidate{tiles, std::array{layout_order::rtr, layout_order::rtl, layout_order::ltr}};
constexpr auto strided_lanes
  = tuning::storage_candidate{tiles, std::array{layout_order::rtr, layout_order::rtr, layout_order::ltl}};
constexpr auto invalid = tuning::storage_candidate{std::array<std::size_t, 3>{3, 0, 8}, packed.layouts};

struct stage_target : tuning::host_target {
  static constexpr std::size_t COMPLETE_REDUCTION_BUDGET_BYTES = 800;
  static constexpr std::size_t CACHE_BLOCK_BUDGET_BYTES        = 4096;
};

constexpr auto config
  = tuning::recommend_storage<problem, tuning::storage_candidates<invalid, strided_lanes, packed>, stage_target>();
using chosen = decltype(config);
static_assert(config.valid());
static_assert(config.tile_extents == tiles);
static_assert(config.layouts == packed.layouts);
static_assert(config.schedule.path == tuning::execution_path::staged_fragment);
static_assert(config.schedule.block_tiles == std::array<std::size_t, 3>{4, 4, 2});
static_assert(config.schedule.working_set_bytes == 4096);
static_assert(std::same_as<chosen::layout_type<0>, layout_tiled::layout_rtr<2, 4>>);
static_assert(std::same_as<chosen::layout_type<1>, layout_tiled::layout_rtl<2, 8>>);
static_assert(std::same_as<chosen::layout_type<2>, layout_tiled::layout_ltr<8, 4>>);
static_assert(std::same_as<chosen::extents_type<2>, std::extents<std::size_t, 128, 32>>);
static_assert(!tuning::recommend_storage<problem, tuning::storage_candidates<invalid>>().valid());

constexpr auto wider = tuning::storage_candidate{std::array<std::size_t, 3>{4, 8, 8}, packed.layouts};
constexpr auto all_right
  = tuning::storage_candidate{tiles, std::array{layout_order::rtr, layout_order::rtr, layout_order::rtr}};
constexpr auto ranked = tuning::recommend_storage<problem, tuning::storage_candidates<packed, wider>>();
static_assert(ranked.tile_extents == wider.tile_extents);
constexpr auto tied = tuning::recommend_storage<problem, tuning::storage_candidates<all_right, packed>>();
static_assert(tied.layouts == all_right.layouts);

using scalar_problem = tuning::reduction_workload<
  problem::extents,
  tuning::axes<K>,
  tuning::inout_operand<double, I, J>,
  tuning::operand<double, I, K>,
  tuning::operand<double, K, J>>;
constexpr auto scalar_config = tuning::recommend_storage<scalar_problem, tuning::storage_candidates<strided_lanes>>();
static_assert(scalar_config.valid());
static_assert(scalar_config.schedule.path == tuning::execution_path::scalar);

using c_view       = std::mdspan<double, chosen::extents_type<0>, chosen::layout_type<0>>;
using a_view       = std::mdspan<double, chosen::extents_type<1>, chosen::layout_type<1>>;
using b_view       = std::mdspan<const double, chosen::extents_type<2>, chosen::layout_type<2>>;
using wrong_b_view = std::mdspan<const double, chosen::extents_type<2>, layout_tiled::layout_rtr<8, 4>>;

constexpr auto update = [](double& result, auto x, auto y) {
  result += x * y;
};

template <class B>
concept accepts_recommendation = requires(c_view c, a_view a, B b) {
  iai::md_reduce<K>(tuning::use<config>(), iai::out<I, J>(c, 0.), iai::in<I, K>(a), iai::in<K, J>(b), update);
};
static_assert(accepts_recommendation<b_view>);
static_assert(!accepts_recommendation<wrong_b_view>);

TEST_CASE("iai-tuning.recommended-layout-types-execute-the-staged-reduction", "[iai-tuning]") {
  std::array<double, 16UL * 128UL> a_values{};
  std::array<double, 128UL * 32UL> b_values{};
  std::array<double, 16UL * 32UL> c_values{};
  auto a = a_view(a_values.data());
  auto b = std::mdspan<double, chosen::extents_type<2>, chosen::layout_type<2>>(b_values.data());
  auto c = c_view(c_values.data());
  for (std::size_t i = 0; i < a.extent(0); ++i) {
    for (std::size_t k = 0; k < a.extent(1); ++k) {
      a[i, k] = static_cast<double>((i + 3 * k) % 7);
    }
  }
  for (std::size_t k = 0; k < b.extent(0); ++k) {
    for (std::size_t j = 0; j < b.extent(1); ++j) {
      b[k, j] = static_cast<double>((2 * k + j) % 11);
    }
  }

  iai::md_reduce<K>(tuning::use<config>(), iai::out<I, J>(c, 1.), iai::in<I, K>(a), iai::in<K, J>(b_view(b)), update);
  for (std::size_t i = 0; i < c.extent(0); ++i) {
    for (std::size_t j = 0; j < c.extent(1); ++j) {
      double expected = 1.0;
      for (std::size_t k = 0; k < a.extent(1); ++k) {
        expected += a[i, k] * b[k, j];
      }
      CHECK((c[i, j]) == expected);
    }
  }
}

TEST_CASE("iai-tuning.dynamic-views-check-extents-and-inout-uses-scalar-fallback", "[iai-tuning]") {
  using selection = decltype(scalar_config);
  std::array<double, 16UL * 128UL> a_values{};
  std::array<double, 128UL * 32UL> b_values{};
  std::array<double, 16UL * 32UL> c_values{};
  a_values.fill(2.);
  b_values.fill(3.);
  c_values.fill(7.);
  using dyn            = std::dextents<std::size_t, 2>;
  const auto a         = std::mdspan<const double, dyn, selection::layout_type<1>>(a_values.data(), 16, 128);
  const auto b         = std::mdspan<const double, dyn, selection::layout_type<2>>(b_values.data(), 128, 32);
  const auto c         = std::mdspan<double, dyn, selection::layout_type<0>>(c_values.data(), 16, 32);
  const auto too_small = std::mdspan<double, dyn, selection::layout_type<0>>(c_values.data(), 16, 28);
  auto run             = [&](auto out) {
    iai::md_reduce<K>(tuning::use<scalar_config>(), iai::inout<I, J>(out), iai::in<I, K>(a), iai::in<K, J>(b), update);
  };
  CHECK_THROWS_AS(run(too_small), std::invalid_argument);
  run(c);
  for (auto value : c_values) {
    CHECK(value == 775.);
  }
}

} // namespace
