// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <bit>
#include <cstring>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <gtest/gtest.h>
#include <iai/stencil.hpp>
#include <vector>

// Compile this focused TU with the controls to exercise each executor without
// instantiating the much larger general stencil correctness suite.
#ifndef IAI_TEST_MODE
#define IAI_TEST_MODE 2 // NOLINT(cppcoreguidelines-macro-usage)
#endif
#ifndef IAI_TEST_ASSIGNMENT
#define IAI_TEST_ASSIGNMENT 0 // NOLINT(cppcoreguidelines-macro-usage)
#endif
#ifndef IAI_TEST_KERNEL
#define IAI_TEST_KERNEL 1 // NOLINT(cppcoreguidelines-macro-usage)
#endif
#ifndef IAI_TEST_GRAIN
#define IAI_TEST_GRAIN 1 // NOLINT(cppcoreguidelines-macro-usage)
#endif
namespace iai::detail {
template <>
struct stencil_microtile_policy<1> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 1> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
template <>
struct stencil_microtile_policy<2> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 0;
  static constexpr std::array<std::size_t, 2> shape{};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
template <>
struct stencil_microtile_policy<3> {
  static constexpr bool enabled = true;
  static constexpr int mode     = IAI_TEST_MODE;
  static constexpr std::array<std::size_t, 3> shape{2, 3, 2};
  static constexpr std::size_t budget = 4096;
  static constexpr int assignment = IAI_TEST_ASSIGNMENT, kernel = IAI_TEST_KERNEL;
  static constexpr std::size_t grain = IAI_TEST_GRAIN;
#ifdef IAI_TEST_CHUNK_BY
  static constexpr std::size_t chunk_by = IAI_TEST_CHUNK_BY;
#endif
};
} // namespace iai::detail
namespace {
constexpr auto taps = iai::neighborhood<0, 1, 2>(
  iai::offsets<iai::offset<0, 0, 0>, iai::offset<-1, 2, 0>, iai::offset<1, -1, 1>, iai::offset<-1, 2, 0>>
);

template <class Layout, class T>
void check_block_execution() {
  using view   = std::mdspan<T, std::dextents<std::size_t, 3>, Layout>;
  using points = decltype(taps);
  static_assert(iai::detail::stencil_microtile_eligible<view, view, points>());
  static_assert(iai::detail::stencil_microtile_plan<view, points>{}.valid);
  typename view::mapping_type mapping(std::dextents<std::size_t, 3>(12, 16, 12));
  std::vector<T> a(mapping.required_span_size()), b(mapping.required_span_size(), T{-77});
  view input(a.data(), mapping), output(b.data(), mapping);
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 16; ++j) {
      for (std::size_t k = 0; k < 12; ++k) {
        input[i, j, k] = static_cast<T>(10000 * i + 100 * j + k);
      }
    }
  }
  auto nonlinear = [](auto values) -> auto {
    return values[0] + values[1] * values[3] - values[2] + values[3] * T{3};
  };
  // Explicitly assert the backend accepts a clipped first/last physical tile.
  const iai::detail::stencil_box<3> box{{1, 1, 0}, {11, 14, 11}};
  auto raw = [&](auto values) -> T {
    return nonlinear(values);
  };
  ASSERT_TRUE((iai::detail::stencil_complete_microtiles<decltype(input), decltype(taps)>(input)));
  const auto prepared = iai::detail::inspect_stencil_microtile_work_plan(output, input, taps, box, 1);
  for (auto value : b) {
    EXPECT_EQ(value, T{-77});
  }
  iai::detail::execute_stencil_microtiles(iai::detail::stencil_operation{output, input, taps, raw}, prepared);
  auto check = [&](int phase) -> auto {
    for (std::size_t i = 0; i < 12; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        for (std::size_t k = 0; k < 12; ++k) {
          T expected = -77;
          if (i >= 1 && i < 11 && j >= 1 && j < 14 && k < 11) {
            std::array<T, 4>
              values{input[i, j, k], input[i - 1, j + 2, k], input[i + 1, j - 1, k + 1], input[i - 1, j + 2, k]};
            expected = nonlinear(values);
            if (phase >= 1) {
              expected += T{7};
            }
            if (phase == 2) {
              expected += expected + values[0];
            }
          }
          // Native vector contraction can round the nonlinear expression
          // differently from the scalar oracle.
          if constexpr (std::same_as<T, float>) {
            EXPECT_FLOAT_EQ((output[i, j, k]), expected);
          } else {
            EXPECT_DOUBLE_EQ((output[i, j, k]), expected);
          }
        }
      }
    }
  };
  check(0);
  iai::stencil<taps>(iai::out<0, 1, 2>(output), iai::in<0, 1, 2>(input), [&](auto values) -> T {
    return T{7} + nonlinear(values);
  });
  check(1);
  // Each callback reads its previous same-coordinate destination via inout and a capture.
  iai::stencil<taps>(iai::inout<0, 1, 2>(output), iai::in<0, 1, 2>(input), [output](T current, auto values) -> T {
    auto encoded = static_cast<std::size_t>(values[0]);
    auto i = encoded / 10000, j = (encoded % 10000) / 100, k = encoded % 100;
    return current + output[i, j, k] + values[0];
  });
  check(2);
}
TEST(StencilMicrotile, BlockOrdersCallbacksAndClippedLanes) {
  check_block_execution<layout_tiled::layout_ltl<2, 4, 2>, double>();
  check_block_execution<layout_tiled::layout_ltr<2, 4, 2>, float>();
  check_block_execution<layout_tiled::layout_rtl<2, 4, 2>, double>();
  check_block_execution<layout_tiled::layout_rtr<2, 4, 2>, float>();
}
template <class Layout, std::size_t Phase = 0>
void check_source_transition() {
  using view           = std::mdspan<double, std::dextents<std::size_t, 3>, Layout>;
  constexpr auto p     = iai::neighborhood<0, 1, 2>(iai::offsets<
                                                    iai::offset<-4, 0, -4>,
                                                    iai::offset<-2, 0, -2>,
                                                    iai::offset<0, 0, 0>,
                                                    iai::offset<2, 0, 2>,
                                                    iai::offset<4, 0, 4>,
                                                    iai::offset<0, 0, 0>,
                                                    iai::offset<-4, 0, 0>,
                                                    iai::offset<-2, 0, 0>,
                                                    iai::offset<2, 0, 0>,
                                                    iai::offset<4, 0, 0>,
                                                    iai::offset<0, 0, -4>,
                                                    iai::offset<0, 0, -2>,
                                                    iai::offset<0, 0, 2>,
                                                    iai::offset<0, 0, 4>>);
  constexpr auto& plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), Phase>;
  static_assert(plan.valid && plan.reused > 0);
  static_assert(plan.reused <= plan.carry_capacity && plan.reused <= plan.possible_reused);
  static_assert(plan.reused * plan.carry_group_bytes <= plan.carry_budget_bytes);
  constexpr auto axis = iai::detail::stencil_outer_left<view>() ? 0 : 2;
  typename view::mapping_type mapping(std::dextents<std::size_t, 3>(32, 32, 32));
  std::vector<double> storage(mapping.required_span_size());
  for (std::size_t i = 0; i < storage.size(); ++i) {
    storage[i] = static_cast<double>(i);
  }
  std::array<std::size_t, 3> strides{};
  auto base = mapping(12, 12, 12);
  for (std::size_t d = 0; d < 3; ++d) {
    std::array<std::size_t, 3> c{};
    c[d]       = iai::detail::stencil_microtile_plan<view, decltype(p)>::shape[d];
    strides[d] = mapping(c[0], c[1], c[2]);
  }
  std::array<std::array<double, plan.width>, plan.reused> cache{};
  const auto groups = std::make_index_sequence<plan.count>{};
  iai::detail::stencil_fragment_initialize<Phase, plan.width, view, decltype(p)>(
    storage.data(),
    base,
    strides,
    cache,
    std::make_index_sequence<plan.count>{}
  );
  for (int step = 0; step < 3; ++step) {
    const auto previous = cache;
    for (auto& value : storage) {
      value += 100000;
    }
    std::array<std::array<double, plan.width>, plan.count - plan.reused> packet{};
    iai::detail::stencil_fragment_load_fresh<Phase, plan.width, view, decltype(p)>(
      storage.data(),
      base,
      strides,
      packet,
      groups
    );
    iai::detail::stencil_fragment_advance<Phase, plan.width, view, decltype(p)>(cache, packet, groups);
    std::array<std::size_t, plan.count> position{};
    for (std::size_t i = 0; i < plan.count; ++i) {
      position[plan.transition_order[i]] = i;
    }
    [&]<std::size_t... H>(std::index_sequence<H...>) -> auto {
      (
        [&] -> auto {
          constexpr auto& local_plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), Phase>;
          constexpr auto h           = H;
          if constexpr (local_plan.slot[h] < local_plan.reused) {
            constexpr auto S        = local_plan.slot[h];
            constexpr auto incoming = local_plan.reuse_from[h];
            if constexpr (incoming < local_plan.count) {
              EXPECT_LT(position[h], position[incoming]);
              EXPECT_EQ(cache[S], previous[local_plan.slot[incoming]]);
            } else {
              std::array<double, local_plan.width> fresh{};
              iai::detail::stencil_fragment_load_chunk<Phase, local_plan.width, h, view, decltype(p)>(
                storage.data(),
                base,
                strides,
                fresh
              );
              EXPECT_EQ(cache[S], fresh);
            }
          }
        }(),
        ...
      );
    }(std::make_index_sequence<plan.count>{});
    base += strides[axis];
  }
}
TEST(StencilMicrotile, PersistentSourcesAndDependencyOrder) {
  check_source_transition<layout_tiled::layout_ltl<2, 4, 2>>();
  check_source_transition<layout_tiled::layout_ltr<2, 4, 2>>();
  check_source_transition<layout_tiled::layout_rtl<2, 4, 2>>();
  check_source_transition<layout_tiled::layout_rtr<2, 4, 2>>();
  check_source_transition<layout_tiled::layout_ltl<2, 4, 2>, 1>();
  check_source_transition<layout_tiled::layout_ltr<2, 4, 2>, 1>();
  check_source_transition<layout_tiled::layout_rtl<2, 4, 2>, 1>();
  check_source_transition<layout_tiled::layout_rtr<2, 4, 2>, 1>();
}
TEST(StencilMicrotile, HalfRegisterBudgetReloadsUnselectedSources) {
  using view       = std::mdspan<double, std::dextents<std::size_t, 1>, layout_tiled::layout_rtr<4>>;
  constexpr auto p = []<std::size_t... I>(std::index_sequence<I...>) -> auto {
    return iai::neighborhood<0>(iai::offsets<iai::offset<(static_cast<std::ptrdiff_t>(I) - 9) * 4>...>);
  }(std::make_index_sequence<19>{});
  // Explicit width also exercises conservative SSE budgeting of source chunks
  // spanning two vectors, independently of the default execution width.
  constexpr auto& plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), 0, 4>;
  static_assert(plan.valid && plan.possible_reused == 18);
  static_assert(plan.possible_reused > plan.carry_capacity && plan.reused == plan.carry_capacity);
  static_assert(plan.reused * plan.carry_group_bytes <= plan.carry_budget_bytes);
  std::array<double, 128> source{};
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<double>(i);
  }
  std::array<std::array<double, plan.width>, plan.reused> cache{};
  const std::array<std::size_t, 1> strides{4};
  iai::detail::stencil_fragment_initialize<0, 4, view, decltype(p)>(
    source.data(),
    36,
    strides,
    cache,
    std::make_index_sequence<plan.count>{}
  );
  const auto previous = cache;
  for (auto& value : source) {
    value += 10000;
  }
  std::array<std::array<double, plan.width>, plan.count - plan.reused> packet{};
  iai::detail::stencil_fragment_load_fresh<0, 4, view, decltype(p)>(
    source.data(),
    36,
    strides,
    packet,
    std::make_index_sequence<plan.count>{}
  );
  // Current selected groups retain their initial representations; fresh groups
  // observe poisoned storage through the compact per-batch packet.
  [&]<std::size_t... L>(std::index_sequence<L...>) -> auto {
    (
      [&] -> void {
        constexpr auto& local_plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), 0, 4>;
        const auto values          = iai::detail::stencil_fragment_neighbors<0, 4, L, view, decltype(p)>(
          cache,
          packet,
          std::make_index_sequence<decltype(p)::size>{}
        );
        for (std::size_t point = 0; point < values.size(); ++point) {
          const double expected = source[4 * point + L]
                                  - (local_plan.reuse_from[local_plan.group[point][L]] < local_plan.count ? 10000 : 0);
          EXPECT_EQ(values[point], expected);
        }
      }(),
      ...
    );
  }(std::make_index_sequence<plan.lanes>{});
  iai::detail::stencil_fragment_advance<0, 4, view, decltype(p)>(
    cache,
    packet,
    std::make_index_sequence<plan.count>{}
  );
  [&]<std::size_t... H>(std::index_sequence<H...>) -> auto {
    (
      [&] -> void {
        constexpr auto& local_plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), 0, 4>;
        constexpr auto h           = H;
        if constexpr (local_plan.slot[h] < local_plan.reused) {
          constexpr auto S        = local_plan.slot[h];
          constexpr auto incoming = local_plan.reuse_from[h];
          if constexpr (incoming < local_plan.count) {
            EXPECT_EQ(cache[S], previous[local_plan.slot[incoming]]);
          } else {
            std::array<double, 4> fresh{};
            iai::detail::stencil_fragment_load_chunk<0, 4, h, view, decltype(p)>(source.data(), 36, strides, fresh);
            EXPECT_EQ(cache[S], fresh);
          }
        }
      }(),
      ...
    );
  }(std::make_index_sequence<plan.count>{});
}
template <class Layout, class T, std::size_t Phase>
void check_short_fragment_taps() {
  using view           = std::mdspan<T, std::dextents<std::size_t, 2>, Layout>;
  constexpr auto p     = iai::neighborhood<0, 1>(iai::offsets<
                                                 iai::offset<0, 0>,
                                                 iai::offset<-1, 0>,
                                                 iai::offset<1, 0>,
                                                 iai::offset<0, -1>,
                                                 iai::offset<0, 1>,
                                                 iai::offset<-1, 0>>);
  constexpr auto& plan = iai::detail::static_stencil_fragment_plan<view, decltype(p), Phase, 3>;
  static_assert(plan.valid && plan.phases == 3 && plan.lanes == (Phase == 2 ? 2 : 3));
  typename view::mapping_type mapping(std::dextents<std::size_t, 2>(12, 20));
  std::vector<T> storage(mapping.required_span_size());
  view input(storage.data(), mapping);
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 20; ++j) {
      input[i, j] = static_cast<T>(100 * i + j);
    }
  }
  const auto base = mapping(4, 8);
  const std::array<std::size_t, 2> strides{mapping(2, 0), mapping(0, 4)};
  std::array<std::array<T, plan.width>, plan.reused> cache{};
  std::array<std::array<T, plan.width>, plan.count - plan.reused> fresh{};
  iai::detail::stencil_fragment_initialize<Phase, 3, view, decltype(p)>(
    storage.data(),
    base,
    strides,
    cache,
    std::make_index_sequence<plan.count>{}
  );
  iai::detail::stencil_fragment_load_fresh<Phase, 3, view, decltype(p)>(
    storage.data(),
    base,
    strides,
    fresh,
    std::make_index_sequence<plan.count>{}
  );
  [&]<std::size_t... L>(std::index_sequence<L...>) -> auto {
    (
      [&] -> auto {
        const auto values = iai::detail::stencil_fragment_neighbors<Phase, 3, L, view, decltype(p)>(
          cache,
          fresh,
          std::make_index_sequence<decltype(p)::size>{}
        );
        // Invert the public layout mapping independently of the fragment recipe.
        bool found = false;
        for (std::size_t i = 4; i < 6; ++i) {
          for (std::size_t j = 8; j < 12; ++j) {
            if (mapping(i, j) == base + Phase * 3 + L) {
              const std::array<T, 6> expected{
                input[i, j],
                input[i - 1, j],
                input[i + 1, j],
                input[i, j - 1],
                input[i, j + 1],
                input[i - 1, j]
              };
              EXPECT_EQ(values, expected);
              found = true;
            }
          }
        }
        EXPECT_TRUE(found);
      }(),
      ...
    );
  }(std::make_index_sequence<plan.lanes>{});
}
template <class Layout, class T>
void check_short_fragment_phases() {
  check_short_fragment_taps<Layout, T, 0>();
  check_short_fragment_taps<Layout, T, 1>();
  check_short_fragment_taps<Layout, T, 2>();
}
TEST(StencilMicrotile, ShortChunksAcrossFragmentPhases) {
  check_short_fragment_phases<layout_tiled::layout_ltl<2, 4>, float>();
  check_short_fragment_phases<layout_tiled::layout_ltr<2, 4>, float>();
  check_short_fragment_phases<layout_tiled::layout_rtl<2, 4>, float>();
  check_short_fragment_phases<layout_tiled::layout_rtr<2, 4>, float>();
  check_short_fragment_phases<layout_tiled::layout_ltl<2, 4>, double>();
  check_short_fragment_phases<layout_tiled::layout_ltr<2, 4>, double>();
  check_short_fragment_phases<layout_tiled::layout_rtl<2, 4>, double>();
  check_short_fragment_phases<layout_tiled::layout_rtr<2, 4>, double>();
}
template <class Layout, class T = double, class U = T>
void check_rank_two_rolling() {
  using view              = std::mdspan<T, std::dextents<std::size_t, 2>, Layout>;
  using output_view       = std::mdspan<U, std::dextents<std::size_t, 2>, Layout>;
  constexpr auto p        = iai::neighborhood<0, 1>(iai::offsets<
                                                    iai::offset<0, 0>,
                                                    iai::offset<-5, 0>,
                                                    iai::offset<3, 0>,
                                                    iai::offset<0, -5>,
                                                    iai::offset<0, 7>,
                                                    iai::offset<3, 0>>);
  constexpr auto isolated = iai::neighborhood<0, 1>(iai::offsets<iai::offset<0, 0>>);
  static_assert(iai::detail::static_stencil_fragment_plan<view, decltype(isolated), 0>.reused == 0);
  typename view::mapping_type mapping(std::dextents<std::size_t, 2>(30, 36));
  std::vector<T> a(mapping.required_span_size());
  std::vector<U> b(mapping.required_span_size(), -77);
  view input(a.data(), mapping);
  output_view output(b.data(), mapping);
  for (std::size_t i = 0; i < 30; ++i) {
    for (std::size_t j = 0; j < 36; ++j) {
      input[i, j] = static_cast<T>(100 * i + j);
    }
  }
  const iai::detail::stencil_box<2> box{{5, 5}, {27, 29}};
  auto update = [](auto values) -> U {
    return static_cast<U>(values[0] - values[1] + values[2] * values[5] - values[3] + 3 * values[4]);
  };
  const auto work = iai::detail::inspect_stencil_microtile_work_plan(output, input, p, box, 1);
  iai::detail::execute_stencil_microtiles(iai::detail::stencil_operation{output, input, p, update}, work);
  for (std::size_t i = 0; i < 30; ++i) {
    for (std::size_t j = 0; j < 36; ++j) {
      double expected = -77;
      if (i >= 5 && i < 27 && j >= 5 && j < 29) {
        expected
          = input[i, j] - input[i - 5, j] + input[i + 3, j] * input[i + 3, j] - input[i, j - 5] + 3 * input[i, j + 7];
      }
      EXPECT_EQ((output[i, j]), expected);
    }
  }
  auto captured_update = [output](auto values) -> U {
    auto encoded = static_cast<std::size_t>(values[0]);
    return static_cast<U>(
      output[encoded / 100, encoded % 100]
      + (values[0] - values[1] + values[2] * values[5] - values[3] + 3 * values[4])
    );
  };
  iai::detail::execute_stencil_microtiles(iai::detail::stencil_operation{output, input, p, captured_update}, work);
  for (std::size_t i = 0; i < 30; ++i) {
    for (std::size_t j = 0; j < 36; ++j) {
      double expected = -77;
      if (i >= 5 && i < 27 && j >= 5 && j < 29) {
        expected
          = 2.0
            * (input[i, j] - input[i - 5, j] + input[i + 3, j] * input[i + 3, j] - input[i, j - 5] + 3 * input[i, j + 7]);
      }
      EXPECT_EQ((output[i, j]), expected);
    }
  }
}
TEST(StencilMicrotile, RankTwoGappedAsymmetricAndDuplicateSources) {
  check_rank_two_rolling<layout_tiled::layout_ltl<2, 4>>();
  check_rank_two_rolling<layout_tiled::layout_ltr<2, 4>>();
  check_rank_two_rolling<layout_tiled::layout_rtl<2, 4>>();
  check_rank_two_rolling<layout_tiled::layout_rtr<2, 4>>();
}
TEST(StencilMicrotile, ShortSourceChunksAndMixedOutputWidths) {
  // One physical allocation ends at the short source chunk. Sanitizers can
  // catch overreads; byte sentinels prove cache padding is left untouched.
  using short_view       = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<3, 3>>;
  constexpr auto zero    = iai::neighborhood<0, 1>(iai::offsets<iai::offset<0, 0>>);
  constexpr auto width   = iai::detail::stencil_fragment_plan<short_view, decltype(zero), 0>::width;
  constexpr auto phase   = iai::detail::stencil_fragment_plan<short_view, decltype(zero), 0>::phases - 1;
  constexpr auto& recipe = iai::detail::static_stencil_fragment_plan<short_view, decltype(zero), phase>;
  static_assert(recipe.count == 1 && (recipe.width == 1 || recipe.lanes < recipe.width));
  std::array<double, 9> source{0, 1, 2, 3, 4, 5, 6, 7, 8};
  std::array<std::array<double, width>, recipe.count> cache{};
  std::memset(cache.data(), 0x5a, sizeof(cache));
  const std::array<std::size_t, 2> strides{27, 9};
  iai::detail::stencil_fragment_load_chunk<phase, width, 0, short_view, decltype(zero)>(
    source.data(),
    0,
    strides,
    cache[0]
  );
  for (std::size_t l = 0; l < recipe.lanes; ++l) {
    EXPECT_EQ(cache[0][l], source[phase * width + l]);
  }
  const auto bytes = std::bit_cast<std::array<unsigned char, width * sizeof(double)>>(cache[0]);
  for (std::size_t b = recipe.lanes * sizeof(double); b < width * sizeof(double); ++b) {
    EXPECT_EQ(bytes[b], 0x5a);
  }
  // Execute a zero-reuse span at allocation origin, including its short phase.
  static_assert(recipe.reused == 0);
  std::array<double, 9> destination{};
  auto copy = [](auto values) -> double {
    return values[0];
  };
  iai::detail::stencil_microtile_full_span_impl<short_view, short_view, decltype(zero)>(
    destination.data(),
    source.data(),
    0,
    1,
    strides,
    copy
  );
  EXPECT_EQ(destination, source);
  check_rank_two_rolling<layout_tiled::layout_ltl<3, 3>>();
  check_rank_two_rolling<layout_tiled::layout_ltr<3, 3>>();
  check_rank_two_rolling<layout_tiled::layout_rtl<3, 3>>();
  check_rank_two_rolling<layout_tiled::layout_rtr<3, 3>>();
  check_rank_two_rolling<layout_tiled::layout_ltl<3, 3>, float, double>();
  check_rank_two_rolling<layout_tiled::layout_ltr<3, 3>, float, double>();
  check_rank_two_rolling<layout_tiled::layout_rtl<3, 3>, float, double>();
  check_rank_two_rolling<layout_tiled::layout_rtr<3, 3>, float, double>();
}
template <class Layout>
void check_rank_one_execution() {
  using view = std::mdspan<double, std::dextents<std::size_t, 1>, Layout>;
  std::array<double, 24> a{}, b{};
  view input(a.data(), 24), output(b.data(), 24);
  for (std::size_t i = 0; i < 24; ++i) {
    a[i] = static_cast<double>(i);
  }
  constexpr auto p = iai::neighborhood<0>(iai::offsets<iai::offset<-1>, iai::offset<0>, iai::offset<2>>);
  static_assert(iai::detail::stencil_microtile_eligible<view, view, decltype(p)>());
  constexpr auto& recipe = iai::detail::static_stencil_fragment_plan<view, decltype(p), 0>;
  static_assert(recipe.valid && recipe.reused > 0);
  auto update = [](auto values) -> double {
    return values[0] + 2 * values[1] - values[2];
  };
  for (auto box :
       {iai::detail::stencil_box<1>{{1}, {22}},
        iai::detail::stencil_box<1>{{3}, {4}},
        iai::detail::stencil_box<1>{{4}, {4}}}) {
    b.fill(-77);
    ASSERT_TRUE((iai::detail::stencil_complete_microtiles<decltype(input), decltype(p)>(input)));
    const auto prepared = iai::detail::inspect_stencil_microtile_work_plan(output, input, p, box, 1);
    iai::detail::execute_stencil_microtiles(iai::detail::stencil_operation{output, input, p, update}, prepared);
    for (std::size_t i = 0; i < 24; ++i) {
      EXPECT_EQ(b[i], i >= box.begin[0] && i < box.end[0] ? a[i - 1] + 2 * a[i] - a[i + 2] : -77);
    }
  }
  iai::stencil<p>(iai::out<0>(output), iai::in<0>(input), [](auto values) -> double {
    return 7.0 + values[0] + 2 * values[1] - values[2];
  });
  iai::stencil<p>(iai::inout<0>(output), iai::in<0>(input), [output](double current, auto values) -> double {
    auto i = static_cast<std::size_t>(values[1]);
    return current + output[i] + values[0];
  });
  for (std::size_t i = 1; i < 22; ++i) {
    EXPECT_EQ(b[i], 2 * (7 + a[i - 1] + 2 * a[i] - a[i + 2]) + a[i - 1]);
  }
}
TEST(StencilMicrotile, RankOneAutomaticAndThinInterior) {
  check_rank_one_execution<layout_tiled::layout_ltl<4>>();
  check_rank_one_execution<layout_tiled::layout_ltr<4>>();
  check_rank_one_execution<layout_tiled::layout_rtl<4>>();
  check_rank_one_execution<layout_tiled::layout_rtr<4>>();
}
struct vector256_hint {
  static constexpr std::size_t VECTOR_BYTES = 32;
};
struct vector512_hint {
  static constexpr std::size_t VECTOR_BYTES = 64;
};
} // namespace

TEST(StencilMicrotile, IndependentVectorWidthHints) {
  using input  = std::mdspan<float, std::dextents<std::size_t, 1>>;
  using output = std::mdspan<double, std::dextents<std::size_t, 1>>;
  static_assert(iai::detail::stencil_fragment_width<input, output, vector256_hint>(16) == 4);
  static_assert(iai::detail::stencil_fragment_width<input, output, vector512_hint>(16) == 8);
}
