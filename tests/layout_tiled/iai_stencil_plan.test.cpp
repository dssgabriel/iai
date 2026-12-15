// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <catch2/catch_test_macros.hpp>
#include <iai/stencil.hpp>
#include <limits>
#include <string>
#include <vector>

// Deliberately ragged relative to both the admitted interior and physical tiles.
namespace iai::detail {
template <>
struct stencil_microtile_policy<2> {
  static constexpr bool enabled = true;
  static constexpr int mode     = 2;
  static constexpr std::array<std::size_t, 2> shape{2, 4};
  static constexpr std::size_t budget = 1024UL * 1024UL;
};
template <>
struct stencil_experiment_policy<2> {
  static constexpr std::array<std::size_t, 2> work_shape{7, 11};
  static constexpr int work_left            = 1;
  static constexpr int inner_left           = 0;
  static constexpr bool ordinary_access     = false;
  static constexpr std::size_t packet_bytes = 16;
};
} // namespace iai::detail
namespace {
using extents         = std::dextents<std::size_t, 2>;
constexpr auto points = iai::neighborhood<0, 1>(
  iai::offsets<iai::offset<-2, 1>, iai::offset<0, 0>, iai::offset<0, 0>, iai::offset<1, -3>>
);

TEST_CASE("iai-stencil-plan.parses-cache-budget-sizes", "[iai-stencil-plan]") {
  using iai::detail::parse_stencil_cache_budget;
  CHECK(parse_stencil_cache_budget("16384") == 16384);
  CHECK(parse_stencil_cache_budget("16384B") == 16384);
  CHECK(parse_stencil_cache_budget("16KiB") == 16 * 1024);
  CHECK(parse_stencil_cache_budget("1MiB") == 1024 * 1024);
  CHECK(parse_stencil_cache_budget("1GiB") == 1024 * 1024 * 1024);
  for (const auto* invalid : {"", "0", "0KiB", "-1", "1.5MiB", "1MB", " 16KiB", "1KiB "}) {
    CAPTURE(invalid);
    CHECK(parse_stencil_cache_budget(invalid) == 0);
  }
  const auto max      = std::numeric_limits<std::size_t>::max();
  const auto max_text = std::to_string(max);
  CHECK(parse_stencil_cache_budget(max_text) == max);
  CHECK(parse_stencil_cache_budget(max_text + "0") == 0);
  CHECK(parse_stencil_cache_budget(max_text + "KiB") == 0);
}

TEST_CASE("iai-stencil-plan.combines-private-and-shared-cache-budgets-per-worker", "[iai-stencil-plan]") {
  using iai::detail::stencil_cache_budgets;
  constexpr std::size_t fallback = 256UL * 1024UL;
  CHECK((stencil_cache_budgets{}.per_worker(4, fallback)) == fallback);
  CHECK((stencil_cache_budgets{16384, 0}.per_worker(4, fallback)) == 16384);
  CHECK((stencil_cache_budgets{0, 65536}.per_worker(2, fallback)) == 32768);
  CHECK((stencil_cache_budgets{16384, 65536}.per_worker(2, fallback)) == 16384);
  CHECK((stencil_cache_budgets{16384, 65536}.per_worker(8, fallback)) == 8192);
  CHECK((stencil_cache_budgets{0, 1}.per_worker(8, fallback)) == 1);
}

struct counting_accessor {
  using offset_policy    = std::default_accessor<int>;
  using element_type     = int;
  using reference        = int&;
  using data_handle_type = int*;
  std::atomic<unsigned>* calls{}; // NOLINT(misc-non-private-member-variables-in-classes)
  [[nodiscard]] auto access(data_handle_type handle, std::size_t index) const -> reference {
    calls[index].fetch_add(1, std::memory_order_relaxed);
    return handle[index];
  }
  [[nodiscard]] auto offset(int* handle, std::size_t index) const -> int* {
    return handle + index;
  }
};

template <class InputLayout, class OutputLayout, class Points>
auto check_matched_grid(const Points& description) -> void {
  constexpr std::size_t m = 24, n = 40;
  typename InputLayout::template mapping<extents> in_map(extents(m, n));
  typename OutputLayout::template mapping<extents> out_map(extents(m, n));
  std::vector<int> input_storage(in_map.required_span_size(), -81);
  std::vector<int> output_storage(out_map.required_span_size(), -91);
  std::vector<std::atomic<unsigned>> calls(output_storage.size());
  std::mdspan<int, extents, InputLayout> input(input_storage.data(), in_map);
  std::mdspan<int, extents, OutputLayout, counting_accessor> output(
    output_storage.data(),
    out_map,
    counting_accessor{calls.data()}
  );
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      input[i, j] = static_cast<int>((i * 7 + j * 3) % 19) - 9;
    }
  }
  const iai::detail::stencil_box<2> interior{{2, 3}, {m - 1, n - 1}};
  const auto plan = iai::detail::inspect_stencil_work_plan<false>(output, input, description, interior, 4);
  CHECK(plan.shape == (std::array<std::size_t, 2>{7, 11}));
  CHECK(plan.first == (std::array<std::size_t, 2>{0, 0}));
  CHECK(plan.counts == (std::array<std::size_t, 2>{4, 4}));
  CHECK(plan.origin == (std::array<std::size_t, 2>{0, 0}));
  CHECK(plan.work_count == 16);
  CHECK(plan.zero_aligned);
  CHECK(plan.left);
  iai::stencil(iai::out<0, 1>(output), iai::in<0, 1>(input), description, [](auto values) {
    int result = 0;
    for (std::size_t p = 0; p < values.size(); ++p) {
      result += values[p] * values[p] + static_cast<int>(p) * values[p];
    }
    return result;
  });
  std::vector<unsigned> expected_calls(output_storage.size());
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      int expected  = 0;
      bool admitted = true;
      for (std::size_t p = 0; p < Points::size; ++p) {
        const auto x = static_cast<std::ptrdiff_t>(i) + description[p][0];
        const auto y = static_cast<std::ptrdiff_t>(j) + description[p][1];
        if (x < 0 || y < 0 || x >= static_cast<std::ptrdiff_t>(m) || y >= static_cast<std::ptrdiff_t>(n)) {
          admitted = false;
          break;
        }
        const auto value = input[static_cast<std::size_t>(x), static_cast<std::size_t>(y)];
        expected += value * value + static_cast<int>(p) * value;
      }
      const auto index = out_map(i, j);
      CHECK(output_storage[index] == (admitted ? expected : -91));
      expected_calls[index] = admitted;
    }
  }
  for (std::size_t index = 0; index < calls.size(); ++index) {
    CHECK(calls[index].load() == expected_calls[index]);
  }
}
TEST_CASE("iai-stencil-plan.matched-ragged-partitions-preserve-values-and-exactly-once-stores", "[iai-stencil-plan]") {
  const auto check = [](const auto& description) {
    check_matched_grid<std::layout_right, std::layout_right>(description);
    check_matched_grid<layout_tiled::layout_rtr<3, 5>, layout_tiled::layout_ltl<3, 5>>(description);
    check_matched_grid<std::layout_left, layout_tiled::layout_ltr<3, 5>>(description);
    check_matched_grid<layout_tiled::layout_rtl<3, 5>, std::layout_right>(description);
  };
  check(points);
  check(iai::neighborhood<0, 1>({{-2, 1}, {0, 0}, {0, 0}, {1, -3}}));
}
TEST_CASE("iai-stencil-plan.clipped-boxes-share-reads-and-have-disjoint-writes", "[iai-stencil-plan][execution]") {
  constexpr std::size_t rows = 24, cols = 40;
  std::array<int, rows * cols> src{}, dst{};
  const std::mdspan<int, extents> input(src.data(), rows, cols), output(dst.data(), rows, cols);
  const iai::detail::stencil_box<2> interior{{2, 3}, {23, 39}};
  const auto plan = iai::detail::inspect_stencil_work_plan<false>(output, input, points, interior, 4);
  // Fixed 7 by 11 output blocks. Diagonal taps expand the input envelope by (2 + 1, 3 + 1).
  CHECK(plan.footprint_bytes == (7 * 11 + 10 * 15) * sizeof(int));
  REQUIRE(plan.left);
  REQUIRE(plan.work_count == 16);
  const auto first = iai::detail::stencil_work_box<true>(plan, interior, 0);
  const auto next  = iai::detail::stencil_work_box<true>(plan, interior, 1);
  const auto last  = iai::detail::stencil_work_box<true>(plan, interior, 15);
  CHECK(first.begin == interior.begin);
  CHECK(first.end == (std::array<std::size_t, 2>{7, 11}));
  CHECK(next.begin == (std::array<std::size_t, 2>{7, 3}));
  CHECK(next.end == (std::array<std::size_t, 2>{14, 11}));
  CHECK(last.begin == (std::array<std::size_t, 2>{21, 33}));
  CHECK(last.end == interior.end);
}

TEST_CASE("iai-stencil-plan.empty-interior-has-no-work", "[iai-stencil-plan]") {
  std::array<int, 16> storage{};
  std::mdspan<int, extents> view(storage.data(), 4, 4);
  const iai::detail::stencil_box<2> empty{{2, 3}, {2, 4}};
  const auto plan = iai::detail::inspect_stencil_work_plan<false>(view, view, points, empty, 4);
  CHECK(plan.work_count == 0);
}
TEST_CASE("iai-stencil-plan.static-summary-reports-structural-bounds", "[iai-stencil-plan]") {
  using view             = std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<32, 32, 32>>;
  constexpr auto p       = iai::neighborhood<0, 1, 2>(iai::offsets<
                                                      iai::offset<-1, 0, 0>,
                                                      iai::offset<0, -1, 0>,
                                                      iai::offset<0, 0, -1>,
                                                      iai::offset<0, 0, 0>,
                                                      iai::offset<0, 0, 1>,
                                                      iai::offset<0, 1, 0>,
                                                      iai::offset<1, 0, 0>>);
  constexpr auto summary = iai::detail::inspect_stencil_address_plan<false, true, view, view, decltype(p)>();
  static_assert(summary.points == 7 && summary.source_groups == 7 && summary.cacheable);
  static_assert(summary.point_origins == 7 && summary.source_bindings == 7);
  static_assert(summary.tile_outputs == 32UL * 32UL * 32UL && summary.fully_local_outputs == 30UL * 30UL * 30UL);
  static_assert(summary.cut_events == 6);
  CHECK(summary.spans > 0);
}

TEST_CASE("iai-stencil-plan.boundary-continuous-axes-eliminate-stencil-cuts", "[iai-stencil-plan]") {
  constexpr auto star_2d = iai::neighborhood<0, 1>(
    iai::offsets<iai::offset<-1, 0>, iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>, iai::offset<1, 0>>
  );
  using rtr_2d = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<4, 8>>;
  using rtl_2d = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtl<4, 8>>;
  using ltr_2d = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_ltr<4, 8>>;
  using rtr_18 = std::mdspan<double, std::dextents<std::size_t, 2>, layout_tiled::layout_rtr<1, 8>>;

  constexpr auto rtr_2d_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtr_2d, rtr_2d, decltype(star_2d)>();
  constexpr auto rtl_2d_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtl_2d, rtl_2d, decltype(star_2d)>();
  constexpr auto ltr_2d_summary
    = iai::detail::inspect_stencil_address_plan<true, true, ltr_2d, ltr_2d, decltype(star_2d)>();
  constexpr auto rtr_18_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtr_18, rtr_18, decltype(star_2d)>();

  static_assert(rtr_2d_summary.cut_events == 4);
  static_assert(rtl_2d_summary.cut_events == 2 && rtl_2d_summary.spans == 1 && rtl_2d_summary.packet_spans == 0);
  static_assert(ltr_2d_summary.cut_events == 2 && ltr_2d_summary.spans == 1 && ltr_2d_summary.packet_spans == 0);
  static_assert(rtr_18_summary.cut_events == 0 && rtr_18_summary.spans == 1 && rtr_18_summary.packet_spans == 0);

  constexpr auto star_3d = iai::neighborhood<0, 1, 2>(iai::offsets<
                                                      iai::offset<-1, 0, 0>,
                                                      iai::offset<0, -1, 0>,
                                                      iai::offset<0, 0, -1>,
                                                      iai::offset<0, 0, 0>,
                                                      iai::offset<0, 0, 1>,
                                                      iai::offset<0, 1, 0>,
                                                      iai::offset<1, 0, 0>>);
  using rtr_3d           = std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<2, 4, 8>>;
  using rtl_3d           = std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtl<2, 4, 8>>;
  using rtr_3d_u0        = std::mdspan<double, std::dextents<std::size_t, 3>, layout_tiled::layout_rtr<1, 4, 8>>;
  constexpr auto rtr_3d_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtr_3d, rtr_3d, decltype(star_3d)>();
  constexpr auto rtl_3d_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtl_3d, rtl_3d, decltype(star_3d)>();
  constexpr auto rtr_3d_u0_summary
    = iai::detail::inspect_stencil_address_plan<false, true, rtr_3d_u0, rtr_3d_u0, decltype(star_3d)>();
  static_assert(rtr_3d_summary.cut_events == 5);
  static_assert(rtl_3d_summary.cut_events == 3 && rtl_3d_summary.spans == 1 && rtl_3d_summary.packet_spans == 0);
  static_assert(rtr_3d_u0_summary.cut_events == 4);

  // Runtime end-to-end check on boundary-continuous layouts (including clipped boundaries and asymmetric offsets)
  auto verify_2d = [&]<class Layout>(std::size_t rows, std::size_t cols) {
    using view_t = std::mdspan<double, extents, Layout>;
    typename view_t::mapping_type map(extents(rows, cols));
    std::vector<double> in_buf(map.required_span_size()), out_buf(map.required_span_size(), -1.0);
    view_t in(in_buf.data(), map), out(out_buf.data(), map);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        in[i, j] = static_cast<double>(i * 100 + j + 1);
      }
    }
    const auto update = [](auto neighbors) {
      double acc = 0.0;
      for (std::size_t k = 0; k < neighbors.size(); ++k) {
        acc += static_cast<double>(k + 1) * neighbors[k];
      }
      return acc;
    };
    iai::stencil(iai::out<0, 1>(out), iai::in<0, 1>(in), star_2d, update);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        if (i == 0 || i + 1 == rows || j == 0 || j + 1 == cols) {
          CHECK((out[i, j]) == -1.0);
        } else {
          const double expected
            = 1.0 * in[i - 1, j] + 2.0 * in[i, j - 1] + 3.0 * in[i, j] + 4.0 * in[i, j + 1] + 5.0 * in[i + 1, j];
          CHECK((out[i, j]) == expected);
        }
      }
    }
  };
  verify_2d.template operator()<layout_tiled::layout_rtl<4, 8>>(12, 24);
  verify_2d.template operator()<layout_tiled::layout_ltr<4, 8>>(12, 24);
  verify_2d.template operator()<layout_tiled::layout_rtr<1, 8>>(10, 24);
  verify_2d.template operator()<layout_tiled::layout_ltl<8, 1>>(24, 10);

  // 3D end-to-end check on layout_rtl<2, 4, 8>
  {
    using ext3   = std::dextents<std::size_t, 3>;
    using view_t = std::mdspan<double, ext3, layout_tiled::layout_rtl<2, 4, 8>>;
    typename view_t::mapping_type map(ext3(6, 12, 16));
    std::vector<double> in_buf(map.required_span_size()), out_buf(map.required_span_size(), -3.0);
    view_t in(in_buf.data(), map), out(out_buf.data(), map);
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        for (std::size_t k = 0; k < 16; ++k) {
          in[i, j, k] = static_cast<double>(i * 1000 + j * 31 + k + 1);
        }
      }
    }
    iai::stencil(iai::out<0, 1, 2>(out), iai::in<0, 1, 2>(in), star_3d, [](auto n) {
      return n[0] + 2.0 * n[1] + 3.0 * n[2] + 4.0 * n[3] + 5.0 * n[4] + 6.0 * n[5] + 7.0 * n[6];
    });
    for (std::size_t i = 0; i < 6; ++i) {
      for (std::size_t j = 0; j < 12; ++j) {
        for (std::size_t k = 0; k < 16; ++k) {
          if (i == 0 || i + 1 == 6 || j == 0 || j + 1 == 12 || k == 0 || k + 1 == 16) {
            CHECK((out[i, j, k]) == -3.0);
          } else {
            const double expected = in[i - 1, j, k] + 2.0 * in[i, j - 1, k] + 3.0 * in[i, j, k - 1] + 4.0 * in[i, j, k]
                                    + 5.0 * in[i, j, k + 1] + 6.0 * in[i, j + 1, k] + 7.0 * in[i + 1, j, k];
            CHECK((out[i, j, k]) == expected);
          }
        }
      }
    }
  }
}
template <class Layout>
auto check_macroblock_geometry() -> void {
  using view = std::mdspan<double, extents, Layout>;
  typename view::mapping_type mapping(extents(24, 40));
  std::vector<double> a(mapping.required_span_size()), b(mapping.required_span_size());
  view input(a.data(), mapping), output(b.data(), mapping);
  for (std::size_t i = 0; i < 24; ++i) {
    for (std::size_t j = 0; j < 40; ++j) {
      input[i, j] = static_cast<double>(i * 100 + j);
    }
  }
  const iai::detail::stencil_box<2> interior{{3, 7}, {23, 37}};
  for (auto workers : {std::size_t{1}, std::size_t{4}}) {
    const auto plan = iai::detail::inspect_stencil_microtile_work_plan(output, input, points, interior, workers, 2048);
    CHECK(plan.left == iai::detail::stencil_outer_left<view>());
    CHECK(plan.cache_bytes > 0);
    CHECK(plan.useful_work == 20u * 30u);
    std::vector<unsigned> visits(24UL * 40UL);
    for (std::size_t work = 0; work < plan.work_count; ++work) {
      auto residue = work;
      iai::detail::stencil_box<2> block;
      for (std::size_t p = 0; p < 2; ++p) {
        auto d         = plan.left ? p : 1 - p;
        block.begin[d] = plan.active.begin[d] + (residue % plan.counts[d]) * plan.shape[d];
        residue /= plan.counts[d];
        block.end[d] = block.begin[d] + std::min(plan.shape[d], plan.active.end[d] - block.begin[d]);
      }
      for (auto i = block.begin[0]; i < block.end[0]; ++i) {
        for (auto j = block.begin[1]; j < block.end[1]; ++j) {
          ++visits[i * 40 + j];
        }
      }
    }
    for (auto i = plan.active.begin[0]; i < plan.active.end[0]; ++i) {
      for (auto j = plan.active.begin[1]; j < plan.active.end[1]; ++j) {
        CHECK(visits[i * 40 + j] == 1u);
      }
    }
    std::ranges::fill(b, -77.0);
    auto updater = [](auto neighbors) {
      double value = 1.0;
      for (auto x : neighbors) {
        value += x;
      }
      return value;
    };
    REQUIRE((iai::detail::stencil_complete_microtiles<decltype(input), decltype(points)>(input)));
    iai::detail::execute_stencil_microtiles(iai::detail::stencil_operation{output, input, points, updater}, plan);
    for (std::size_t i = 0; i < 24; ++i) {
      for (std::size_t j = 0; j < 40; ++j) {
        double expected = -77;
        if (i >= 3 && i < 23 && j >= 7 && j < 37) {
          expected = 1;
          for (std::size_t p = 0; p < decltype(points)::size; ++p) {
            expected += input
              [static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + points[p][0]),
               static_cast<std::size_t>(static_cast<std::ptrdiff_t>(j) + points[p][1])];
          }
        }
        CHECK((output[i, j]) == expected);
      }
    }
    auto empty   = interior;
    empty.end[0] = empty.begin[0];
    CHECK(iai::detail::inspect_stencil_microtile_work_plan(output, input, points, empty, workers).work_count == 0u);
    auto huge  = interior;
    huge.begin = {0, 0};
    huge.end.fill(std::numeric_limits<std::size_t>::max());
    const auto overflow = iai::detail::inspect_stencil_microtile_work_plan(output, input, points, huge, workers);
    CHECK(overflow.work_count > 0u);
    CHECK(overflow.footprint_bytes > 0u);
  }
}

TEST_CASE("stencil-plan.folded-macroblock-geometry", "[stencil-plan]") {
  check_macroblock_geometry<layout_tiled::layout_ltl<2, 4>>();
  check_macroblock_geometry<layout_tiled::layout_ltr<2, 4>>();
  check_macroblock_geometry<layout_tiled::layout_rtl<2, 4>>();
  check_macroblock_geometry<layout_tiled::layout_rtr<2, 4>>();
}
// Independent output-coordinate oracle for analytical lexicographic weights.
template <std::size_t Rank>
auto check_weighted_prefixes() -> void {
  for (bool left : {false, true}) {
    iai::detail::stencil_microtile_work_plan<Rank> plan;
    plan.left       = left;
    plan.work_count = plan.useful_work = 1;
    for (std::size_t d = 0; d < Rank; ++d) {
      plan.tile_shape[d]     = d + 2;
      plan.shape[d]          = d + 2;
      plan.logical_shape[d]  = plan.shape[d] * plan.tile_shape[d];
      plan.interior.begin[d] = d + 1;
      plan.interior.end[d]   = 17 + d * 7;
      plan.active.begin[d]   = plan.interior.begin[d] / plan.tile_shape[d];
      plan.active.end[d]     = (plan.interior.end[d] - 1) / plan.tile_shape[d] + 1;
      plan.counts[d]         = (plan.active.end[d] - plan.active.begin[d] - 1) / plan.shape[d] + 1;
      plan.work_count *= plan.counts[d];
      plan.useful_work *= plan.interior.end[d] - plan.interior.begin[d];
    }
    std::size_t accumulated = 0;
    for (std::size_t id = 0; id < plan.work_count; ++id) {
      CHECK(iai::detail::stencil_microtile_prefix(plan, id) == accumulated);
      auto block         = iai::detail::stencil_microtile_block(plan, id);
      std::size_t weight = 1;
      for (std::size_t d = 0; d < Rank; ++d) {
        std::size_t length = 0;
        for (auto coordinate = plan.interior.begin[d]; coordinate < plan.interior.end[d]; ++coordinate) {
          length
            += coordinate / plan.tile_shape[d] >= block.begin[d] && coordinate / plan.tile_shape[d] < block.end[d];
        }
        weight *= length;
      }
      accumulated += weight;
    }
    CHECK(accumulated == plan.useful_work);
    CHECK(iai::detail::stencil_microtile_prefix(plan, plan.work_count) == accumulated);
    for (int assignment : {0, 1, 2}) {
      for (auto grain : {std::size_t{1}, std::size_t{5}, plan.work_count + 1}) {
        for (auto workers : {std::size_t{1}, std::size_t{4}, plan.work_count + 3}) {
          plan.assignment      = assignment;
          plan.grain           = grain;
          std::size_t previous = 0, maximum = 0;
          for (std::size_t worker = 0; worker < workers; ++worker) {
            auto range = iai::detail::stencil_microtile_ownership(plan, worker, workers);
            CHECK(range.begin == previous);
            CHECK(range.begin <= range.end);
            CHECK(range.end <= plan.work_count);
            CHECK((range.begin == plan.work_count || range.begin % grain == 0));
            maximum = std::max(
              maximum,
              iai::detail::stencil_microtile_prefix(plan, range.end)
                - iai::detail::stencil_microtile_prefix(plan, range.begin)
            );
            previous = range.end;
          }
          CHECK(previous == plan.work_count);
          if (assignment == 0) {
            CHECK(maximum <= iai::detail::stencil_microtile_weighted_useful_bound(plan, workers));
          }
        }
      }
    }
    plan.assignment      = 0;
    plan.grain           = 5;
    plan.useful_work     = std::numeric_limits<std::size_t>::max();
    std::size_t previous = 0;
    for (std::size_t worker = 0; worker < 11; ++worker) {
      auto range = iai::detail::stencil_microtile_ownership(plan, worker, 11);
      CHECK(range.begin == previous);
      CHECK(range.begin <= range.end);
      CHECK(range.end <= plan.work_count);
      previous = range.end;
    }
    CHECK(previous == plan.work_count);
    auto first = iai::detail::stencil_microtile_ownership(plan, 0, 4);
    auto last  = iai::detail::stencil_microtile_ownership(plan, 3, 4);
    CHECK(first.begin == 0u);
    CHECK(last.end == plan.work_count);
  }
}
TEST_CASE("stencil-plan.uniform-weighted-bound-is-exact", "[stencil-plan]") {
  iai::detail::stencil_microtile_work_plan<1> plan;
  plan.tile_shape    = {2};
  plan.shape         = {3};
  plan.logical_shape = {6};
  plan.active        = {{0}, {72}};
  plan.interior      = {{0}, {144}};
  plan.work_count = plan.counts[0] = 24;
  plan.useful_work                 = 144;
  for (auto grain : {1u, 2u, 3u, 4u, 6u}) {
    plan.grain = grain;
    for (std::size_t workers = 1; workers < 31; ++workers) {
      std::size_t maximum = 0;
      for (std::size_t worker = 0; worker < workers; ++worker) {
        auto range = iai::detail::stencil_microtile_ownership(plan, worker, workers);
        maximum    = std::max(
          maximum,
          iai::detail::stencil_microtile_prefix(plan, range.end)
            - iai::detail::stencil_microtile_prefix(plan, range.begin)
        );
      }
      CHECK(maximum == iai::detail::stencil_microtile_weighted_useful_bound(plan, workers));
    }
  }
  plan.useful_work = std::numeric_limits<std::size_t>::max();
  CHECK(iai::detail::stencil_microtile_weighted_useful_bound(plan, 4) == plan.useful_work);
}
struct legacy_stencil_grain {
  static constexpr std::size_t grain = 3;
};
struct preferred_stencil_chunk : legacy_stencil_grain {
  static constexpr std::size_t chunk_by = 5;
};
TEST_CASE("stencil-plan.analytical-clipped-ownership", "[stencil-plan]") {
  static_assert(iai::detail::stencil_microtile_controls<legacy_stencil_grain>::grain == 3);
  static_assert(iai::detail::stencil_microtile_controls<preferred_stencil_chunk>::grain == 5);
  static_assert(iai::detail::stencil_microtile_controls<iai::detail::stencil_microtile_policy<2>>::kernel == 1);
  CHECK(iai::detail::stencil_microtile_sample_worker(10, 0, 8) == 0u);
  CHECK(iai::detail::stencil_microtile_sample_worker(10, 7, 8) == 9u);
  CHECK(iai::detail::stencil_microtile_sample_worker(1, 0, 1) == 0u);
  check_weighted_prefixes<1>();
  check_weighted_prefixes<2>();
  check_weighted_prefixes<3>();
  CHECK(
    iai::detail::stencil_microtile_target(std::numeric_limits<std::size_t>::max(), 4, 4)
    == std::numeric_limits<std::size_t>::max()
  );
}
} // namespace
