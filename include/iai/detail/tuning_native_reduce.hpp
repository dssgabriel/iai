// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_DETAIL_TUNING_NATIVE_REDUCE
#define INCLUDED_IAI_DETAIL_TUNING_NATIVE_REDUCE

#include <array>
#include <cstddef>
#if defined(LAYOUT_TILED_KOKKOS_MDSPAN)
#include <experimental/mdspan>
#else
#include <mdspan>
#endif
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../tuning/storage.hpp"
#include "native_tiled_reduce_policy.hpp"

namespace iai::detail {

template <class Workload, std::size_t I>
using storage_operand = std::tuple_element_t<I, typename Workload::operands>;

template <class Workload, auto Candidate, std::size_t I>
struct native_storage_mapping {
  using operand_axes          = typename storage_operand<Workload, I>::axes_type;
  static constexpr auto order = Candidate.layouts[I];

  static auto layout_for(operand_axes) {
    return []<std::size_t... Axes>(axis_list<Axes...>) -> auto {
      if constexpr (order == tuning::layout_order::rtr) {
        return std::type_identity<layout_tiled::layout_rtr<Candidate.tile_extents[Axes]...>>{};
      } else if constexpr (order == tuning::layout_order::rtl) {
        return std::type_identity<layout_tiled::layout_rtl<Candidate.tile_extents[Axes]...>>{};
      } else if constexpr (order == tuning::layout_order::ltr) {
        return std::type_identity<layout_tiled::layout_ltr<Candidate.tile_extents[Axes]...>>{};
      } else {
        return std::type_identity<layout_tiled::layout_ltl<Candidate.tile_extents[Axes]...>>{};
      }
    }(operand_axes{});
  }

  template <std::size_t... Axes>
  static auto extents_for(axis_list<Axes...>) -> std::extents<std::size_t, Workload::extents[Axes]...>;

  using layout_type  = typename decltype(layout_for(operand_axes{}))::type;
  using extents_type = decltype(extents_for(operand_axes{}));
  using view_type    = std::mdspan<
       typename storage_operand<Workload, I>::value_type,
       std::dextents<std::size_t, operand_axes::size>,
       layout_type>;
};

template <class Workload, auto Candidate, std::size_t... Is>
auto native_storage_inputs(std::index_sequence<Is...>) -> std::tuple<projected_input_view<
  typename native_storage_mapping<Workload, Candidate, Is + 1>::view_type,
  typename storage_operand<Workload, Is + 1>::axes_type>...>;

template <class Workload, class Policy, auto Candidate>
consteval auto estimate_native_storage() {
  constexpr auto rank = Workload::extents.size();
  tuning::detail::storage_estimate<rank> result{};
  if constexpr (tuning::detail::legal_candidate<Workload, Candidate>()) {
    using operand = storage_operand<Workload, 0>;
    using view    = typename native_storage_mapping<Workload, Candidate, 0>::view_type;
    using output  = std::conditional_t<
       operand::is_inout,
       projected_inout_view<view, typename operand::axes_type>,
       projected_output_view<view, typename operand::axes_type, typename operand::value_type>>;
    using input_indices  = std::make_index_sequence<std::tuple_size_v<typename Workload::operands> - 1>;
    using inputs         = decltype(native_storage_inputs<Workload, Candidate>(input_indices{}));
    using reduction_axes = typename Workload::reduction_axes;

    result.legal = true;
    if constexpr (!native_complete_fragment_compatible_v<output, inputs>) {
      result.schedule = {tuning::execution_path::scalar, {}, 0, 1, 1, 1};
    } else {
      std::array<std::size_t, rank> tile_counts{};
      for (std::size_t axis = 0; axis < rank; ++axis) {
        tile_counts[axis] = Workload::extents[axis] / Candidate.tile_extents[axis];
      }
      const auto native = select_native_tiled_reduction_schedule_from_tile_counts<
        reduction_axes,
        output,
        inputs,
        native_tiled_reduction_override::automatic,
        Policy>(tile_counts);
      auto path = tuning::execution_path::reduction_blocked_fragment;
      if (native.path == native_tiled_reduction_path::complete_fragment) {
        path = tuning::execution_path::complete_fragment;
      } else if (native.path == native_tiled_reduction_path::staged_fragment && native.block_shape.tile_count() > 1) {
        path = tuning::execution_path::staged_fragment;
      }

      using fragment  = native_fragment_shape<output, Policy>;
      result.schedule = {
        path,
        native.block_shape.tile_extents,
        native.block_working_set_bytes,
        fragment::rows,
        fragment::columns,
        fragment::policy::REDUCTION_UNROLL
      };

      const auto blocks = native_tile_block_counts(tile_counts, native.block_shape);
      double stages     = 1.0;
      for (auto axis : reduction_axes::values) {
        stages *= static_cast<double>(blocks[axis]);
      }
      const auto output_passes = 2.0 * stages - (output::is_inout ? 0.0 : 1.0);
      double output_bytes      = sizeof(typename output::value_type);
      for (auto axis : output::axes_type::values) {
        output_bytes *= static_cast<double>(Workload::extents[axis]);
      }
      // Compare layouts by projected traffic before any cross-work-item reuse.
      result.traffic_bytes = native_reduction_input_bytes<inputs>(tile_counts, blocks, rank, input_indices{})
                             + output_bytes * output_passes;
    }
  }
  return result;
}

template <class Workload, class Policy, auto Candidate, auto Schedule>
struct native_storage_configuration {
  using workload_type                = Workload;
  using policy                       = Policy;
  static constexpr auto status       = tuning::storage_status::recommended;
  static constexpr auto tile_extents = Candidate.tile_extents;
  static constexpr auto layouts      = Candidate.layouts;
  static constexpr auto schedule     = Schedule;

  [[nodiscard]] static constexpr auto valid() noexcept -> bool {
    return true;
  }

  template <std::size_t I>
  using layout_type = typename native_storage_mapping<Workload, Candidate, I>::layout_type;

  template <std::size_t I>
  using extents_type = typename native_storage_mapping<Workload, Candidate, I>::extents_type;
};

template <class>
inline constexpr bool is_native_storage_configuration_v = false;

template <class Workload, class Policy, auto Candidate, auto Schedule>
inline constexpr bool
  is_native_storage_configuration_v<native_storage_configuration<Workload, Policy, Candidate, Schedule>>
  = true;

template <class Workload, class Policy, auto... Candidates>
consteval auto recommend_native_storage(tuning::storage_candidates<Candidates...>) {
  constexpr auto rank = Workload::extents.size();
  using indices       = std::make_index_sequence<std::tuple_size_v<typename Workload::operands>>;
  if constexpr (!tuning::detail::valid_workload<Workload>(indices{})) {
    return tuning::unavailable_storage_configuration{};
  } else {
    constexpr std::array<tuning::detail::storage_estimate<rank>, sizeof...(Candidates)> estimates{
      estimate_native_storage<Workload, Policy, Candidates>()...
    };
    constexpr auto index = tuning::detail::select_storage_candidate(estimates);
    if constexpr (index == sizeof...(Candidates)) {
      return tuning::unavailable_storage_configuration{};
    } else {
      return native_storage_configuration<
        Workload,
        Policy,
        std::get<index>(std::tuple{Candidates...}),
        estimates[index].schedule>{};
    }
  }
}

template <class Config, class Bindings, std::size_t... Is>
consteval auto native_storage_bindings_match(std::index_sequence<Is...>) -> bool {
  using workload = typename Config::workload_type;
  auto matches   = []<std::size_t I>() -> auto {
    using binding = std::tuple_element_t<I, Bindings>;
    using view    = typename binding::view_type;
    using operand = storage_operand<workload, I>;
    if constexpr (!std::is_same_v<typename binding::axes_type, typename operand::axes_type>
                  || !std::is_same_v<typename binding::value_type, typename operand::value_type>
                  || !std::is_same_v<typename view::layout_type, typename Config::template layout_type<I>>
                  || !std::
                       is_same_v<typename view::accessor_type, std::default_accessor<typename view::element_type>>) {
      return false;
    } else {
      if constexpr (I == 0) {
        if (binding::is_inout != operand::is_inout) {
          return false;
        }
      }
      for (std::size_t d = 0; d < view::rank(); ++d) {
        const auto known = view::static_extent(d);
        if (known != std::dynamic_extent && known != workload::extents[binding::axes_type::values[d]]) {
          return false;
        }
      }
      return true;
    }
  };
  return (matches.template operator()<Is>() && ...);
}

template <class Config, class ReductionAxes, class... Arguments>
consteval auto native_storage_configuration_matches() -> bool {
  if constexpr (!is_native_storage_configuration_v<Config>) {
    return false;
  } else {
    using workload       = typename Config::workload_type;
    constexpr auto count = std::tuple_size_v<typename workload::operands>;
    if constexpr (sizeof...(Arguments) != count + 1
                  || !std::is_same_v<ReductionAxes, typename workload::reduction_axes>) {
      return false;
    } else {
      using bindings = std::tuple<std::remove_cvref_t<Arguments>...>;
      return native_storage_bindings_match<Config, bindings>(std::make_index_sequence<count>{});
    }
  }
}

template <class Config, class Binding>
auto native_storage_extents_match(const Binding& binding) -> bool {
  using view     = typename Binding::view_type;
  using workload = typename Config::workload_type;
  if constexpr (view::rank_dynamic() != 0) {
    for (std::size_t d = 0; d < view::rank(); ++d) {
      if (static_cast<std::size_t>(binding.view().extent(d)) != workload::extents[Binding::axes_type::values[d]]) {
        return false;
      }
    }
  }
  return true;
}

template <class Config, class Args, std::size_t... Is>
void execute_native_storage_configuration(Args& args, std::index_sequence<Is...>) {
  using reduction_axes = typename Config::workload_type::reduction_axes;
  using policy         = typename Config::policy;
  const auto& output   = std::get<0>(args);
  if (!(native_storage_extents_match<Config>(output) && ...
        && native_storage_extents_match<Config>(std::get<Is + 1>(args)))) {
    throw std::invalid_argument("iai::md_reduce: extents differ from storage recommendation");
  }

  auto inputs         = std::tuple{std::get<Is + 1>(args)...};
  auto&& updater      = std::get<sizeof...(Is) + 1>(args);
  constexpr auto plan = Config::schedule;
  constexpr native_tile_block_shape<plan.block_tiles.size()> shape{plan.block_tiles};
  if constexpr (plan.path == tuning::execution_path::scalar) {
    host_scalar_native_tiled_reduce<reduction_axes>(output, inputs, updater);
  } else if constexpr (plan.path == tuning::execution_path::complete_fragment) {
    host_complete_native_fragment_reduce<reduction_axes, policy>(output, inputs, updater);
  } else if constexpr (plan.path == tuning::execution_path::staged_fragment) {
    host_staged_native_fragment_reduce<reduction_axes, policy>(output, inputs, updater, shape);
  } else if constexpr (shape.tile_count() == 1) {
    host_reduction_blocked_native_fragment_reduce<reduction_axes, policy>(output, inputs, updater);
  } else {
    host_rectangular_reduction_blocked_native_fragment_reduce<reduction_axes, policy>(output, inputs, updater, shape);
  }
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_TUNING_NATIVE_REDUCE
