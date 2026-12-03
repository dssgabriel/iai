// SPDX-License-Identifier: Apache-2.0
#ifndef INCLUDED_IAI_TUNING
#define INCLUDED_IAI_TUNING

#include "detail/tuning_native_reduce.hpp"
#include "md_reduce.hpp"

namespace iai::tuning {

using host_target = iai::detail::host_native_tiled_schedule_policy;

/// Select storage and an executable schedule for a statically described reduction.
template <class Workload, class Candidates, class Target = host_target>
[[nodiscard]] consteval auto recommend_storage() {
  return iai::detail::recommend_native_storage<Workload, Target>(Candidates{});
}

} // namespace iai::tuning

namespace iai {

/// Execute the exact schedule returned by recommend_storage.
template <std::size_t... ReductionAxes, auto Config, class... Arguments>
  requires (
    detail::valid_native_tiled_reduce_call<detail::axis_list<ReductionAxes...>, Arguments...>()
    && detail::native_storage_configuration_matches<
      std::remove_cv_t<decltype(Config)>,
      detail::axis_list<ReductionAxes...>,
      Arguments...>()
  )
void md_reduce(tuning::configuration_tag<Config>, Arguments&&... arguments) {
  auto args = std::forward_as_tuple(std::forward<Arguments>(arguments)...);
  detail::execute_native_storage_configuration<std::remove_cv_t<decltype(Config)>>(
    args,
    std::make_index_sequence<sizeof...(Arguments) - 2>{}
  );
}

} // namespace iai

#endif // INCLUDED_IAI_TUNING
