// include/iai/detail/md_copy.hpp -*-C++-*-
// SPDX-License-Identifier: Apache-2.0

#ifndef INCLUDED_IAI_DETAIL_MD_COPY
#define INCLUDED_IAI_DETAIL_MD_COPY

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include "../bindings.hpp"
#include "../md_map.hpp"

namespace iai::detail {

// ---------------------------------------------------------------------------
// Compile-time validation for iai::md_copy
// ---------------------------------------------------------------------------

template <class Output, class Input>
consteval auto md_copy_axes_bijective() -> bool {
  if constexpr (Output::axes_type::size != Input::axes_type::size) {
    return false;
  } else {
    return map_input_axes_valid<Output, Input>();
  }
}

template <class DstView, class SrcView>
consteval auto md_copy_value_compatible() -> bool {
  using dst_type  = std::remove_cvref_t<DstView>;
  using src_type  = std::remove_cvref_t<SrcView>;
  using dst_ref   = typename dst_type::reference;
  using dst_value = typename dst_type::value_type;
  using src_value = typename src_type::value_type;
  if constexpr (std::same_as<dst_value, src_value>) {
    return std::is_copy_constructible_v<dst_value> && std::is_assignable_v<dst_ref, dst_value>;
  } else {
    return std::is_constructible_v<dst_value, const src_value&> && std::is_assignable_v<dst_ref, dst_value>;
  }
}

template <class Output, class Input>
consteval auto valid_md_copy_call() -> bool {
  using output_type = std::remove_cvref_t<Output>;
  using input_type  = std::remove_cvref_t<Input>;
  if constexpr (is_output_binding_v<output_type> && is_input_binding_v<input_type>) {
    if constexpr (!output_type::is_inout && !output_type::has_identity
                  && md_copy_axes_bijective<output_type, input_type>()) {
      return md_copy_value_compatible<typename output_type::view_type, typename input_type::view_type>();
    }
  }
  return false;
}

template <class DstView, class SrcView>
consteval auto valid_direct_md_copy_call() -> bool {
  using dst_type = std::remove_cvref_t<DstView>;
  using src_type = std::remove_cvref_t<SrcView>;
  if constexpr (mdspan_view<dst_type> && mdspan_view<src_type>) {
    if constexpr (dst_type::rank() > 0 && dst_type::rank() == src_type::rank()
                  && !std::is_const_v<typename dst_type::element_type>) {
      for (std::size_t d = 0; d < dst_type::rank(); ++d) {
        const std::size_t dst_ext = dst_type::static_extent(d);
        const std::size_t src_ext = src_type::static_extent(d);
        if (dst_ext != std::dynamic_extent && src_ext != std::dynamic_extent && dst_ext != src_ext) {
          return false;
        }
      }
      return md_copy_value_compatible<dst_type, src_type>();
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Path selection & bulk memcpy execution
// ---------------------------------------------------------------------------

enum class md_copy_path : std::uint8_t {
  bulk_memcpy,
  map_conversion
};

template <class Output, class Input>
consteval auto md_copy_bulk_memcpy_eligible() -> bool {
  using out_view  = typename Output::view_type;
  using in_view   = typename Input::view_type;
  using out_value = typename Output::value_type;
  using in_value  = typename Input::value_type;
  return std::same_as<out_value, in_value> && std::is_trivially_copyable_v<out_value>
         && md_map_has_default_accessor<out_view>() && md_map_has_default_accessor<in_view>();
}

template <class Output, class Input>
[[nodiscard]] auto md_copy_plan_path(const Output& output, const Input& input) noexcept -> md_copy_path {
  if constexpr (md_copy_bulk_memcpy_eligible<Output, Input>()) {
    if (output.view().is_exhaustive() && output.view().is_unique() && md_map_identical_dense_mapping(output, input)) {
      return md_copy_path::bulk_memcpy;
    }
  }
  return md_copy_path::map_conversion;
}

template <class Output, class Input>
auto execute_md_copy_bulk_memcpy(const Output& output, const Input& input) noexcept -> void {
  using value_type      = typename Output::value_type;
  const auto total      = static_cast<std::size_t>(output.view().size());
  auto* const dst       = output.view().data_handle();
  const auto* const src = input.view().data_handle();
  if (total == 0 || dst == src) {
    return;
  }

  const std::size_t total_bytes = total * sizeof(value_type);
#if defined(IAI_ENABLE_OPENMP) && defined(_OPENMP)
  constexpr std::size_t parallel_memcpy_min_bytes = std::size_t{256} * 1024;
  if (total_bytes >= parallel_memcpy_min_bytes) {
#pragma omp parallel
    {
      const auto tid                = static_cast<std::size_t>(omp_get_thread_num());
      const auto nthreads           = static_cast<std::size_t>(omp_get_num_threads());
      const std::size_t chunk_elems = (total + nthreads - 1) / nthreads;
      const std::size_t begin       = std::min(total, tid * chunk_elems);
      const std::size_t end         = std::min(total, begin + chunk_elems);
      if (begin < end) {
        std::memcpy(dst + begin, src + begin, (end - begin) * sizeof(value_type));
      }
    }
    return;
  }
#endif
  std::memcpy(dst, src, total_bytes);
}

template <class Output, class Input>
[[nodiscard]] auto inspect_md_copy_path(const Output& output, const Input& input) noexcept -> md_copy_path {
  return md_copy_plan_path(output, input);
}

template <class DstView, class SrcView, std::size_t... Is>
[[nodiscard]] auto
inspect_direct_md_copy_path_impl(const DstView& dst, const SrcView& src, std::index_sequence<Is...>) noexcept
  -> md_copy_path {
  return md_copy_plan_path(iai::out<Is...>(dst), iai::in<Is...>(src));
}

template <class DstView, class SrcView>
  requires (valid_direct_md_copy_call<DstView, SrcView>())
[[nodiscard]] auto inspect_md_copy_path(const DstView& dst, const SrcView& src) noexcept -> md_copy_path {
  return inspect_direct_md_copy_path_impl(dst, src, std::make_index_sequence<DstView::rank()>{});
}

template <class Output, class Input>
auto dispatch_md_copy(const Output& output, const Input& input) -> void {
  const auto inputs  = std::forward_as_tuple(input);
  const auto extents = validate_md_map_runtime(output, inputs, std::index_sequence<0>{});
  for (const std::size_t ext : extents) {
    if (ext == 0) {
      return;
    }
  }

  if constexpr (md_copy_bulk_memcpy_eligible<Output, Input>()) {
    if (md_copy_plan_path(output, input) == md_copy_path::bulk_memcpy) {
      execute_md_copy_bulk_memcpy(output, input);
      return;
    }
  }

  using out_value = typename Output::value_type;
  using in_value  = typename Input::value_type;
  iai::md_map(output, input, [](const in_value& value) -> out_value {
    if constexpr (std::same_as<out_value, in_value>) {
      return value;
    } else {
      return static_cast<out_value>(value);
    }
  });
}

template <class DstView, class SrcView, std::size_t... Is>
auto dispatch_direct_md_copy(DstView dst, SrcView src, std::index_sequence<Is...>) -> void {
  dispatch_md_copy(iai::out<Is...>(dst), iai::in<Is...>(src));
}

} // namespace iai::detail

#endif // INCLUDED_IAI_DETAIL_MD_COPY
