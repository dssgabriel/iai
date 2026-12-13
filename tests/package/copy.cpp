// SPDX-License-Identifier: Apache-2.0
#include <array>

#include <iai/md_copy.hpp>
#include <layout_tiled/layout_rtr.hpp>

auto main() -> int {
  using view = std::mdspan<int, std::extents<std::size_t, 2, 2>, layout_tiled::layout_rtr<2, 2>>;
  std::array src{1, 2, 3, 4};
  std::array<int, 4> dst{};
  iai::md_copy(view{dst.data()}, view{src.data()});
  return dst != src;
}
