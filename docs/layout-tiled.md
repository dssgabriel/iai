# Tiled mdspan layouts

The `layout_tiled` mappings describe physical tiled storage for C++23
`std::mdspan`. Link the CMake target `layout_tiled::layout_tiled` and include
the header for the selected layout.

| Layout | Header | Tile order | Element order within each tile |
|---|---|---|---|
| `layout_tiled::layout_rtr<T...>` | `<layout_tiled/layout_rtr.hpp>` | Right | Right |
| `layout_tiled::layout_rtl<T...>` | `<layout_tiled/layout_rtl.hpp>` | Right | Left |
| `layout_tiled::layout_ltr<T...>` | `<layout_tiled/layout_ltr.hpp>` | Left | Right |
| `layout_tiled::layout_ltl<T...>` | `<layout_tiled/layout_ltl.hpp>` | Left | Left |

Right order varies the last dimension fastest; left order varies the first
dimension fastest. Each template argument supplies one physical tile extent.
Rank is arbitrary and positive, and tile extents are compile-time constants.

```cpp
#include <cstddef>
#include <experimental/mdspan>
#include <vector>
#include <layout_tiled/layout_rtr.hpp>

using extents = std::dextents<std::size_t, 2>;
using layout = layout_tiled::layout_rtr<8, 16>;

layout::mapping<extents> mapping(extents(64, 96));
std::vector<double> storage(mapping.required_span_size());
std::mdspan<double, extents, layout> values(storage.data(), mapping);

values[10, 20] = 1.0;
```

Logical extents must be positive and divisible by the corresponding tile
extents. The rank must match the number of tile extents, and the required span
size must be representable by the mapping's index type. Static violations are
diagnosed at compile time where possible; dynamic preconditions are asserted
in Debug builds and remain the caller's responsibility in Release builds.

The view does not own or rearrange elements. Populate or copy values through a
view with the selected mapping; changing a view's mapping type does not convert
an existing array to another physical layout.

Physical storage tiles are distinct from execution blocks selected by Iai.
[`md_reduce`](md-reduce.md) and [`stencil`](stencil.md) derive traversal from
their operands. Performance also depends on the operation, tile geometry and
executor. See [storage and execution locality](../design/locality.md) and the
[layout design notes](../design/layout-tiled/README.md) for investigations and
storage-selection work.
