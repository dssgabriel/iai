# Tiled mdspan layouts

The `layout_tiled` mappings describe physical tiled storage for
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
--8<-- "doc_examples.test.cpp:quick_start"
```

Logical extents must be non-negative and divisible by the corresponding tile
extents. The rank must match the number of tile extents, and the required span
size must be representable by the mapping's index type. Static violations are
diagnosed at compile time where possible; dynamic preconditions are asserted
in Debug builds and remain the caller's responsibility in Release builds.

### Stridedness and stride queries

The base tiled mappings follow ISO C++26 `[mdspan.layout.reqmts]` consistently
with `layout_tiled_strided`:

- `is_strided()` returns `true` when the mapping is globally affine over its
  entire domain (e.g., empty mappings, single-tile extents, unit tile extents,
  rank-1 views, or multi-tile views whose tile boundaries remain stride-continuous),
  and `false` otherwise.
- `is_always_strided()` returns `true` whenever every valid runtime extent
  instantiation of `Extents` is guaranteed to satisfy `is_strided()`.
- `stride(r)` has precondition `is_strided() && r < rank()` and returns the
  global element stride along dimension `r` (`0` for empty mappings).
- `tstride(r)` returns the compile-time intra-tile element stride along
  dimension `r` unconditionally (paralleling `textent(r)` and `tile_size()`).

The view does not own or rearrange elements. Populate or copy values through a
view with the selected mapping; changing a view's mapping type does not convert
an existing array to another physical layout.

Physical storage tiles are distinct from execution blocks selected by Iai.
[`md_reduce`](md-reduce.md) and [`stencil`](stencil.md) derive traversal from
their operands. Performance also depends on the operation, tile geometry and
executor. See [computational model](../design/iai/computational_model.md) and the
[design documentation](../design/README.md) for investigations and
storage-selection work.

## Slicing

Use `std::submdspan` when the selected mdspan provider supports it. The
mapping's `submdspan_mapping` customization computes the offset into the
original storage and selects the result layout:

- A full slice in every dimension preserves the source mapping.
- A scalar or statically empty slice uses `std::layout_right`.
- A slice whose mapping is statically guaranteed affine uses `std::layout_stride`.
- Other slices use `layout_tiled::layout_tiled_strided`, which retains the tile
  geometry and the slice offsets and strides across tile boundaries.

The subview refers to the same allocation as the original view.
