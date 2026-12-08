# Tiled layouts and slicing

This tutorial walks through choosing among the four base `layout_tiled` policies, querying tile-grid geometry, and taking non-copying subviews with C++26 `std::submdspan`.

## 1. Compare the four layout orders

Start from a $4 \times 4$ matrix with $2 \times 2$ physical tiles and inspect two offsets inside the first tile (`(0, 1)` and `(1, 0)`) and two neighboring tile origins (`(0, 2)` and `(2, 0)`):

```cpp
--8<-- "doc_examples.test.cpp:layout_orders"
```

| Layout with $2 \times 2$ tiles | `(0, 1)` | `(1, 0)` | `(0, 2)` | `(2, 0)` |
| :--- | ---: | ---: | ---: | ---: |
| `layout_rtr<2, 2>` | `1` | `2` | `4` | `8` |
| `layout_rtl<2, 2>` | `2` | `1` | `4` | `8` |
| `layout_ltr<2, 2>` | `1` | `2` | `8` | `4` |
| `layout_ltl<2, 2>` | `2` | `1` | `8` | `4` |

The first pair shows the **tile-local order** ($U$): `layout_*r` varies the last axis fastest (`(0, 1) -> 1`), whereas `layout_*l` varies the first axis fastest (`(1, 0) -> 1`).
The second pair shows the **tile-level order** ($G$): `layout_r*` places tile `(0, 1)` before `(1, 0)` (`(0, 2) -> 4`), whereas `layout_l*` does the opposite (`(2, 0) -> 4`).

## 2. Inspect tile geometry and linearity traits

Base tiled mappings expose division-free tile-grid helpers (`tile_grid_extents()`, `tile_grid_offset(...)`, `tile_and_local_coords(...)`) and compile-time linearity traits (`has_linear_fast_dim()`):

```cpp
--8<-- "doc_examples.test.cpp:tiled_mapping_queries"
```

For `layout_rtl<2, 4>` over a $4 \times 8$ array:

- `tile_grid_extents()` returns `{2, 2}` (two tiles per axis).
- `has_linear_fast_dim()` is `true` because the fastest outer axis (columns) has constant global stride `2` across tile boundaries.
- `tile_grid_offset(1, 1)` computes tile `(1, 1)`'s base offset (`24`) without division.
- `tile_and_local_coords(3, 5)` splits `(3, 5)` into tile `{1, 1}` and local `{1, 1}` in a single `divmod` per dimension.

## 3. Slice a tiled view with `std::submdspan`

When using a C++26 `<mdspan>` provider with `std::submdspan` support (or Kokkos `mdspan`), slicing a tiled view shares the underlying allocation without copying elements:

```cpp
--8<-- "doc_examples.test.cpp:submdspan"
```

Dropping row `0` starts the view partway through the first row of $2 \times 2$ tiles, so `std::submdspan` returns a `layout_tiled::layout_tiled_strided<2, 2>` view whose `is_strided()` is `false`.
Writing `rows[1, 2] = 7` updates `matrix[2, 2]` in place.

See the [Tiled layouts](../api/layout-tiled.md) and [Slicing tiled views](../api/submdspan.md) API references for the complete query surface and constraints.
