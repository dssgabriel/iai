# `iai::md_copy`

Include `<iai/md_copy.hpp>` and link `iai::iai`. `iai::md_copy` is a
layout-aware copy specialization built on [`iai::md_map`](md-map.md) for
identical-layout bulk transfers, affine-to-tiled packing and unpacking, retiling,
transpositions, tensor permutations, and cross-type conversions.

```cpp
#include <iai/md_copy.hpp>

enum : std::size_t { I, J };

// Direct copy (identity axis order <0, 1, ..., Rank - 1>):
iai::md_copy(dst_tiled, src_row_major);

// Projected copy with axis permutation (out-of-place transpose):
iai::md_copy(iai::out<J, I>(dst_transposed), iai::in<I, J>(src));
```

One eager call completes before returning.

## Overloads and contracts

`iai::md_copy` provides two overloads:

1. **Projected form:** `iai::md_copy(iai::out<OutAxes...>(dst), iai::in<InAxes...>(src))`
   - Requires a write-only 1-argument `iai::out` binding and an `iai::in`
     binding.
   - Output and input axis lists must form an exact bijection (same rank and
     identical axis set, possibly permuted for transpositions or tensor
     permutations).
   - Statically rejects `iai::inout`, 2-argument `iai::out(view, identity)`,
     broadcasting (omitted axes), rank/axis mismatches, and incompatible static
     extents.
2. **Direct convenience form:** `iai::md_copy(dst, src)`
   - Accepts two `std::mdspan` views of identical non-zero rank with a mutable
     destination and compatible static extents, binding identity axes
     `<0, 1, ..., Rank - 1>`.

In both forms, the destination element type must be assignable from the source
value type (identical types or explicit conversions via `static_cast`), and
non-default-constructible types are supported. Dynamic extent mismatches and
invalid partial overlap are asserted in Debug builds. Self-copy with identical
mappings is a safe no-op.

## Execution paths

`iai::md_copy` selects between two internal paths without allocating temporary
buffers or implicitly packing intermediate arrays:

- **Bulk transfer (`bulk_memcpy`):** Selected when destination and source share
  identical exhaustive, unique mappings, identical axis order, identical
  trivially-copyable value types, and `std::default_accessor`. Dispatches to
  `std::memcpy` (parallel chunked across OpenMP threads for transfers of at
  least 256 KiB), avoiding per-element multidimensional index arithmetic.
- **Layout-aware conversion (`map_conversion`):** Delegates to
  [`iai::md_map`](md-map.md) for layout conversions (standard ↔ tiled),
  retiling, transpositions and tensor permutations, cross-type conversions,
  non-trivially-copyable element types, custom accessors, and `std::submdspan`
  (`layout_tiled_strided`) views.

See [`iai::md_map`](md-map.md), the
[computational model](../design/iai/computational_model.md), and the
[Iai architecture](../design/iai/architecture.md) for full details of the
underlying blocked conversion and micro-transposition mechanics.
