# Pointwise mapping and copy

`iai::md_map` and `iai::md_copy` execute independent element-wise operations over standard, tiled, sliced tiled (`layout_tiled_strided`), and custom `std::mdspan` views:

- Use [`iai::md_map`](#iaimd_map) to apply a pure, value-returning callable at every output coordinate, with automatic broadcasting for inputs that omit output axes.
- Use [`iai::md_copy`](#iaimd_copy) for layout-aware copies, standard-to-tiled packing and unpacking, retiling, transpositions, tensor permutations, and cross-type conversions without a user callback.

## `iai::md_map`

Include `<iai/md_map.hpp>` and link `iai::iai`.

```cpp
namespace iai {
template <class... Arguments>
void md_map(Arguments&&... arguments);
}
```

**Arguments**

- `arguments...` is a forwarding pack supplied in this order:
  - `output` is the sole output binding: either write-only 1-argument `iai::out<OutAxes...>(view)` or read-modify-write `iai::inout<OutAxes...>(view)`.
    Two-argument `iai::out<OutAxes...>(view, identity)` is statically rejected.
  - `inputs...` is zero or more `iai::in<InAxes...>(view)` bindings, in callable argument order.
  - `fn` is a pure, value-returning callable passed last:
    - With `iai::out`: invoked as `fn(in_values...)` and its return value is assigned to the output element.
    - With `iai::inout`: invoked as `fn(current_out, in_values...)` and its return value replaces the output element.
    - `void`-returning mutating callables are statically rejected.
    - Must support concurrent calls when compiled with OpenMP.

**Returns**

- `void`

The call executes eagerly and completes before returning.

### Contracts

- **Axes and broadcasting:** Axis IDs are compile-time `std::size_t` values and must be unique within each binding.
  Every axis referenced by an input must appear in the output binding; unlike `iai::md_reduce`, axis IDs need not be dense from zero.
  Omitted output axes broadcast naturally across the input.
- **Extents:** Shared axes must agree on logical extents.
  Static mismatches are rejected at compile time; dynamic mismatches are asserted in Debug builds.
- **Supported layouts and value types:** All standard strided layouts (`std::layout_right`, `std::layout_left`, `std::layout_stride`), all four [base tiled layouts](layout-tiled.md), [`layout_tiled_strided`](submdspan.md) views from `std::submdspan`, and arbitrary custom `std::mdspan` layouts are supported.
  Operands may mix layouts, tile shapes, axis orders, value types, and accessors.
  Output value types do not need to be default-constructible.
- **Aliasing:** Output storage must either be disjoint from every input or match an input with identical data handle, mapping, and axis projection (exact pointwise in-place update).
  Partial or permuted aliasing is undefined behavior and asserted in Debug builds.

### Execution paths

Iai inspects operand mappings and axis projections internally and selects an execution path without allocating temporary buffers or implicitly packing data:

- **`flat_dense`:** Streams linearly when all operands share identical exhaustive, unique mappings, identical axis projections, and `std::default_accessor`.
- **`affine_strided`:** Traverses globally strided operands with unit-stride output vectorization when no input is transposed relative to the output.
- **`tiled_aligned`:** Iterates physical tiles directly when the output is contiguous-tiled and every tiled input shares matching tile extents and phases (including `layout_tiled_strided` subdomains).
- **`blocked_conversion`:** Uses L1-resident macro-blocks aligned to `std::lcm` of output and input tile extents, splits blocks at physical tile boundaries to eliminate per-element divisions, and applies an in-register $4 \times 4$ / $2 \times 2$ micro-transpose on disjoint unary transposed conversions.
- **`direct_fallback`:** Parallel coordinate traversal for custom or non-contiguous mappings.

OpenMP builds parallelize independent output work.
Output visitation order is unspecified, and the callable is treated as opaque (never inspected or algebraically rewritten).

### Example: broadcasted affine transform

Combine a tiled matrix `in` with 1D row bias and column scale vectors via broadcasting:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:md_map"
```

---

## `iai::md_copy`

Include `<iai/md_copy.hpp>` and link `iai::iai`.
`iai::md_copy` specializes `iai::md_map` for pure element copies with an additional bulk `std::memcpy` fast path.

```cpp
namespace iai {
// Projected form (supports axis permutations for transposes and tensor permutations)
template <class Output, class Input>
auto md_copy(const Output& output, const Input& input) -> void;

// Direct mdspan convenience form (identity axis order <0, 1, ..., Rank - 1>)
template <class DstView, class SrcView>
auto md_copy(DstView dst, SrcView src) -> void;
}
```

**Arguments**

- **Projected form:**
  - `output` is a write-only 1-argument `iai::out<OutAxes...>(dst)` binding.
  - `input` is an `iai::in<InAxes...>(src)` binding.
  - `OutAxes...` and `InAxes...` must form an exact bijection (same rank and identical axis set, possibly permuted).
- **Direct form:**
  - `dst` is a mutable `std::mdspan` of positive rank.
  - `src` is a `std::mdspan` of the same rank and compatible extents.
  - Equivalent to `iai::md_copy(iai::out<0, ..., Rank - 1>(dst), iai::in<0, ..., Rank - 1>(src))`.

**Returns**

- `void`

The call executes eagerly and completes before returning.

### Contracts

- **Statically rejected:** `iai::inout`, 2-argument `iai::out(view, identity)`, broadcasting (omitted axes), rank or axis mismatches, read-only destinations, incompatible static extents, and unassignable element types.
- **Type conversions:** Destination elements must be assignable from `src`'s value type (identical types or explicit conversion via `static_cast`).
  Non-default-constructible element types are supported.
- **Supported layouts:** All standard layouts, all four [base tiled layouts](layout-tiled.md), [`layout_tiled_strided`](submdspan.md) views, and custom `std::mdspan` layouts.
- **Aliasing and runtime checks:** Dynamic extent mismatches and invalid partial overlap are asserted in Debug builds.
  Self-copy with identical mappings is a safe no-op.

### Execution paths

`iai::md_copy` selects between two internal paths without allocating temporary buffers or implicitly packing intermediate arrays:

- **Bulk transfer (`bulk_memcpy`):** Selected when `dst` and `src` share identical exhaustive, unique mappings, identical axis order, identical trivially-copyable value types, and `std::default_accessor`.
  Dispatches to `std::memcpy` (parallel chunked across OpenMP threads for transfers of at least 256 KiB), avoiding per-element index arithmetic.
- **Layout-aware conversion (`map_conversion`):** Delegates to [`iai::md_map`](#iaimd_map) for layout conversions (standard $\leftrightarrow$ tiled), retiling, transpositions and tensor permutations, cross-type conversions, non-trivially-copyable types, custom accessors, and `std::submdspan` (`layout_tiled_strided`) views.

### Example: packing and out-of-place transpose

Pack a row-major matrix into tiled storage with the direct overload, then compute an out-of-place transpose by permuting axes in the projected overload:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:md_copy"
```

See also [Axes and operand projections](axes-bindings.md) and [Tiled layouts](layout-tiled.md).
