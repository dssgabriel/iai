# `iai::md_map`

Include `<iai/md_map.hpp>` and link `iai::iai`. `iai::md_map` applies a pure,
value-returning callable independently at each output coordinate across
standard, tiled, strided, and custom `std::mdspan` operands.

```cpp
#include <iai/md_map.hpp>

enum : std::size_t { I, J };

iai::md_map(
  iai::out<I, J>(C),
  iai::in<I, J>(A),
  iai::in<J>(scale),
  iai::in<I>(bias),
  [](auto a, auto s, auto b) { return a * s + b; }
);
```

Each binding lists axes in its `mdspan` dimension order. Input bindings that
omit an output axis broadcast naturally along the omitted axes (`scale` along
`I`, `bias` along `J`). One eager call completes before returning.

## Bindings and updater

- `iai::in<Axes...>(view)` binds a read-only input (zero or more inputs are
  accepted).
- `iai::out<Axes...>(view)` binds a write-only output without an identity.
- `iai::inout<Axes...>(view)` binds a read-modify-write output whose current
  value is passed as the first argument to the callable.

The first argument is the sole output binding, followed by zero or more input
bindings and the callable last. Bindings are lazy and perform no element
accesses or allocation when constructed.

`iai::md_map` accepts only pure, value-returning callables:

- With `iai::out<Axes...>(view)`, the callable is invoked as `fn(in_values...)`
  and its return value is assigned to the output element.
- With `iai::inout<Axes...>(view)`, the callable is invoked as
  `fn(current_out, in_values...)` and its return value replaces the output
  element.

Two-argument `iai::out<Axes...>(view, identity)` and mutating `void`-returning
callables are statically rejected. For layout-aware copies, transpositions, and
retiling without a user callback, see [`iai::md_copy`](md-copy.md).

## Shape, storage, and aliasing contracts

Axis IDs are compile-time `std::size_t` values and must be unique within each
binding. Every axis referenced by an input binding must appear in the output
binding; unlike `iai::md_reduce`, axis IDs need not be dense from zero. Shared
axes must agree on logical extents (static mismatches are rejected at compile
time; dynamic mismatches are asserted in Debug builds).

All standard strided layouts (`std::layout_right`, `std::layout_left`,
`std::layout_stride`), native tiled layouts (`layout_rtr`, `layout_rtl`,
`layout_ltr`, `layout_ltl`), `layout_tiled_strided` (`std::submdspan` views of
tiled arrays), and arbitrary custom `std::mdspan` layouts are supported. Output
and input operands may mix different layouts, tile shapes, axis orders, value
types, and accessors. Output value types do not need to be
default-constructible.

Output storage must either be disjoint from every input or match an input with
identical data handle, mapping, and axis projection (exact pointwise in-place
update). Partial or permuted aliasing is undefined behavior and asserted in
Debug builds.

## Execution behavior

Iai inspects the operand mappings and axis projections internally and selects an
execution path without allocating temporary buffers or implicitly packing data:

- **Flat dense (`flat_dense`):** Streams linearly when all operands share
  identical exhaustive, unique mappings, identical axis projections, and
  `std::default_accessor`.
- **Affine strided (`affine_strided`):** Traverses globally strided operands
  with unit-stride output vectorization when no input is transposed relative to
  the output.
- **Tiled aligned (`tiled_aligned`):** Iterates physical tiles directly when the
  output is contiguous-tiled and every tiled input shares matching tile extents
  and phases (including `layout_tiled_strided` subdomains).
- **Blocked conversion (`blocked_conversion`):** Uses L1-resident macro-blocks
  aligned to `std::lcm` of output and input tile extents, splits blocks at
  physical tile boundaries to eliminate per-element divisions, and applies an
  in-register `4×4`/`2×2` micro-transpose on disjoint unary transposed
  conversions.
- **Direct fallback (`direct_fallback`):** Parallel coordinate traversal for
  custom or non-contiguous mappings.

Builds with OpenMP enabled parallelize independent output work. Output
coordinates have no prescribed visitation order, and the callable is treated as
opaque (never inspected or algebraically rewritten); it must be safe for
concurrent invocation.

See the [computational model](../design/iai/computational_model.md) and
[Iai architecture](../design/iai/architecture.md) for how `md_map` integrates
with bindings, mappings, and the rest of the algorithm set.
