# `iai::stencil`

Include `<iai/stencil.hpp>` and link `iai::iai`. A neighborhood describes affine
offsets in mdspan dimension order, independently of storage:

```cpp
enum Axes { I, J };
constexpr auto cross = iai::neighborhood<I, J>(iai::offsets<
    iai::offset<-1, 0>,
    iai::offset<0, -1>, iai::offset<0, 0>, iai::offset<0, 1>,
    iai::offset<1, 0>>);

iai::stencil<I, J>(output, input, cross, [](auto& update, auto points) {
  auto [north, west, center, east, south] = points;
  update = center + (north + west + east + south) / 4;
});
```

The callback's first parameter **must retain the reference** (`auto& update`).
It refers to a value-initialized output value, which is stored once after the
callback returns. The second parameter is an `std::array` of input values in
declaration order. Changing these values does not change input storage. A
callback can use structured binding, indexing, or a fixed-size loop. It returns
`void` and may only modify its output value. It must support concurrent calls
when compiling with OpenMP. The operation completes before returning.

Runtime offsets use a single list, with rank and point count still known at
compile time:

```cpp
auto cross = iai::neighborhood<I, J>({
    {-delta, 0}, {0, -delta}, {0, 0}, {0, delta}, {delta, 0}});
iai::stencil<I, J>(output, input, cross, updater);
```

Here `delta` has type `std::ptrdiff_t`. The typed `iai::offsets` form retains
more compile-time information for region specialization. `iai::md_stencil`
is an equivalent spelling with the same argument list and contracts.

Both operands have the same rank and logical extents. The nonempty neighborhood
has that rank, with unique axis IDs covering `[0, rank)`; axis order identifies
mdspan dimension order. The initial API has one input and one output, with no
broadcasts or independently projected operands. Input may be const and its
element type may differ from output. Output values must be default-constructible
and assignable through the output accessor. Unsupported types, layouts, static
extent mismatches, and incompatible native tile extents are rejected during
overload resolution.

Every output coordinate for which **all** requested input coordinates exist is
updated. All remaining output elements retain their old values. In particular,
an asymmetric footprint has asymmetric bounds; no arbitrary symmetric radius is
imposed. Empty affine shapes or neighborhoods wider than the object do no element
accesses. Duplicate offsets preserve duplicate values and their declaration order.
Offsets may reach across several physical tiles, including tiles of extent one.

Input and output storage must not overlap, including partial overlap. This gives
Jacobi semantics; an in-place call does not define an ordered Gauss-Seidel update.
Debug builds check dynamic extent mismatches and overlap for pointer handles.
The non-overlap precondition also applies to opaque handles that cannot be
checked. There is no boundary allocation, padding, wrapping, or clamping. Callers
own boundary initialization, allocations, and their lifetimes.

Supported mappings are the exact standard `layout_right`, `layout_left`, and
`layout_stride` mappings, and all four `layout_tiled` families. Standard and
native operands may be mixed. Two native operands must have the same physical
tile extents; they may have different inner or outer orders. Native mappings
retain their existing positive/divisible extent preconditions.

Affine storage uses logical cache blocks over the original strides, with short
global fringes. Native storage uses physical tile-aligned output partitions and
splits shifted accesses into regions with fixed source tiles. Inside each region
input/output origins are bound once and element loops use affine offsets. Static
neighborhoods specialize up to 64 region leaves; larger partitions and runtime
neighborhoods use a bounded-description runtime region traversal. Both paths
keep global tiled mapping and source-tile selection outside element loops.

Each worker owns disjoint output partitions in storage-preferred order. OpenMP
builds use a single `parallel for schedule(static)`; other builds execute the
same work serially. SIMD is authorized only for arithmetic values, ordinary
default accessors, and a shared unit-stride inner direction. Custom accessors
and opaque handles use their original `access` semantics. The fixed origin is
kept as an accessor index, so an accessor with a different `offset_policy` handle
is preserved without converting handles or forming a pointer before storage.

This combines reuse of neighboring rows/tiles within one application with
storage-local traversal. It does not fuse multiple time steps or allocate halo
buffers. Per-tile descriptor caching, more general operand projections, boundary
policies, time-step fusion, and scheduler/device integration can be added under
separate contracts. See the [implementation plan](iai-stencil-plan.md) for the
design sources and verification protocol.
