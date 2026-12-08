# `iai::stencil`

Include `<iai/stencil.hpp>` and link `iai::iai`. A neighborhood describes affine
offsets in mdspan dimension order, independently of storage:

```cpp
enum Axes { I, J };
constexpr auto cross = iai::cross<2, 1>;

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
Output coordinates have no prescribed visitation order. The updater is opaque
to Iai: planning does not change neighborhood argument order or rewrite the
callback's arithmetic. This differs from `md_reduce`, where plan-selected
contribution order can change floating-point results, so bitwise equality
between different plans is not guaranteed. No fixed-order compilation mode is
currently implemented.

Operands can also use the same lazy bindings as `md_reduce`:

```cpp
auto in_v  = iai::in<I, J>(input);
auto out_v = iai::out<I, J>(output); // or iai::out<I, J>(output, 0.0)
iai::stencil<I, J>(out_v, in_v, cross, updater);
// Axes may also be inferred: iai::stencil(out_v, in_v, cross, updater).
```

For a projected output, 1-argument `iai::out<I, J>(output)` value-initializes
each admitted result before the callback, while 2-argument
`iai::out<I, J>(output, identity)` initializes it from the supplied identity.
With `iai::inout<I,J>(output)`, the previous output at that coordinate
initializes the result instead. Excluded boundary elements remain untouched in
both cases. Creating a binding performs no element accesses, allocation, or
execution planning. The current stencil overloads require matching canonical
axis lists on both operands and the neighborhood; independently reordered axes
and broadcasting remain future work. The `stencil<points>` spelling and
`md_stencil` aliases also accept these projected operands.

Common patterns are available in `<iai/neighborhood.hpp>`, also included by
`<iai/stencil.hpp>`:

```cpp
constexpr auto cross = iai::cross<2, 2>; // 9 points: axial rays
constexpr auto star  = iai::star<2, 2>;  // 17 points: axial and diagonal rays
constexpr auto box   = iai::box<2, 2>;   // 25 points: the entire 5-by-5 square
```

All include the center and use lexicographic coordinate order. In two dimensions
`cross<2,1>` therefore yields north, west, center, east, south. Axes are the
canonical dense IDs `0..Rank-1`. Order is the radius in elements, defaults to
one, and may be zero for center only; it does not specify numerical accuracy
or weights. Invalid rank/coordinate/count ranges are rejected at compile time.
These descriptors preserve the full compile-time footprint through the existing
executor, for both ordinary and tiled storage.

For rank `R` and order `O`, cross has `1 + 2*R*O` points, star has
`1 + O*(3^R - 1)` points, and box has `(2*O + 1)^R` points. A star offset's
nonzero coordinates all have the same absolute value; a box also includes
off-ray points such as `(1,2)`. See the
[pattern definitions and diagrams](stencil-patterns.md#defining-point-sets).

Custom neighborhoods accept separate brace points, preserving their declaration
order and duplicates:

```cpp
constexpr auto points = iai::neighborhood<I, J>(
    {-1, 0}, {0, -1}, {0, 0}, {0, 1}, {1, 0});

iai::stencil<points>(output, input, updater);
```

The value-template spelling infers axes from the descriptor and preserves all
coordinates for static execution planning, including across outlined helpers.
It also accepts the common pattern shortcuts. `iai::md_stencil<points>` is an
equivalent spelling.

A plain `constexpr` descriptor passed as an ordinary argument does not make its
coordinates template arguments. The original call remains supported and accepts
runtime coordinates:

```cpp
std::ptrdiff_t delta = 2;
auto points = iai::neighborhood<I, J>(
    {-delta, 0}, {0, -delta}, {0, 0}, {0, delta}, {delta, 0});
iai::stencil<I, J>(output, input, points, updater);
```

Rank and point count are always known at compile time. Actual tuple-like points
can be mixed in the same declaration:

```cpp
constexpr auto diagonal = iai::neighborhood<I, J>(
    std::tuple{-1, -1}, std::array{0, 0}, std::pair{1, 1});
```

Each tuple-like point must have exactly the neighborhood rank. Its coordinate
types must be integral and their entire range representable in `std::ptrdiff_t`;
floating-point and wider integer types are rejected. Validate the range before
explicitly converting a wider type. Brace points follow C++ list-initialization
narrowing rules. Empty descriptions and invalid/repeated axes are rejected.

The legacy single nested list and typed `iai::offsets<iai::offset<...>, ...>`
forms remain supported. Typed offsets and common patterns retain static geometry
when passed as ordinary arguments. `iai::md_stencil` supports the same argument
lists and contracts as `iai::stencil`.

Both operands have the same rank and logical extents. The nonempty neighborhood
has that rank, with unique axis IDs covering `[0, rank)`; axis order identifies
mdspan dimension order. The API has one input and one output, with no
broadcasts or independently reordered projected operands. Input may be const and its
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
Debug builds check dynamic extent mismatches and overlap for ordinary default
accessors. Pointer handles alone do not establish an address range for a custom
accessor. The non-overlap precondition also applies to custom accessors and opaque
handles that cannot be checked. There is no boundary allocation, padding,
wrapping, or clamping. Callers own boundary initialization, allocations, and
their lifetimes.

Supported mappings are the exact standard `layout_right`, `layout_left`, and
`layout_stride` mappings, and all four `layout_tiled` families. Standard and
native operands may be mixed. Two native operands must have the same physical
tile extents; they may have different inner or outer orders. Native mappings
retain their existing positive/divisible extent preconditions.

## Automatic execution

Iai selects storage-aware work partitions and traversal; callers provide only
operands, the neighborhood and the updater. OpenMP-enabled builds distribute
independent output work, and eligible arithmetic/default-accessor paths use
contiguous SIMD traversal. Other valid calls preserve their accessor semantics
through a general path. The operation is one eager application and does not
allocate field scratch, convert layouts or fuse multiple time steps.

Iai's own preparation and execution perform no dynamic allocation: runtime
metadata and source caches use fixed-size local storage, while static recipes
use constexpr/static storage. User-provided element types, accessors and updaters,
and the OpenMP runtime, may allocate as part of their own implementation.

The experimental multidimensional microtile backend is controlled internally via
`iai::detail::stencil_microtile_policy<Rank>::enabled` (default `false`). It treats
eligible small physical tiles as complete output batches, using compile-time
source/lane recipes and portable compiler vectorization. Cache macroblocks group
these physical microtiles into independent work regions; traversal follows the
outer storage order, while lanes follow the inner order. It supports projected
and raw operands, retains safe fallbacks, and makes no instruction-width or
performance guarantee. See the
[balanced macroblock report](../benchmarks/reports/stencil/macroblock-balance-results.md)
for measured behavior, limitations, and validation status.

The shared model distinguishes **storage**, **operand bindings/projections** and
**operation semantics** from an **execution plan**. That plan chooses traversal,
blocking, output fragments and worker scheduling. Address regularity, fragment
geometry and helper inlining should not be treated as interchangeable backends.
Use stride-one or minimum nonzero stride with its operand/mapping level specified.
See the [canonical Iai vocabulary](../design/iai/architecture.md#canonical-vocabulary-and-normative-language).

See [execution internals](../design/iai/stencil/execution.md) for implementation
architecture, [design documentation](../design/README.md) for overall model notes,
and [benchmark reports](../benchmarks/reports/README.md) for empirical studies.
Multi-step execution in the
[API proposal](../design/iai/stencil/api-proposal.md) remains unimplemented.
