# Stencils and neighborhoods

A neighborhood specifies the input offsets read for each output coordinate.
Pass a built-in or custom neighborhood to `iai::stencil` to update the coordinates where every requested input is in bounds.

## Interface

### `iai::stencil`

Include `<iai/stencil.hpp>` and link `iai::iai`.

```cpp
namespace iai {
template <class Output, class Input, class Points, class Updater>
void stencil(Output output, Input input, const Points& points, Updater&& updater);

template <auto Points, class Output, class Input, class Updater>
void stencil(Output output, Input input, Updater&& updater);
}
```

**Arguments**

- `output` is the write-only [operand binding](axes-bindings.md) `iai::out<Axes...>(view)`.
  The output value type does not need to be default-constructible.
- `input` is the input binding `iai::in<Axes...>(view)` over the same axes and equal logical extents as `output`.
  The input element type may be `const` or differ from the output element type.
  Both bindings and the neighborhood must share the same axis order (`Axes...` covering `[0, rank)`).
- `points` or `Points` is a neighborhood descriptor of the same rank as the views, with a nonzero, compile-time point count.
  Passing a `constexpr` descriptor as the non-type template argument `Points` keeps its exact offsets available at compile time.
- `updater` is a pure, value-returning callable forwarded as `Updater&&`.
  Iai calls `updater(neighbors)` with a `std::array<InputView::value_type, point_count>` in descriptor order.
  The returned value must be assignable to `OutputView::reference`.
  The updater may read immutable parameters. Access to the destination's backing storage is reserved for the executor's assignment.
  The updater must support concurrent calls under OpenMP.

**Returns**

- `void`

The call applies one stencil eagerly and assigns each admitted output element directly from the value returned by `updater`.
All updates are complete when the stencil call returns.
Broadcasts and independently reordered operands are unsupported.

Supported mappings are the standard `std::layout_right`, `std::layout_left`, and `std::layout_stride` mappings, the four [base tiled layouts](layout-tiled.md), and [`layout_tiled_strided`](submdspan.md) views produced by `std::submdspan` (both tile-aligned and unaligned).
Standard and tiled operands may be mixed.
If both are base tiled, their tile extents must match.
Input and output storage must be disjoint, including partial overlap.
Debug builds check dynamic extent mismatches and overlap when the accessor and handle permit it.
The preconditions also apply to custom accessors.

To update an existing destination using both its current values and a stencil result, compute the stencil into a disjoint temporary, then combine the two with [`md_map`](md-map.md) over the admitted interior.

#### Host cache budgets

Set these environment variables before launching the program to tune automatic stencil work blocks.

- `IAI_PLC_BUDGET` sets the private-cache budget per thread.
- `IAI_SLC_BUDGET` sets the shared-cache budget for the team. Iai divides it by the number of threads used for planning.

Both settings apply to affine, tiled, and microtile planners. When both are set, Iai uses the smaller per-thread budget.
Each value is a positive integer in bytes, optionally followed by `B`, `KiB`, `MiB`, or `GiB`.
For example, launch an executable with `IAI_PLC_BUDGET=16KiB IAI_SLC_BUDGET=1MiB ./my_program`.
Iai reads both variables on the first automatic plan. If neither value is valid, Iai uses a `1MiB` budget per work block.

The budgets are targets for the estimated input footprint, including the halo, plus the output footprint of a work block.
The smallest executable block can exceed its budget. The flat center-only executor and tiled subviews that use fixed tile-by-tile traversal don't use these budgets.

### `iai::neighborhood`

Include `<iai/neighborhood.hpp>` or `<iai/stencil.hpp>`.

```cpp
namespace iai {
template <std::size_t... Axes, class... Offsets>
constexpr auto neighborhood(detail::offset_list<Offsets...> offsets) noexcept;

template <std::size_t... Axes, std::size_t Count>
constexpr auto neighborhood(const std::ptrdiff_t (&points)[Count][sizeof...(Axes)]) noexcept;

template <std::size_t... Axes, std::size_t... Dimensions>
constexpr auto neighborhood(const std::ptrdiff_t (&... points)[Dimensions]) noexcept;

template <std::size_t... Axes, class... Points>
constexpr auto neighborhood(const Points&... points);
}
```

**Arguments**

- `Axes...` is a pack of distinct `std::size_t` IDs covering `[0, rank)`.
  Their order gives the coordinate order of each offset.
- `offsets` is a typed list written `iai::offsets<iai::offset<Coordinates...>, ...>`.
  Each offset has one compile-time `std::ptrdiff_t` coordinate per axis.
- `points` can be a `std::ptrdiff_t[Count][rank]` array or a nested brace list, passed by const reference.
- `points...` can be separate brace points, each accepted as a const reference to a `std::ptrdiff_t[rank]` array.
  The tuple-like overload accepts points by const reference, with `rank` integral coordinates whose types' full ranges fit in `std::ptrdiff_t`.
- `Count` is the number of points in the array form.
  The other overloads deduce the point count from their packs.
  Each form requires at least one point.

**Returns**

- A neighborhood descriptor with compile-time rank and point count.
  The typed list keeps its offsets in the type.
  The array, brace, and tuple-like forms can carry runtime offsets.

A custom descriptor describes signed shifts in the view's coordinate system.
It preserves point order and duplicates and does not access elements.
Brace forms follow list-initialization narrowing rules.
Pass a `constexpr` custom descriptor as `stencil<points>` to retain its exact offsets in the call's type.

### Built-in pattern helpers: `iai::cross`, `iai::star`, and `iai::box`

For common symmetric stencils, `<iai/neighborhood.hpp>` (also included by `<iai/stencil.hpp>`) provides three shortcut variable templates that construct `constexpr` neighborhood descriptors directly:

```cpp
constexpr auto cross = iai::cross<Rank, Order>;
constexpr auto star = iai::star<Rank, Order>;
constexpr auto box = iai::box<Rank, Order>;
```

**Arguments**

- `Rank` is a positive compile-time `std::size_t` giving the number of axes.
- `Order` is an optional compile-time `std::size_t` giving the maximum coordinate displacement in elements.
  It defaults to one.
  Zero selects only the center.

**Result**

- A `constexpr` neighborhood descriptor whose axes are `0..Rank-1` and whose signed offsets are known at compile time.

The [pattern](#defining-point-sets) specifies which neighbors to read and the order in which the updater receives them.
Constructing it performs no element accesses.

## What the call computes

For an output coordinate, the stencil reads the input at that coordinate plus each offset.
An output is updated only if every neighbor lies inside the input.
Other output elements retain their old values.
An asymmetric neighborhood can therefore leave different boundaries on opposite sides.
An empty admitted interior performs no element access.

Each application reads a separate input field (Jacobi semantics).
The caller owns boundary initialization and storage.
Iai selects storage-aware partitions and traversal.
The order of output visits is unspecified, while the updater always receives neighbors in descriptor order.
See [stencil execution internals](../../../design/iai/stencil/execution.md) for scheduling.

### Defining point sets

Built-in patterns include the center and enumerate offsets in lexicographic order.
`Rank` must be positive.
`Order` is the maximum offset in elements, defaults to one, and can be zero for the center alone.

| Pattern | Offsets | Count |
| --- | --- | --- |
| `cross<R, O>` | Center and axial rays of length `O` | `1 + 2*R*O` |
| `star<R, O>` | Center and axial and diagonal rays of length `O` | `1 + O*(3^R - 1)` |
| `box<R, O>` | Every point in `[-O, O]^R` | `(2*O + 1)^R` |

Every nonzero coordinate in a star offset has the same magnitude.
For example, `star<2, 2>` includes `(2, 2)`, and `box<2, 2>` also includes `(1, 2)`.

<figure class="iai-figure" markdown="1">
![2D built-in stencil patterns: cross, star, and box for order 1 and order 2](../diagrams/stencil-patterns-light.svg){ .iai-img-light }
![2D built-in stencil patterns: cross, star, and box for order 1 and order 2](../diagrams/stencil-patterns-dark.svg){ .iai-img-dark }
<figcaption>Comparison of 2D <code>cross</code>, <code>star</code>, and <code>box</code> neighborhoods at order 1 (top) and order 2 (bottom). At order 2, <code>star&lt;2, 2&gt;</code> includes axial and diagonal rays only (17 points), whereas <code>box&lt;2, 2&gt;</code> fills the entire 5 × 5 square (25 points).</figcaption>
</figure>

## Example

A `cross<2, 1>` yields north, west, center, east, and south in that order.
Add the five values at each admitted location.

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:stencil"
```
