# Slicing tiled views

Use `std::submdspan` to create a non-owning subview of any base tiled view or existing sliced tiled view.
Because a general slice can start partway through a tile, use a non-unit step, or have extents that do not divide the original tile extents, its inter-element address step can change at physical tile boundaries.
`layout_tiled::layout_tiled_strided` represents that piecewise-affine geometry directly while composing cleanly under repeated slicing.

## Requirements

Include `<mdspan>` (with a C++26 standard library providing `std::submdspan`, or Kokkos `mdspan`) and the header for the source layout.
`layout_tiled::layout_tiled_strided` is declared in `<layout_tiled/layout_tiled_strided.hpp>` (included automatically by the base tiled layout headers when `submdspan` is available).

## `std::submdspan` and `submdspan_mapping`

```cpp
namespace std {
template <class Element, class Extents, class Layout, class Accessor, class... Slices>
constexpr auto submdspan(const mdspan<Element, Extents, Layout, Accessor>& source,
                        Slices... slices);
}

// Found via ADL on base tiled mappings and layout_tiled_strided::mapping:
template <class... SliceSpecifiers>
friend constexpr auto submdspan_mapping(const mapping& source, SliceSpecifiers... slices);
```

### Supported slice specifiers

Supply one specifier per source dimension, in view dimension order:

- **Integer index** (`i`): fixes that coordinate and drops the dimension from the result rank.
- **`std::full_extent`**: keeps the entire dimension unchanged.
- **Range pair / tuple** (`std::pair{first, last}`): selects the half-open interval `[first, last)`.
- **Strided slice** (`std::strided_slice` / `std::extent_slice`): selects positions at a fixed step within a source interval.

All slices must satisfy the `mdspan` provider's bounds and non-negative stride preconditions.
`std::submdspan` adjusts the data handle by the returned `offset` and shares the source allocation without copying elements.

### Result layout selection

`submdspan_mapping` chooses the most specific result layout possible at compile time, in this order:

1. **All dimensions use `std::full_extent`** → preserves the **source layout** unchanged.
2. **Result is rank zero or statically empty** → `std::layout_right`.
3. **Result is statically guaranteed affine** → `std::layout_stride`.
   A retained dimension is statically affine if its resulting static extent is `1`, its compile-time slice stride is a multiple of $T_d$ (or $T_d = 1$), or it is a constant-stride fast axis of a mixed-order base layout (`0` for `layout_ltr`, `rank - 1` for `layout_rtl`, or rank-1).
4. **General tiled case** → `layout_tiled::layout_tiled_strided<KeptTileExtents...>`, where `KeptTileExtents...` are the original tile extents of the retained dimensions.

Because the exact result type depends on the slice specifiers, prefer `auto` when storing the returned view.

## `layout_tiled::layout_tiled_strided`

```cpp
namespace layout_tiled {
template <std::size_t... TileExtents>
class layout_tiled_strided {
public:
  template <class Extents>
  class mapping;
};
}
```

### Member types and constructors

```cpp
using extents_type = Extents;
using index_type   = typename extents_type::index_type;
using size_type    = typename extents_type::size_type;
using rank_type    = typename extents_type::rank_type;
using layout_type  = layout_tiled_strided<TileExtents...>;

// Default-constructed strided-tiled mapping (layout_rtr geometry for static extents)
constexpr mapping() noexcept;

// Converting constructor from another layout_tiled_strided with the same TileExtents...
template <class OtherExtents>
  requires std::constructible_from<extents_type, OtherExtents>
explicit(!std::convertible_to<OtherExtents, extents_type>)
constexpr mapping(const layout_tiled_strided<TileExtents...>::mapping<OtherExtents>& other) noexcept;

// Converting constructor from any base tiled mapping (rtr, rtl, ltr, ltl) with the same TileExtents...
template <class BaseTiledMapping>
  requires /* same rank, identical TileExtents..., constructible extents */
explicit(!std::convertible_to<typename BaseTiledMapping::extents_type, extents_type>)
constexpr mapping(const BaseTiledMapping& other) noexcept;

// Equality across mappings with the same TileExtents... and rank
template <class OtherExtents>
  requires (extents_type::rank() == OtherExtents::rank())
friend constexpr auto operator==(
  const mapping& lhs,
  const layout_tiled_strided<TileExtents...>::mapping<OtherExtents>& rhs
) noexcept -> bool;
```

The converting constructor from any base tiled mapping makes `layout_tiled_strided<TileExtents...>` a uniform type-erased view layout over all four base tiled orders and their slices when writing generic functions.

### Constraints and preconditions

- **Compile-time (`static_assert`):** `Extents` must be a `std::extents` specialization with `rank() > 0`, `rank() == sizeof...(TileExtents)`, every `TileExtents > 0`, tile volume representable in `index_type`, and (for all-static extents) product of static extents representable in `index_type`.
- **No divisibility constraint:** unlike base tiled layouts, `layout_tiled_strided` allows arbitrary extents that are not multiples of `TileExtents`.
- **Runtime (`assert` in Debug builds):** converted mappings must have `required_span_size()` representable in `index_type`; `stride(r)` requires `is_strided() && r < rank()`; dimension queries require `r < rank()`.

### Standard `LayoutMapping` queries

```cpp
constexpr auto extents() const noexcept -> const extents_type&;
```

- Returns the sliced logical extents by `const extents_type&`.

```cpp
constexpr auto required_span_size() const noexcept -> index_type;
```

- Returns the span from the adjusted data handle through the maximum reachable offset plus one (including any gaps skipped between tiles), or `0` if empty.

```cpp
template <class... SubIndices>
constexpr auto operator()(SubIndices... sub_idxs) const noexcept -> index_type;
```

- Returns the linear element offset relative to the slice's adjusted data handle.

```cpp
static constexpr auto is_always_unique() noexcept -> bool;
```

- Always returns `true` (sliced tiled mappings remain injective).

```cpp
static constexpr auto is_unique() noexcept -> bool;
```

- Always returns `true`.

```cpp
static constexpr auto is_always_exhaustive() noexcept -> bool;
```

- Returns `true` if and only if `Extents` is statically empty or every static extent equals `1`.

```cpp
constexpr auto is_exhaustive() const noexcept -> bool;
```

- Returns `true` when empty or when `required_span_size()` equals the product of all extents.

```cpp
static constexpr auto is_always_strided() noexcept -> bool;
```

- Returns `true` if and only if `Extents` is statically empty, every static extent equals `1`, or every `TileExtents == 1`.

```cpp
constexpr auto is_strided() const noexcept -> bool;
```

- Returns `true` when empty or when every dimension has `tile_jump(r) == 0`.

```cpp
constexpr auto stride(rank_type r) const noexcept -> index_type;
```

- Returns the constant global element stride along dimension `r` (`0` if empty). Requires `is_strided() && r < rank()`.

### Piecewise-affine and alignment queries

Each dimension $r$ with compile-time tile extent $T_r$ is parameterized by its initial intra-tile phase $\phi_r$ (`tile_offset`), intra-tile step $\sigma_r$ (`slice_stride`), extra tile-boundary jump $\Delta_r$ (`tile_jump`), and intra-tile element step $\delta_r$ (`elem_step`), contributing:

$$
m_r(u) = \left\lfloor \frac{\phi_r + u\,\sigma_r}{T_r} \right\rfloor \Delta_r + u\,\delta_r.
$$

```cpp
static constexpr auto textents() noexcept -> std::array<index_type, rank>;
```

- Returns all compile-time physical tile extents $(T_0, \dots, T_{d-1})$ of the retained dimensions.

```cpp
static constexpr auto textent(rank_type r) noexcept -> index_type;
```

- Returns the compile-time physical tile extent $T_r$ along dimension `r`. Requires `r < rank()`.

```cpp
constexpr auto tile_offset(rank_type r) const noexcept -> index_type;
```

- Returns the starting phase $\phi_r$ within the first physical tile along dimension `r` ($0 \le \phi_r < T_r$, or `0` when strided).

```cpp
constexpr auto slice_stride(rank_type r) const noexcept -> index_type;
```

- Returns the canonicalized intra-tile step $\sigma_r$ along dimension `r` ($1 \le \sigma_r < T_r$, or `1` when strided).

```cpp
constexpr auto tile_jump(rank_type r) const noexcept -> index_type;
```

- Returns the extra linear offset $\Delta_r$ added on each tile-boundary crossing along dimension `r` (`0` when the dimension is globally affine).

```cpp
constexpr auto elem_step(rank_type r) const noexcept -> index_type;
```

- Returns the linear element step $\delta_r$ between adjacent elements within a tile along dimension `r` (equals `stride(r)` when `is_dim_strided(r)` is `true`).

```cpp
constexpr auto tile_stride(rank_type r) const noexcept -> index_type;
```

- Returns the division-free inter-tile stride `tile_jump(r) + T_r * elem_step(r)` between adjacent full tiles along dimension `r` (`0` when empty).

```cpp
constexpr auto tile_grid_strides() const noexcept -> std::array<index_type, rank>;
```

- Returns `tile_stride(r)` across all dimensions.

```cpp
constexpr auto is_dim_strided(rank_type r) const noexcept -> bool;
```

- Returns `true` when dimension `r` is purely affine (`tile_jump(r) == 0`, or empty).

```cpp
constexpr auto is_dim_contiguous_tiled(rank_type r) const noexcept -> bool;
```

- Returns `true` when dimension `r` steps contiguously through tiles (`slice_stride(r) == 1`), enabling peel / aligned-body / remainder decomposition in `iai`.

```cpp
constexpr auto is_dim_tile_aligned(rank_type r) const noexcept -> bool;
```

- Returns `true` when dimension `r` has zero phase (`tile_offset(r) == 0`), unit slice stride (`slice_stride(r) == 1`), and an extent divisible by `textent(r)` (or when empty).

```cpp
constexpr auto is_contiguous_tiled() const noexcept -> bool;
```

- Returns `true` when every dimension satisfies `is_dim_contiguous_tiled(r)` (or when empty).

```cpp
constexpr auto is_tile_aligned() const noexcept -> bool;
```

- Returns `true` when every dimension satisfies `is_dim_tile_aligned(r)` (or when empty), enabling full-tile native execution without peel or remainder loops.

## Example

<figure class="iai-figure" markdown="1">
![Cross-boundary std::submdspan slice producing piecewise-affine layout_tiled_strided](../diagrams/submdspan-slice-light.svg){ .iai-img-light }
![Cross-boundary std::submdspan slice producing piecewise-affine layout_tiled_strided](../diagrams/submdspan-slice-dark.svg){ .iai-img-dark }
<figcaption>How a cross-boundary slice over <code>layout_rtr&lt;2, 3&gt;</code> steps across a physical tile boundary with non-uniform jumps (<code>+1, +4, +1</code>), captured by <code>layout_tiled_strided</code>.</figcaption>
</figure>

Keep rows 1 through 3 of a $4 \times 4$ tiled matrix with $2 \times 2$ tiles.
The result uses `layout_tiled_strided<2, 2>`: row offsets at column zero are `0`, `6`, and `8` relative to the slice's adjusted handle, and writing `rows[1, 2]` modifies `matrix[2, 2]`:

```cpp
--8<-- "doc_examples.test.cpp:submdspan"
```

Include `<utility>` for `std::pair`.
All `iai` algorithms (`md_map`, `md_copy`, `md_reduce`, and `stencil`) accept `layout_tiled_strided` views directly—see [Physical tiled storage](../model/tiled-layouts.md) for the geometric model.
