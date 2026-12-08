# Tiled layouts

`layout_tiled` provides four rank-generic physical tiled layout policies for `std::mdspan`.
Each policy decomposes every logical coordinate into a tile coordinate and a tile-local coordinate and composes standard `std::layout_right` or `std::layout_left` orders at those two levels.

Include the header for the chosen policy and link `layout_tiled::layout_tiled` (or `iai::iai`, which links it transitively).

## Layout policies

```cpp
namespace layout_tiled {
template <std::size_t... TileExtents> class layout_rtr; // <layout_tiled/layout_rtr.hpp>
template <std::size_t... TileExtents> class layout_rtl; // <layout_tiled/layout_rtl.hpp>
template <std::size_t... TileExtents> class layout_ltr; // <layout_tiled/layout_ltr.hpp>
template <std::size_t... TileExtents> class layout_ltl; // <layout_tiled/layout_ltl.hpp>
}
```

`TileExtents...` is a nonempty pack of positive compile-time `std::size_t` tile sizes, one per logical dimension.
Every policy is a C++26 `mdspan` layout policy exposing `Layout::mapping<Extents>`.

| Policy | Header | Outer (tile) order | Inner (element) order | Fastest outer axis | Fastest inner axis | Linear fast axis (`has_linear_fast_dim()`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `layout_rtr<T...>` | `<layout_tiled/layout_rtr.hpp>` | `std::layout_right` | `std::layout_right` | `rank - 1` | `rank - 1` | Only when degenerate (`T[0..rank-2] == 1`) |
| `layout_rtl<T...>` | `<layout_tiled/layout_rtl.hpp>` | `std::layout_right` | `std::layout_left` | `rank - 1` | `0` | Always (`rank - 1`) |
| `layout_ltr<T...>` | `<layout_tiled/layout_ltr.hpp>` | `std::layout_left` | `std::layout_right` | `0` | `rank - 1` | Always (`0`) |
| `layout_ltl<T...>` | `<layout_tiled/layout_ltl.hpp>` | `std::layout_left` | `std::layout_left` | `0` | `0` | Only when degenerate (`T[1..rank-1] == 1`) |

All four policies alias the same underlying mapping implementation (`detail::basic_tiled_mapping`) parameterized by `OuterLayout` and `InnerLayout`.

## Creating tiled layouts and views

A tiled mapping describes the logical-to-physical correspondence without owning memory.
The caller owns the backing buffer and sizes it from `mapping.required_span_size()`.

### Static, dynamic, and mixed extents

- **All-static extents:** `std::extents<std::size_t, 64, 64>` allows default-constructing the mapping directly inside `std::mdspan`:
  ```cpp
  using View = std::mdspan<double, std::extents<std::size_t, 64, 64>, layout_tiled::layout_rtr<8, 8>>;
  std::vector<double> storage(View::mapping_type{}.required_span_size());
  View view(storage.data());
  ```
- **Dynamic extents:** construct the mapping from a `std::dextents` object (or pass the extents directly to `std::mdspan`), allocate `mapping.required_span_size()` elements, and bind the view.
- **Mixed static/dynamic extents:** `std::extents<std::size_t, 64, std::dynamic_extent>` fixes static dimensions at compile time while validating dynamic dimensions at runtime.
- **Arbitrary rank and non-power-of-two tiles:** `TileExtents...` supports any positive rank ($1\text{D}, 2\text{D}, 3\text{D}, 4\text{D}, \dots$) and arbitrary positive tile extents (for example `<6, 8>` or `<4, 4, 8>`); compile-time `divmod` lowering avoids runtime hardware division instructions.

### Mapping constructors and comparison

```cpp
// Member types on Layout::mapping<Extents>
using extents_type      = Extents;
using index_type        = typename extents_type::index_type;
using size_type         = typename extents_type::size_type;
using rank_type         = typename extents_type::rank_type;
using layout_type       = Layout;
using outer_layout_type = /* std::layout_right or std::layout_left */;
using inner_layout_type = /* std::layout_right or std::layout_left */;

struct tile_local_coords {
  std::array<index_type, extents_type::rank()> tile{};
  std::array<index_type, extents_type::rank()> local{};
};

// Constructors
constexpr mapping() noexcept = default;
constexpr explicit mapping(const extents_type& extents) noexcept;

template <class OtherExtents>
  requires std::constructible_from<extents_type, OtherExtents>
explicit(!std::convertible_to<OtherExtents, extents_type>)
constexpr mapping(const Layout::mapping<OtherExtents>& other) noexcept;

// Equality (same layout policy and rank, possibly different Extents types)
template <class OtherExtents>
  requires (extents_type::rank() == OtherExtents::rank())
friend constexpr auto operator==(const mapping& lhs, const Layout::mapping<OtherExtents>& rhs) noexcept -> bool;
```

- `mapping(const extents_type&)` stores `extents` and checks dynamic preconditions in Debug builds.
- Converting construction from `Layout::mapping<OtherExtents>` (for example, static-to-dynamic or dynamic-to-static extents) is implicit if and only if `OtherExtents` is implicitly convertible to `extents_type`.
- `operator==` returns `lhs.extents() == rhs.extents()`.

## Constraints and preconditions

Base tiled mappings enforce a **packed full-tile** contract: every logical extent must be an exact multiple of its tile extent, with zero inter-tile padding.

### Compile-time constraints (`static_assert` / `requires`)

| Constraint | Requirement |
| :--- | :--- |
| Extents specialization | `Extents` must be a `std::extents` specialization with `Extents::rank() > 0`. |
| Rank match | `Extents::rank() == sizeof...(TileExtents)`. |
| Positive tile extents | Every `TileExtents > 0`. |
| Tile volume representability | $\prod_d T_d$ must fit in `Extents::index_type`. |
| Static span representability | When `Extents::rank_dynamic() == 0`, $\prod_d E_d$ must fit in `Extents::index_type`. |
| Static divisibility | Every static extent (`static_extent(d) != std::dynamic_extent`) must satisfy `static_extent(d) % TileExtents[d] == 0` (zero is permitted for an empty mapping). |
| Index arguments | `operator()(idxs...)`, `tile_offset_outer`, `tile_offset_inner`, `tile_and_local_coords`, and `tile_grid_offset` require `sizeof...(idxs) == rank` with each argument convertible to `index_type` without narrowing issues. |

### Runtime preconditions (checked with `assert` in Debug builds)

| Operation | Precondition |
| :--- | :--- |
| `mapping(extents)` | Every dynamic extent is non-negative and divisible by `TileExtents[d]`; $\prod_d E_d$ fits in `index_type`. |
| `mapping(other)` | Every extent of `other` satisfies `std::in_range<index_type>`, divisibility holds, and the span fits in `index_type`. |
| `operator()(idxs...)` | Each index satisfies $0 \le i_d < \text{extents().extent}(d)$. |
| `stride(r)` | `is_strided()` is `true` and `r < rank()`. |
| `textent(r)`, `tstride(r)`, `ntiles_in_extent(r)` | `r < rank()`. |

To represent a sub-region whose extents are not multiples of `TileExtents` or whose origin lies partway through a tile, slice a base tiled view with `std::submdspan` to obtain a [`layout_tiled_strided`](submdspan.md) mapping.

## Mapping interface

### Standard `LayoutMapping` members

```cpp
constexpr auto extents() const noexcept -> const extents_type&;
```

- Returns the logical extents by `const extents_type&`.

```cpp
constexpr auto required_span_size() const noexcept -> index_type;
```

- Returns the exact product of all logical extents as `index_type` (`0` for an empty mapping).

```cpp
template <class... Indices>
constexpr auto operator()(Indices... indices) const noexcept -> index_type;
```

- Returns the linear element offset in $[0, \prod_d E_d)$ for the logical coordinate `(indices...)`.

```cpp
static constexpr auto is_always_unique() noexcept -> bool;
```

- Always returns `true` (base tiled mappings are injective).

```cpp
static constexpr auto is_unique() noexcept -> bool;
```

- Always returns `true`.

```cpp
static constexpr auto is_always_exhaustive() noexcept -> bool;
```

- Always returns `true` (packed full tiles leave no padding gaps).

```cpp
static constexpr auto is_exhaustive() noexcept -> bool;
```

- Always returns `true`.

```cpp
static constexpr auto is_always_strided() noexcept -> bool;
```

- Returns `true` when `is_strided()` holds for every valid extent instantiation of `Extents`.

```cpp
constexpr auto is_strided() const noexcept -> bool;
```

- Returns `true` when `mapping(i...) == sum_r i_r * stride(r)` holds across the entire domain—specifically, for any empty mapping, or when every dimension is either a unit tile ($T_d = 1$), a single tile ($E_d = T_d$), or boundary-continuous along a faster single-tile suffix (such as a rank-1 tiled mapping or a mixed-order layout whose slower dimensions each span one tile).

```cpp
constexpr auto stride(rank_type r) const noexcept -> index_type;
```

- Returns the constant global element stride along dimension `r` (`0` for an empty mapping). Requires `is_strided() && r < rank()`.

### Tile geometry and tile-grid queries

```cpp
static constexpr auto textents() noexcept -> std::array<index_type, rank>;
```

- Returns all compile-time tile extents $(T_0, \dots, T_{d-1})$ as an array of `index_type`.

```cpp
static constexpr auto textent(rank_type r) noexcept -> index_type;
```

- Returns the compile-time tile extent $T_r$ along dimension `r`. Requires `r < rank()`.

```cpp
static constexpr auto tstride(rank_type r) noexcept -> index_type;
```

- Returns the compile-time intra-tile element stride along dimension `r` under `inner_layout_type`. Requires `r < rank()`.

```cpp
static constexpr auto tile_size() noexcept -> index_type;
```

- Returns the compile-time tile volume $V = \prod_d T_d$.

```cpp
constexpr auto ntiles_in_extent(rank_type r) const noexcept -> index_type;
```

- Returns the number of physical tiles $n_r = E_r / T_r$ along dimension `r`. Requires `r < rank()`.

```cpp
constexpr auto tile_grid_extents() const noexcept -> std::array<index_type, rank>;
```

- Returns the tile-grid shape $(n_0, \dots, n_{d-1})$ across all dimensions, unrolled with compile-time tile extents.

```cpp
template <std::size_t Dim>
constexpr auto tile_grid_stride() const noexcept -> index_type;
```

- Returns the linear element stride between adjacent physical tiles along compile-time dimension `Dim` without runtime division. Requires `Dim < rank`.

```cpp
constexpr auto tile_grid_strides() const noexcept -> std::array<index_type, rank>;
```

- Returns the division-free linear element strides between adjacent physical tiles along every dimension.

```cpp
template <class... TileIndices>
constexpr auto tile_grid_offset(TileIndices... tile_idxs) const noexcept -> index_type;
```

- Returns the linear base offset $o(\mathbf{q}) = V \cdot G(\mathbf{q}; \mathbf{n})$ of tile $\mathbf{q}$ directly from tile coordinates, avoiding coordinate division.

### Coordinate decomposition and linearity traits

```cpp
template <class... Indices>
constexpr auto tile_offset_outer(Indices... indices) const noexcept -> index_type;
```

- Returns the outer tile origin $V \cdot G(\mathbf{q}; \mathbf{n})$ of the tile containing `(indices...)`.

```cpp
template <class... Indices>
constexpr auto tile_offset_inner(Indices... indices) const noexcept -> index_type;
```

- Returns the intra-tile offset $U(\mathbf{r}; \mathbf{t})$ of `(indices...)` within its tile. `tile_offset_outer(i...) + tile_offset_inner(i...) == operator()(i...)`.

```cpp
template <class... Indices>
constexpr auto tile_and_local_coords(Indices... indices) const noexcept -> tile_local_coords;
```

- Splits logical coordinates `(indices...)` into tile coordinates `.tile` ($\mathbf{q}$) and intra-tile coordinates `.local` ($\mathbf{r}$) using a single `divmod` per dimension.

```cpp
static constexpr auto fast_dim() noexcept -> rank_type;
```

- Returns the fastest axis of the outer tile grid (`rank - 1` for `layout_r*`, `0` for `layout_l*`).

```cpp
static constexpr auto has_linear_fast_dim() noexcept -> bool;
```

- Returns `true` when $T_{\text{fast}} \cdot \text{tstride}(\text{fast}) = V$, meaning outer and inner terms along `fast_dim()` collapse into a single linear stride with no discontinuity at tile boundaries (always `true` for `layout_rtl` and `layout_ltr`).

```cpp
template <std::size_t Dim>
static constexpr auto is_axis_boundary_continuous() noexcept -> bool;
```

- Returns `true` when crossing physical tile boundaries along compile-time dimension `Dim` introduces zero address discontinuity relative to `tstride(Dim)` for every valid extent instantiation.

```cpp
template <std::size_t Dim>
static constexpr auto is_axis_linear() noexcept -> bool;
```

- Returns `true` when compile-time dimension `Dim` has a single constant global stride across every valid instantiation of `Extents`.

```cpp
static constexpr auto linear_axes() noexcept -> std::array<bool, rank>;
```

- Returns the per-dimension compile-time array of `is_axis_linear<Dim>()` flags.

## How the mapping computes offsets

For logical coordinate $i_d$ and tile extent $T_d$, each dimension splits into tile coordinate $q_d = \lfloor i_d / T_d \rfloor$ and intra-tile coordinate $r_d = i_d \bmod T_d$.
The linear offset is:

$$
m(\mathbf{i}) = V \cdot G(\mathbf{q}; \mathbf{n}) + U(\mathbf{r}; \mathbf{t}),
$$

where $V = \prod_d T_d$, $G$ is the outer layout (`std::layout_right` or `std::layout_left`) over the tile grid $\mathbf{n} = (E_0 / T_0, \dots, E_{d-1} / T_{d-1})$, and $U$ is the inner layout over the tile shape $\mathbf{t}$.

## Example

Construct a dynamic 2D tiled view, inspect its tile geometry and linearity traits, and address a tile directly through `tile_grid_offset`:

```cpp
--8<-- "doc_examples.test.cpp:tiled_mapping_queries"
```

See also [Physical tiled storage](../model/tiled-layouts.md) for the mathematical model and [Slicing tiled views](submdspan.md) for `std::submdspan` and `layout_tiled_strided`.
