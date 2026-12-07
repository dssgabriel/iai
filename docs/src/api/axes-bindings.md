# Axes and operand projections

Logical axes identify the coordinates of an operation independently of the dimensions of any one view.
Use `in`, `out`, and `inout` to associate view dimensions with those axes and specify which views supply inputs or how results are initialized.

## Interface

Include `<iai/bindings.hpp>` and link `iai::iai`.
Each factory takes a `std::mdspan` by value.
For all three, `Axes...` is a nonempty pack of distinct `std::size_t` axis IDs, one per view dimension in dimension order.

### `iai::in`

```cpp
namespace iai {
template <std::size_t... Axes, class View>
[[nodiscard]] constexpr auto in(View view) -> projected_input_view<View, Axes...>;
}
```

**Arguments**

- `Axes...` is the input's axis projection.
- `view` is a `std::mdspan`.
  Its element type may be const.

**Returns**

- `projected_input_view<View, Axes...>`

Creates a lazy binding from which an algorithm reads input contributions.

### `iai::out`

```cpp
namespace iai {
// Write-only output without an identity (for md_map, md_copy, and stencil)
template <std::size_t... Axes, class View>
[[nodiscard]] constexpr auto out(View view)
  -> projected_output_view<View, detail::no_identity_t, Axes...>;

// Initialized output with an explicit identity (for md_reduce and stencil)
template <std::size_t... Axes, class View, class Identity>
[[nodiscard]] constexpr auto out(View view, Identity&& identity)
  -> projected_output_view<View, std::decay_t<Identity>, Axes...>;
}
```

**Arguments**

- `Axes...` is the output's axis projection.
- `view` is a writable `std::mdspan`.
  Its reference type must accept assignment from `View::value_type`.
- `identity` (2-argument overload) is forwarded as `Identity&&` and must be usable to construct `View::value_type`.

**Returns**

- 1-argument `out`: `projected_output_view<View, detail::no_identity_t, Axes...>` (`has_identity == false`).
  Used by overwrite-only algorithms ([`iai::md_map`](md-map.md#iaimd_map) and [`iai::md_copy`](md-map.md#iaimd_copy), where each output element is assigned directly without requiring default construction) and by [`iai::stencil`](stencil.md) (which value-initializes each admitted output before invoking the updater).
- 2-argument `out`: `projected_output_view<View, std::decay_t<Identity>, Axes...>` (`has_identity == true`).
  Stores the decayed identity by value and initializes each result from it in [`iai::md_reduce`](md-reduce.md) and [`iai::stencil`](stencil.md).

### `iai::inout`

```cpp
namespace iai {
template <std::size_t... Axes, class View>
[[nodiscard]] constexpr auto inout(View view) -> projected_inout_view<View, Axes...>;
}
```

**Arguments**

- `Axes...` is the output's axis projection.
- `view` is a writable `std::mdspan`.
  Its value type must be copy constructible and assignable through the view's reference type.

**Returns**

- `projected_inout_view<View, Axes...>`

Creates a lazy output binding.
The algorithm initializes each result from the corresponding value already in the output view.

All three bindings expose the stored view by const reference through `view()`.
A 2-argument `out` binding (`has_identity == true`) also exposes its stored identity by const reference through `identity()`.
Element accesses occur when the consuming algorithm runs.

## Why name the axes?

Axes label the logical index space of the operation.
For a matrix product, `I` labels output rows, `J` labels output columns, and `K` labels the dimension reduced over.
An unscoped enum conveniently gives those names the consecutive values 0, 1, and 2, and its values can be passed directly as `std::size_t` template arguments.
Named `constexpr std::size_t` constants work as well.

```cpp
--8<-- "doc_examples.test.cpp:axes"
```

A projection associates each view dimension with one operation axis.
For example, `in<I, K>(a)` reads `a[i, k]`, while `in<K, J>(b)` reads `b[k, j]`.
An axis absent from one operand leaves that operand's coordinate unchanged when the operation advances along that axis.
Algorithms impose their own requirements on the combined axis set and supported mappings.

<figure class="iai-figure" markdown="1">
![GEMM axis projections mapping (I, J, K) onto tiled operands A, B, and C](../diagrams/axis-projections-light.svg){ .iai-img-light }
![GEMM axis projections mapping (I, J, K) onto tiled operands A, B, and C](../diagrams/axis-projections-dark.svg){ .iai-img-dark }
<figcaption>How <code>out&lt;I, J&gt;(C, 0)</code>, <code>in&lt;I, K&gt;(A)</code>, and <code>in&lt;K, J&gt;(B)</code> project a 3D reduction index space onto three 2D operands.</figcaption>
</figure>

## Example

Declare the three operands of a matrix product without accessing their elements.
`c` starts each result at zero when the operation runs.
To accumulate into an existing `c`, bind it with `iai::inout<I, J>(c)`.

```cpp
--8<-- "doc_examples.test.cpp:bindings"
```

See [Pointwise mapping and copy](md-map.md), [Reductions](md-reduce.md), and [Stencils and neighborhoods](stencil.md) for the axis and binding requirements of each algorithm.
