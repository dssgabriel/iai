# Tutorials and examples

## Compare layout orders

Start with the [tiled view in Quick start](quick-start.md). For each policy,
inspect two offsets within the first tile and two at neighboring tile origins.

```cpp
--8<-- "doc_examples.test.cpp:layout_orders"
```

| Layout with 2 × 2 tiles | `(0,1)` | `(1,0)` | `(0,2)` | `(2,0)` |
| --- | ---: | ---: | ---: | ---: |
| `layout_rtr` | 1 | 2 | 4 | 8 |
| `layout_rtl` | 2 | 1 | 4 | 8 |
| `layout_ltr` | 1 | 2 | 8 | 4 |
| `layout_ltl` | 2 | 1 | 8 | 4 |

The first pair of offsets shows the element order within a tile. The second
pair shows which neighboring tile is stored first.

## Multiply two matrices

Include `<iai/md_reduce.hpp>`. Bind the matrix dimensions to axes `I`, `J`,
and `K`. Each result at `(I, J)` starts at zero and receives one product
for each position along `K`.

$$
C_{ij} = \sum_k A_{ik} B_{kj}.
$$

```cpp
--8<-- "doc_examples.test.cpp:reduction"
```

The test multiplies the matrices with rows `{1, 2}`, `{3, 4}` and
`{5, 6}`, `{7, 8}`. The resulting rows are `{19, 22}` and `{43, 50}`.
See [reduction contracts](md-reduce.md) for shape and storage requirements.

## Apply a five-point stencil

Include `<iai/stencil.hpp>`. Use the same `I` and `J` axes, and pass distinct
input and output grids. The cross gives the updater the center and its four
axial neighbors.

```cpp
--8<-- "doc_examples.test.cpp:stencil"
```

With every input set to 2, the four interior outputs become 10. The boundary
keeps its initial value because the cross would extend outside the input
there. See [stencil execution](stencil.md) for boundary and aliasing contracts.
