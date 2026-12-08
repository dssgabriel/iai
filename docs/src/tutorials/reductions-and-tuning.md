# Matrix multiplication and storage tuning

This tutorial shows how `iai::md_reduce` expresses matrix multiplication declaratively, how to combine `iai::md_copy` and `iai::md_reduce` in a complete caller-owned workflow, and how to compare multiple candidate tile layouts at compile time using experimental `iai::tuning`.

## 1. Declare a matrix product with `iai::md_reduce`

Include `<iai/md_reduce.hpp>`.
Bind the output dimensions to free axes `I, J`, bind the inputs to `(I, K)` and `(K, J)`, and reduce along `K` to compute

$$
C_{ij} = \sum_k A_{ik} B_{kj}.
$$

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:reduction"
```

On the $2 \times 2$ matrices `{{1, 2}, {3, 4}}` and `{{5, 6}, {7, 8}}`, this produces `{{19, 22}, {43, 50}}`.

## 2. End-to-end workflow: pack, multiply, unpack

In real applications, matrices often enter a routine in standard `std::layout_right` storage.
Because Iai keeps allocation and packing explicit, you allocate caller-owned tiled buffers sized from `mapping.required_span_size()`, pack with `iai::md_copy`, execute `iai::md_reduce<K>`, and unpack the result:

```cpp
--8<-- "doc_examples.test.cpp:tutorial_pack_gemm"
```

When an application performs many operations on the same arrays (such as iterative solvers or multi-layer contractions), keep the arrays persistently tiled between calls to amortize or eliminate packing completely.

## 3. Compare candidate layouts at compile time (`iai::tuning`, experimental)

!!! warning "Experimental API"
    `iai::tuning` is experimental and currently covers exact-shape `iai::md_reduce` workloads only.

Include `<iai/tuning.hpp>` to evaluate multiple `(tile_extents, layout_order)` candidates at compile time against the reduction scheduler's cost model before allocating memory:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:tuning"
```

Here `recommend_storage` compares three candidates for a $32 \times 32 \times 32$ `double` GEMM (`8×8×8 rtr`, `16×16×16 rtr`, and `16×16×16` mixed `rtr/rtr/rtl`).
`decltype(config)::layout_type<Operand>` and `extents_type<Operand>` yield the exact view types to allocate, and `tune::use<config>()` dispatches `iai::md_reduce` directly to the selected schedule.

See the [Reductions](../api/md-reduce.md) and [Storage tuning (experimental)](../api/tuning.md) API references for full contracts.
