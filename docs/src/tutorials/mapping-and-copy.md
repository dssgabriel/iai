# Packing, transposing, and pointwise mapping

Because Iai never packs or copies arrays implicitly behind the scenes, transitioning between standard row-major buffers and tiled storage is explicit and transparent via `iai::md_copy`, while element-wise and broadcasted arithmetic uses `iai::md_map`.

## 1. Pack into tiled storage and transpose with `iai::md_copy`

Include `<iai/md_copy.hpp>`.
The direct overload `iai::md_copy(dst, src)` copies with identity axes `<0, 1, ..., Rank - 1>`—ideal for packing a row-major array into tiled storage (or unpacking back).
The projected overload permutes axes to perform an out-of-place transpose:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:md_copy"
```

Under the hood, `iai::md_copy` dispatches identical exhaustive mappings of trivially copyable types to `std::memcpy` (parallelized under OpenMP for large transfers) and routes layout conversions, retiling, and transposes through `iai::md_map`'s L1-blocked tile-aware conversion path.

## 2. Broadcasted affine transform with `iai::md_map`

Include `<iai/md_map.hpp>`.
Name the output axes on `iai::out<I, J>(out)` and omit axes on 1D inputs to broadcast them automatically—`scale` broadcasts across `I`, and `bias` broadcasts across `J`:

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:md_map"
```

Every `iai::md_map` callable must be pure and return the new output value (mutating `void` callbacks and 2-argument `iai::out(view, identity)` are rejected at compile time).

## 3. In-place read-modify-write with `iai::inout`

To update an existing view in place, bind it with `iai::inout<I, J>(field)`.
The callable receives the current element value as its first argument followed by any inputs, and its return value replaces the element:

```cpp
--8<-- "doc_examples.test.cpp:tutorial_inplace_map"
```

See the [Pointwise mapping and copy](../api/md-map.md) and [Axes and operand projections](../api/axes-bindings.md) API references for aliasing rules and execution paths.
