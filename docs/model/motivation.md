# Motivation

Tiling an array groups nearby multidimensional coordinates in physical storage.
That can improve locality for operations such as matrix products and stencil
updates. Traversal determines when the kernel uses those elements and how soon
it reuses them. An efficient schedule therefore depends on both the storage
mappings and the operation.

The standard `mdspan` proposal discusses physical tiling as a use case for
custom layouts. Iai provides those mappings and uses the geometry of the
operands to construct an execution plan. See the [computational
model](../../design/iai/computational_model.md) for the locality model and the
distinction between physical tiles, cache blocks, and register fragments.
[P0009R18](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2022/p0009r18.html#why-custom-memory-layouts)
