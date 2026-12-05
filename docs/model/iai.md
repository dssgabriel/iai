# Iai

Iai derives execution geometry from storage mappings and operation semantics.
The caller supplies the operand views and an updater. For projected reductions,
`in`, `out`, and `inout` associate logical axes with operand dimensions.
For stencil updates, the neighborhood describes the input offsets read for
each output coordinate.

- [Projected reductions](../md-reduce.md) accumulate contributions along
  selected axes over tiled operands.
- [Stencils](../stencil.md) execute neighborhoods over standard and tiled views.
- [Storage tuning](../tuning.md) recommends physical layouts for supported
  exact-shape reductions.

The [architecture](../../design/iai/architecture.md) describes how bindings,
mappings, and operation geometry determine traversal and lowering.
