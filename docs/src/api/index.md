# API Reference

`layout_tiled` defines physical storage mappings for `std::mdspan`, and `iai` uses operand layouts to plan the traversal of multidimensional algorithms.
Use this reference to look up their interfaces, contracts, and examples.

## `layout_tiled`

- [Tiled layouts](layout-tiled.md) describes the four layout policies, their shared mapping, and how to construct a tiled view.
- [Slicing tiled views](submdspan.md) describes `std::submdspan`, its mapping customization, and the `layout_tiled_strided` result.

## `iai`

- [Axes and operand projections](axes-bindings.md) introduces logical axes and the `in`, `out` (write-only or initialized), and `inout` binding factories.
- [Pointwise mapping and copy](md-map.md) covers `iai::md_map` (pure, value-returning element-wise and broadcasted operations) and `iai::md_copy` (bulk transfers, packing, retiling, transpositions, and type conversions).
- [Reductions (`iai::md_reduce`)](md-reduce.md) covers both overloads of `iai::md_reduce`.
- [Stencils and neighborhoods](stencil.md) covers stencil calls, custom neighborhoods, built-in pattern helpers, and boundary semantics.
- [Storage tuning (experimental)](tuning.md) covers experimental compile-time storage recommendations and the configuration tag for reductions.
