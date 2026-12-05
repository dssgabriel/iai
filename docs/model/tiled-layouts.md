# Tiled layouts and `std::mdspan`

An `mdspan` mapping converts coordinates into a linear offset. A tiled mapping
splits each coordinate into its tile coordinate and its position within the tile.
Each of those coordinate sets has a separate order.

For example, in a 4 × 4 array with 2 × 2 tiles and right order at both levels,
the first four offsets hold `(0,0)`, `(0,1)`, `(1,0)`, and `(1,1)`.
Offset 4 starts the tile at `(0,2)`. Changing the element order changes
positions within a tile. Changing the tile order changes the order of the
four-element groups.

See [layout policies and mapping contracts](../layout-tiled.md) and the
[layout order tutorial](../tutorials.md#compare-layout-orders).
