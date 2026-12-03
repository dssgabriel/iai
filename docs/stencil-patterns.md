# Stencil neighborhood shortcuts

Include `<iai/neighborhood.hpp>` or `<iai/stencil.hpp>`. These variable templates
construct compile-time neighborhood descriptors for [`iai::stencil`](stencil.md):

```cpp
constexpr auto cross = iai::cross<2, 2>; // 9 points: axial rays
constexpr auto star  = iai::star<2, 2>;  // 17 points: axial and diagonal rays
constexpr auto box   = iai::box<2, 2>;   // 25 points: the full 5-by-5 square

iai::stencil<I, J>(output, input, box, update);
```

All include the center. Rank must be positive. Order is the maximum coordinate
displacement in elements, defaults to one, and may be zero for center only. It
specifies geometry, not coefficients or finite-difference accuracy. Invalid
rank, coordinate or point-count ranges are rejected at compile time.

## Defining point sets

`C` is selected, `●` is selected and `·` is unselected. These diagrams define
the two-dimensional patterns:

```text
cross<2,1>: 5 points       star<2,1>: 9 points

       · ● ·                    ● ● ●
       ● C ●                    ● C ●
       · ● ·                    ● ● ●
```

Higher orders extend the cross and star rays. A box includes the entire region:

```text
cross<2,2>: 9 points     star<2,2>: 17 points     box<2,2>: 25 points

     · · ● · ·               ● · ● · ●              ● ● ● ● ●
     · · ● · ·               · ● ● ● ·              ● ● ● ● ●
     ● ● C ● ●               ● ● C ● ●              ● ● C ● ●
     · · ● · ·               · ● ● ● ·              ● ● ● ● ●
     · · ● · ·               ● · ● · ●              ● ● ● ● ●
```

An editable [draw.io schematic](diagrams/stencil-cross-star.drawio) shows the
same definitions.

For rank `R` and order `O`:

| Helper | Selected offsets | Number of points |
|---|---|---:|
| `cross<R,O>` | Center and signed distances `1..O` along each axis | `1 + 2*R*O` |
| `star<R,O>` | Center and `distance * direction`, with `distance` in `1..O` and every nonzero direction in `{-1,0,1}^R` | `1 + O*(3^R - 1)` |
| `box<R,O>` | Every offset in `[-O,O]^R` | `(2*O + 1)^R` |

Every nonzero coordinate of a star offset has the same absolute value. Thus
`(2,2)` is selected by `star<2,2>`, while `(1,2)` is selected only by the box.
Star and box coincide at order one. In three dimensions the star includes
face and body diagonals: `cross<3,8>` has 49 points, `star<3,8>` has 209, and
`box<3,8>` has 4913.

## Ordering and axes

Points use lexicographic coordinate order. `cross<2,1>` therefore reaches the
callback as north, west, center, east, south, matching the introductory stencil
example. Explicit custom neighborhoods retain their own declaration order and
duplicate entries.

Helpers use the canonical dense axis IDs `0..Rank-1`, matching an enum such as
`enum Axes { I, J, K };`. Their complete geometry remains visible to static
analysis for both ordinary and tiled operands; constructing a descriptor does
not allocate, copy field elements or select a storage layout.

When replacing a custom descriptor with a helper, check its point order and
any coefficient association in the callback. Equivalent point sets do not
necessarily have the same array-index ordering.
