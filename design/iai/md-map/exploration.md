# RFC 30: `md_map` and `md_copy` design exploration

- **Tracking issue:** [#30](https://github.com/dssgabriel/iai/issues/30)
- **Status:** Implemented in `<iai/md_map.hpp>` and `<iai/md_copy.hpp>` (see
  [Pointwise mapping and copy](../../../docs/src/api/md-map.md) and the
  [architecture](../architecture.md)). Retained below as the original design
  exploration and motivation note.

## Purpose

Apply an opaque operation independently at each output coordinate, using
projected and broadcast operands. Unlike `md_reduce`, no accumulator survives
between output coordinates. Unlike `stencil`, the operation does not request a
neighborhood of shifted input coordinates.

The motivation is the same [layout-aware execution principle](../computational_model.md):
coordinate access patterns and processing order with known operand mappings.
Copy is a useful efficiency baseline; layout conversion and broadcasted updates
are stronger demonstrations of the abstraction.

## Copy: two distinct problems

For identical, densely packed mappings and appropriate element/accessor
semantics, copying physical storage preserves logical coordinates. A tiled
array is still a contiguous allocation, so an efficient traversal can reduce to
a flat copy. Tiling alone offers no inherent advantage in this case. The
executor should avoid unnecessary multidimensional mapping calculations.

For different mappings, logical copy means
`destination(i,j,...) = source(i,j,...)`, not copying physical bytes unchanged.
Examples include row-major to tiled, tiled to column-major, and conversion
between different tile shapes. A raw `memcpy` generally gives the wrong logical
result for these conversions. A mapping-aware plan can select execution blocks
that balance contiguous source reads and destination writes, amortize address
calculations and expose vectorizable fragments. Transpose and retiling are
representative applications.

Kokkos makes a similar distinction between direct contiguous copies and
elementwise copies that can convert layouts and value types:
[Kokkos `deep_copy`](https://kokkos.org/kokkos-core-wiki/API/core/view/deep_copy.html).

```mermaid
flowchart LR
    Copy["Logical elementwise copy"] --> Same["Same storage order"]
    Copy --> Convert["Different storage order"]
    Same --> Stream["Stream contiguous regions"]
    Convert --> Traverse["Choose a layout-aware traversal"]
```

## Other candidate applications

| Candidate | Computation | What it demonstrates |
|---|---|---|
| Multidimensional scale/add | `C(i,j) = alpha*A(i,j) + beta*B(i,j)` | Several input streams, mixed mappings and efficient output traversal. |
| Broadcasted affine transformation | `C(i,j) = A(i,j)*scale(j) + bias(i)` | Projection-derived invariance and reuse across output coordinates. |
| Fused pointwise transformation | A caller combines several scalar operations in one updater. | One traversal without intermediate arrays; Iai need not inspect or rewrite the arithmetic. |

An illustrative broadcasted transformation is:

```cpp
enum Axes { I, J };

iai::md_map(
  iai::out<I, J>(C),
  iai::in<I, J>(A),
  iai::in<J>(scale),
  iai::in<I>(bias),
  [](auto a, auto s, auto b) { return a * s + b; }
);
```

The expression is independent of the chosen mappings. Identical compatible
mappings should admit streaming execution. Different mappings require a
compromise between operand access patterns. Broadcasts expose reusable values
through their projections without revealing the updater's arithmetic.

## Evaluation direction

Explore a progression from flat-copy efficiency to layout-aware movement and
then computation with broadcast reuse:

1. Logical copy between identical mappings: compare with contiguous copy and
   handwritten physical-order traversal.
2. Logical copy between different mappings: compare with naive logical loops
   and a conventional blocked conversion or transpose.
3. Broadcasted affine transformation: compare with straightforward and blocked
   loops, covering standard, tiled and mixed-layout operands.

Include unequal extents and incompatible tile shapes to avoid demonstrating
only a favorable symmetric case. Separate cache-resident and large streaming
working sets. Preserve identical logical work and validate outputs independently.

`memcpy` is a reference, not an absolute speed-of-light bound. For large
streaming cases, target sustainable memory bandwidth under equivalent thread
counts, placement, cache state and store policy. Include a multithreaded
contiguous-copy control for parallel Iai. Report useful bytes and distinguish
them from actual memory traffic, including write allocation where applicable.
Conversions can incur additional traffic; reaching flat-copy throughput is a
goal to investigate, not an assumed result. Follow a consistent
benchmarking protocol and reuse unchanged qualified measurements.

## Architectural constraints and open questions

- Keep bindings lazy, plans internal, storage caller-owned and updaters opaque.
- A general identity lambda does not authorize replacing element operations
  with byte copying. Guaranteed bulk-copy specialization would need explicit
  semantics, such as a copy tag or a separate `md_copy` convenience operation,
  plus compatible mappings, trivial copyability and accessor guarantees.
- Define overlap/aliasing requirements and output initialization before fixing
  the public callback convention. Independent output coordinates alone do not
  make arbitrary overlapping source/destination views safe.
- Mixed-layout performance may require fragment permutations or bounded local
  staging. Do not introduce implicit full-array packing or heap allocation.
- Treat locality-aware scheduling and target-specific vector instructions as
  separate responsibilities. A CPU experiment does not establish GPU portability.

The initial showcase should be layout conversion plus the broadcasted affine
transformation; plain copy provides the baseline efficiency check.
