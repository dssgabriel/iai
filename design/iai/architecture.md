# Iai Architecture: Model-to-Realization Mapping and Vocabulary

- **Status:** Living architecture specification
- **Authors:** Gabriel dos Santos
- **Conceptual model:** [Iai computational model](computational_model.md)
- **Implementation:** `include/layout_tiled/` and `include/iai/`

## Summary

Iai realizes the [computational model](computational_model.md) as two layered
header-only C++26 libraries over standard `std::mdspan`:

- **`layout_tiled`** owns the physical tiled storage mappings (`layout_rtr`,
  `layout_rtl`, `layout_ltr`, `layout_ltl`) and sliced tiled mappings
  (`layout_tiled_strided` via `std::submdspan`).
- **`iai`** owns the declarative multidimensional algorithms (`md_map`,
  `md_copy`, `md_reduce`, `stencil`), lazy operand bindings (`in`, `out`,
  `inout`), neighborhood descriptors, and experimental compile-time storage
  recommendations (`tuning`).

`std::mdspan` is the only public data abstraction. Storage classification,
execution plans, logical cache blocks, and tile-local views remain internal
implementation details; Iai does not expose a block-provider API, implicitly
pack data, allocate operand storage, or silently rearrange layouts.

## Model-to-realization map

| Model concept | Public header | Internal realization (`detail/`) | Public API reference |
| :--- | :--- | :--- | :--- |
| Packed physical tiled storage | `include/layout_tiled/layout_{rtr,rtl,ltr,ltl}.hpp` | `layout_tiled/detail/basic_tiled_mapping.hpp` | [Tiled layouts](../../docs/src/api/layout-tiled.md) |
| Piecewise-affine tiled slicing | `include/layout_tiled/layout_tiled_strided.hpp` | `submdspan_mapping` hidden friends | [Slicing tiled views](../../docs/src/api/submdspan.md) |
| Lazy operand bindings & projections | `include/iai/bindings.hpp` | `iai/detail/projected_view.hpp` | [Axes and bindings](../../docs/src/api/axes-bindings.md) |
| Pointwise & broadcast mapping | `include/iai/md_map.hpp` | `iai/detail/md_map.hpp` | [Pointwise mapping and copy](../../docs/src/api/md-map.md) |
| Layout-aware copy & transposition | `include/iai/md_copy.hpp` | `iai/detail/md_copy.hpp` | [Pointwise mapping and copy](../../docs/src/api/md-map.md#iaimd_copy) |
| Projected N-D reductions | `include/iai/md_reduce.hpp` | `iai/detail/native_tiled_reduce*.hpp`, `strided_tiled_reduce.hpp` | [Reductions](../../docs/src/api/md-reduce.md) |
| Jacobi stencils & neighborhoods | `include/iai/stencil.hpp`, `include/iai/neighborhood.hpp` | `iai/detail/stencil.hpp`, `stencil_microtile.hpp` | [Stencils and neighborhoods](../../docs/src/api/stencil.md) |
| Compile-time storage tuning *(exp.)* | `include/iai/tuning.hpp`, `include/iai/tuning/storage.hpp` | `iai/detail/native_tiled_reduce_policy.hpp` | [Storage tuning](../../docs/src/api/tuning.md) |

## Canonical vocabulary and normative language

The key words **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT**, and **MAY**
indicate normative design requirements.

Use **physical tile** for storage, **output block** and **K stage** (or
**cache block**) for traversal, and **output fragment** for the group of
accumulators or outputs computed together. State the axes and units whenever
giving a shape.

### Spaces and lowering

- **Multidimensional index space:** The semantic coordinate system in which an
  algorithm is expressed (logical axes and extents, free vs. reduction axes,
  operand projections and broadcasts, stencil offsets, and output coordinates).
  For GEMM, `(I, J, K)` is the complete index space, `(I, J)` is the output
  index space, and `K` is the reduction index space.
- **Physical tile space:** The coordinate grid of physical tiles defined by a
  `layout_tiled` mapping.
- **Linear storage space:** The 1-D address space consumed by hardware. An
  operand's `mdspan` mapping converts multidimensional coordinates into offsets
  in this space.
- **Execution partition:** A region of the multidimensional index space
  assigned to a loop nest, worker, logical cache block, physical tile, or
  output fragment. It never implies copied or newly owned storage.

```mermaid
flowchart TD
    Index["Multidimensional index space"] -->|"Inspect mdspan mappings"| Partition["Execution partitions and output fragments"]
    Partition -->|"Affine or native-tile address lowering"| Storage["Linear storage space"]
```

Documentation and comments SHOULD use *iteration space*, *output index space*,
*reduction index space*, *physical tile space*, and *linear storage space*, and
SHOULD avoid using *domain* for these concepts (reserving *domain* for
`std::execution` customization domains).

### Views, bindings, and operations

```text
Allocation
  `-- mdspan = data handle + extents + layout mapping + accessor
        `-- operand binding = mdspan + axis projection + role
              |
              +-- in:    read input
              +-- out:   write output (1-arg write-only, or 2-arg initialized from an identity)
              `-- inout: read existing output and write output

Bindings + operation semantics + opaque updater  -->  logical operation
Logical operation + storage mappings             -->  internal execution plan
```

- **Axis projection:** Maps a problem coordinate to an operand coordinate
  (e.g., for `C(i,j) = sum_k A(i,k) B(k,j)`, `A` projects onto `(I, K)`, `B`
  onto `(K, J)`, and `C` onto `(I, J)`). For stencils, the input projection is
  evaluated at each neighborhood-shifted output coordinate. Bindings record
  projections lazily without accessing elements; in executor code, *binding a
  tile* means obtaining a data handle and local mapping for one tile.
- **Opaque updater:** Callables are never parsed or algebraically rewritten.
  The planner cannot assume linearity, associativity, or commutativity. For
  reductions, the planner MAY choose contribution order (which can change
  floating-point rounding or order-sensitive results); for stencils, output
  traversal may vary, while neighborhood values retain declaration order. Only
  `md_copy` has explicit copy semantics authorizing bulk `std::memcpy`.
- **Three synchronous phases:** Synchronous execution separates **operation
  description** (bindings, semantics, updater), **preparation** (compile-time
  static layout/neighborhood recipes plus once-per-call dynamic geometry), and
  **execution** (consuming immutable metadata). Plans remain internal.

### Storage organization

- **Storage class:** One of `strided` (`std::layout_right`, `std::layout_left`,
  `std::layout_stride`), `tiled` (`layout_rtr`, `layout_rtl`, `layout_ltr`,
  `layout_ltl`), or `tiled_strided` (`layout_tiled_strided` from
  `std::submdspan`, supporting both tile-aligned fast paths and unaligned
  peel/body/remainder execution). `md_map` and `md_copy` additionally accept
  arbitrary custom `mdspan` layouts via a direct fallback. Record physical tile
  extents and both inner and outer orders independently:

```text
Operand storage
  `-- physical tile grid   outer order: which tile comes next in memory (outer tile step)
        `-- physical tile  fixed extents in operand elements
              `-- elements inner order: which element comes next in a tile (inner element stride)
```

- **Stride-one vs. minimum nonzero stride:** Always qualify by mapping level
  and units. For example, in `layout_rtl<2, 4, 1>` (first-axis-contiguous
  within tiles, last-axis-contiguous across tiles), the element stride-one axis
  is the first axis inside a tile, whereas stepping to the next tile along the
  last axis advances 8 elements. Broadcast axes have zero stride.
- **Input panel / native packed panel:** An *input panel* is the rectangular
  operand region read for a block or stage (possibly spanning multiple physical
  tiles). A *native packed panel* is an operand stored directly in the desired
  panel order without runtime packing; always name the operand, panel extent,
  and contiguous direction.

### Traversal, fragments, and work distribution

- **Execution plan:** Internal description of traversal, blocking,
  output-fragment shape, per-operand access recipes, and work distribution.
- **Traversal:** Processing order and optional blocking, independent of storage
  order:
  - *Unblocked traversal* processes lines without additional cache-region
    grouping.
  - *Blocked traversal* groups regions (recorded in logical elements) to
    exploit reuse.
  - *Automatic* vs. *explicit* describes plan-construction policy/provenance,
    not a separate execution layer.
- **Output block:** Output region owned by one work item for the full
  operation (grouping one or more output physical tiles in staged execution).
- **K stage:** Consecutive group of reduction tiles along the innermost
  selected reduction axis processed for an owned output block. Accumulators
  stay live across the stage and flush/reload in `C` at stage boundaries.
- **Cache block:** Traversal region grouped for cache reuse (qualify scope: in
  staged GEMM, the output block plus active K stage projects onto A, B, and C
  footprints).
- **Output fragment:** Group of output coordinates computed together with local
  state (one scalar output, a register-accumulator tile in `md_reduce`, or a
  small storage-tile-shaped batch in `stencil`). In `md_reduce`, the vector
  axis sets the lane direction and **K unroll** sets local K updates per loop
  iteration.
- **Per-operand access recipes:** Compile-time/prepared addressing logic for
  each operand (affine within tiles, boundary/fringe recipes across physical
  tile boundaries).
- **Work distribution:** Assignment of work units/chunks to workers on an
  **execution resource** (currently the calling thread or an OpenMP team; Iai
  has no public scheduler object yet, and **executor** names internal
  implementation functions):

| Policy | Assignment time | Balancing basis |
| :--- | :--- | :--- |
| `static` | Before execution | Count of work chunks |
| `weighted-static` | Before execution | Estimated useful work per chunk (count fallback on saturation) |
| `dynamic` | On demand | Fixed-size chunks claimed when a worker is ready |
| `guided` *(not implemented)* | On demand | Decreasing chunk sizes |

- **`chunk_by`:** Number of adjacent cache-block work units grouped into one
  scheduling chunk (preferred over legacy alias `grain`). OpenMP schedules
  whole groups rather than individual scalar outputs.

#### Loop hierarchy and worked example (`md_reduce` staged fragment executor)

```text
Execution plan
  |-- traversal: executor, block shape, stage depth, axis order, fragment shape
  |-- work distribution: assign output work items to workers
  `-- each output work item owns one output block for the full reduction
        `-- each K stage for that output block, in reduction order
              |-- project the stage into each input --> input panels
              |-- bind the physical tiles needed from those panels
              `-- each output physical tile owned by this block
                    `-- each output fragment inside the tile
                          |-- initialize or reload its accumulators
                          |-- update across the stage's K tiles and elements
                          `-- store this fragment's partial or final result
```

In contrast, the *complete* executor owns one output physical tile per work
item and finishes all K before storing, while the *reduction-blocked* executor
materializes partial `C` after each physical reduction tile.

Concrete shape separation from the staged GEMM pilot (`512×512×512` FP64):

```text
                         I     J     K
Logical problem        512   512   512   elements
Physical tile extent     4     8    64   elements per problem axis
Output block             4     4     -   output tiles -> 16 x 32 outputs
K stage depth            -     -     2   K tiles      -> 128 K elements
Stage working region     4     4     2   tiles        -> 16 x 32 x 128 (52 KiB)
Output fragment          4     8     -   output elements
K unroll                 -     -     2   local K element updates
```

Each stage projects to a `16×128` A panel (8 physical A tiles) and a `128×32` B
panel (8 physical B tiles), updating 16 physical C tiles (`4×8` fragment each)
across four K stages (`[0,128)`, `[128,256)`, `[256,384)`, `[384,512)`).

#### Concepts that are not architectural layers

- **Fragment geometry vs. access recipes (not peer "lowering" layers):** Terms
  such as `accessor` (general fallback semantics), `affine` (address
  regularity), `segmented` (boundary crossing), and `microtile` (output batch
  geometry) are orthogonal properties inside an execution plan, not mutually
  exclusive backend layers.
- **Helper outlining/inlining (not "kernel scope"):** Whether a stencil block
  function calls an outlined or inlined line helper affects code generation
  only; both traverse identical blocks and coordinates.

## Implementation invariants

Implementation work MUST preserve these invariants:

1. Public operands are `mdspan`s or lightweight typed bindings around them.
2. No public provider, block-view, or storage-policy abstraction is introduced.
3. No algorithm allocates, owns, or packs operand data.
4. Optimized paths specialize only on standard affine and explicitly recognized
   `layout_tiled` / `layout_tiled_strided` mappings (with direct fallback for
   general custom mappings in `md_map` and `md_copy`).
5. Mapping classification and local block/tile machinery remain internal.
6. The multidimensional index space is the semantic source of truth.
7. Each operand's `mdspan` mapping is the source of truth for linear storage.
8. Execution blocks and register fragments are distinct from storage tiles.
9. Algorithm semantics remain visible to scheduling and code generation.
10. Every optimized path has a correct general/reference counterpart.
11. Operand bindings are lazy descriptions and execution algorithms are eager
    terminal operations.
12. Logical accumulator lifetime is independent of whether partial state
    resides in registers or an exclusively owned output cache block.
13. Cache-block schedules derive reuse from operand projections and mappings
    rather than kernel names.
14. Native tiled execution combines physical spatial locality with
    schedule-derived temporal locality without hidden packing.
