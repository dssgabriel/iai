# Iai Computational Model

This document sets out the conceptual and execution model behind Iai: why data
locality and computation must be co-designed, how Iai separates logical
semantics from physical storage while combining them at preparation time, and
how synchronous host execution distributes work.

For the concrete C++ realization of these concepts and Iai's canonical
component vocabulary, see [Iai architecture](architecture.md).

## 1. Central principle: layout-aware execution

**Performance depends on coordinating an algorithm's memory access pattern and
processing order with the physical organization of its operands.**

High performance requires spatial and temporal locality to be designed
together:

- An operand's **storage mapping** determines which logical elements are
  colocated in pages, cache lines, and physical tiles, and which coordinate
  directions admit unit-stride access.
- The **operation** determines which elements are needed together (e.g., paired
  reduction slices or shifted stencil neighbors).
- The **execution plan** determines how accesses are grouped, vectorized, and
  ordered, and which values are reused before eviction.

Neither storage nor loop transformation suffices on its own:

- **Cache/loop blocking alone** shortens reuse distances and bounds working
  sets, but does not change which values share cache lines or make shifted/strided
  loads contiguous.
- **Physical tiling alone** controls colocation and contiguity, but naive
  logical loops over tiled storage fail to exploit that organization and may
  repeatedly evict live tiles or generate scalar gather/scatter code.
- **Standard layouts** (`layout_right`, `layout_left`, `layout_stride`) can
  also be well suited to an operation; the principle is *coordination*, not a
  blanket claim that physical tiling always beats standard layouts.

Unlike optimized BLAS libraries that reconcile layout mismatches via implicit
runtime packing into temporary panels, Iai **does not pack or allocate operand
storage implicitly**. Instead, native tiled mappings (`layout_tiled`) express
ahead-of-time physical organization, Iai derives cache-block, physical-tile,
and register-fragment traversals that exploit whatever mappings the caller
supplies, and explicit caller-invoked layout conversions, retiling, and
transpositions are expressed directly through `md_copy` (or `md_map`) over
caller-owned storage.

## 2. Bridging storage and computation

Manually matching loop blocking to physical tiling is verbose and error-prone.
Stencils make the difficulty explicit: advancing a neighbor coordinate across a
physical tile boundary changes its address progression, and traversing outputs
contiguously does not automatically make every shifted input contiguous.

Iai bridges storage and computation by keeping three descriptions separate and
composing them during execution preparation:

```mermaid
flowchart TD
    Semantics["Index space, operation semantics, and updater"] --> Prepare
    Bindings["Operand bindings and axis projections"] --> Prepare
    Mapping["Strided or tiled storage mappings"] --> Prepare
    Prepare["Prepare traversal, address recipes, and work distribution"] --> Execute
    Execute["Execute over caller-owned storage"]
```

1. **Multidimensional index space & operation semantics** describe *what* is
   computed: named logical axes, free vs. reduction axes (`md_reduce`),
   neighborhood shifts (`stencil`), pure value-returning pointwise and
   broadcast transformations (`md_map`), or bijective layout-aware copies,
   retiling, and transpositions (`md_copy`), together with an opaque
   caller-supplied updater where applicable.
2. **Storage mappings** (`std::mdspan` layouts) describe *where* operand
   coordinates reside in the linear storage space (`strided`, natively `tiled`,
   or strided tiled views produced by `std::submdspan`).
3. **Operand bindings and axis projections** relate operation axes to each
   operand's dimensions and specify its role (`in`, write-only `out` without an
   identity for `md_map`/`md_copy`/`stencil`, initialized `out` with an
   explicit identity for `md_reduce`/`stencil`, or read-modify-write `inout`).
   Bindings are purely declarative and lazy: constructing a binding neither
   moves data nor performs work.

Composing the axis projections (and any stencil shifts) with each operand's
storage mapping gives Iai the exact geometric relationship between problem
coordinates and memory addresses—without inspecting the opaque updater's
arithmetic.

### Separation of scales and execution phases

- **Independent scales:** Physical storage tiles, logical cache blocks,
  reduction stages, and vector/register output fragments serve different levels
  of the memory hierarchy and need not have equal shapes.
- **Three execution phases:** Synchronous execution separates **operation
  description** (bindings + semantics + updater), **preparation** (compile-time
  static layout/neighborhood recipes plus once-per-call dynamic geometry), and
  **execution** (consuming immutable plan metadata over caller-owned storage).
- **Independent outputs and opaque updaters:** The current model targets
  independent output coordinates (disjoint input/output storage, or exact
  pointwise in-place aliasing with identical mappings and axis projections for
  `md_map` and self-copy no-op for `md_copy`). The planner may choose traversal
  and reduction contribution order, but never rewrites the updater or assumes
  algebraic traits. Only `md_copy` has explicit copy semantics authorizing a
  bulk `std::memcpy` specialization on identical dense mappings of trivially
  copyable types.

## 3. Physical tiling and YASK folding as co-design

A concrete external illustration of this model is YASK's **vector folding**:

**YASK's "folded storage" is synonymous with physical tiled storage in Iai's
terminology.** Folding names a particular choice of small physical tile extents
that places a multidimensional group of values in contiguous vector lanes. For
example, a `2×4×1` fold stores eight `double`s contiguously—the same basic
tile organization expressed by `layout_rtl<2,4,1>` (local lane `x + 2*y`,
successive `z` advancing across microtiles), though full allocations may still
differ in halos, padding, and outer strides.

YASK's stencil performance stems from co-designing storage and execution:
aligned microtile loads supply vectors, permutations reconstruct shifted
neighbors across microtile boundaries, rolling source vectors retain reusable
values, and cache-block traversal plus padding complement vector reuse.

Controlled Iai stencil experiments reinforce both halves of the principle (see
[benchmarks/reports/stencil/](../../benchmarks/reports/README.md) for exact
revisions, controls, and dispersion):

- **Execution over unchanged tiled storage matters:** At N=256 on identical
  `2×4×1` microtile storage, changing vectorization axis in Clang (gathering
  across tiles vs. vectorizing within microtiles) shifted runtime from
  96.1 ms to 41.8 ms ([YASK/Clang source audit](../../benchmarks/reports/stencil/yask-source-clang-results.md#assembly-the-vectorization-axis-matters)).
- **Physical tiling is not universally superior on its own:** Strong
  ordinary-storage SIMD blocking can match or beat uncoordinated tiled paths
  ([ordinary-blocking comparison](../../benchmarks/reports/stencil/blocking-comparison.md)),
  and simply copying YASK's cache-block shape without matching its vector-level
  access and reuse strategy does not close the performance gap
  ([YASK assembly profile](../../benchmarks/reports/stencil/yask-assembly-profile.md)).

## 4. Synchronous work distribution

In synchronous host execution, the **execution resource** is the calling thread
or an OpenMP team. An execution plan partitions the output index space into
disjoint work units (output blocks or grouped cache-block chunks) and assigns
them to workers via **work distribution** (`static`, `weighted-static`, or
`dynamic`, grouped by `chunk_by`). Each worker owns its assigned output region
for the entire operation, avoiding inter-worker synchronization during updates.

See the [composable execution RFC](execution.md) for the proposed sender/receiver integration.
