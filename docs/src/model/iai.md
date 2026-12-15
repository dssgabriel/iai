# Declarative execution (`iai`)

A call describes the outputs to compute and the coordinates each input reads.
Iai uses the operand mappings to decide how to visit those coordinates.
The first question for parallel execution is **which outputs can different workers own independently?**
Locality and vectorization guide the choice among legal traversals.

---

## Separating semantics, bindings, and storage

Manually matching loop blocking to physical tiling is verbose and fragile.
Stencils make the coupling acute: shifting a neighbor across a physical tile boundary changes its address progression, and iterating outputs contiguously does not automatically keep every shifted input contiguous.

Iai resolves this by keeping three descriptions separate and composing them during execution preparation:

```mermaid
flowchart TD
    Semantics["1. Index space & operation primitive\nmd_map · md_copy · md_reduce · stencil + opaque updater"] --> Prepare
    Bindings["2. Lazy operand bindings & projections\nin · out · inout + named logical axes"] --> Prepare
    Mapping["3. Caller-owned std::mdspan mappings\nstrided · base tiled · layout_tiled_strided"] --> Prepare
    Prepare["Preparation\nCompile-time recipes + once-per-call geometry"] --> Execute
    Execute["Execution\nBlocked traversal, tile-local views & disjoint OpenMP ownership"]
```

### 1. Operation primitives and named axes

Each algorithm defines a **multidimensional index space** parameterized by named compile-time axes (for example `enum Axis : std::size_t { I, J, K };`) and exposes a clean semantic contract to the planner while leaving user arithmetic opaque:

| Primitive | Semantic contract | What the planner derives |
| :--- | :--- | :--- |
| [`iai::md_map`](../api/md-map.md#iaimd_map) | Independent pure, value-returning evaluation at every output coordinate; inputs may omit output axes (broadcasting). | Flat streaming, affine vectorization, aligned tile iteration, L1-blocked `std::lcm` layout conversions, and in-register micro-transposes. |
| [`iai::md_copy`](../api/md-map.md#iaimd_copy) | Bijective element copy (allowing axis permutations, retiling, standard $\leftrightarrow$ tiled packing, and type conversions). | Bulk `std::memcpy` (parallel chunked under OpenMP) on identical dense mappings; `md_map` blocked conversion otherwise. |
| [`iai::md_reduce`](../api/md-reduce.md) | Accumulates contributions along explicit `ReductionAxes...` into each coordinate of the remaining free axes. | Multi-level output cache blocking, reduction ($K$-) staging, tile-local view binding, register output fragments, and disjoint parallel ownership. |
| [`iai::stencil`](../api/stencil.md) | Pure, value-returning Jacobi update over the interior admitted by a compile-time or runtime neighborhood of signed coordinate shifts. | Admitted interior bounds, storage-aware output blocks, tile-local / microtile (vector-folded) access recipes, and boundary preservation. |

### 2. Lazy operand bindings and axis projections

Operand bindings associate each `std::mdspan` dimension with an operation axis and declare its dataflow role:

- `iai::in<Axes...>(view)` — read-only input.
- `iai::out<Axes...>(view)` — write-only output without initialization (for value-producing primitives: `md_map`, `md_copy`, and `stencil`).
- `iai::out<Axes...>(view, identity)` — output initialized from `identity` before accumulation (for `md_reduce`).
- `iai::inout<Axes...>(view)` — read-modify-write output initialized from its existing values for `md_map` and `md_reduce`.

Bindings are purely declarative and **lazy**: constructing a binding allocates no memory, moves no data, and performs zero element accesses.

For matrix multiplication $C_{ij} = \sum_k A_{ik} B_{kj}$ over logical axes `(I, J, K)`:

```cpp
enum Axis : std::size_t { I, J, K };

iai::md_reduce<K>(
  iai::out<I, J>(C, 0.0),
  iai::in<I, K>(A),
  iai::in<K, J>(B),
  [](auto& acc, auto a, auto b) { acc += a * b; }
);
```

This declaration states the mathematical relationship without prescribing loop nesting, cache-block dimensions, vectorization axis, register fragment shape, or thread assignment.
Because `A` omits `J`, `B` omits `I`, and `C` omits `K`, the planner sees the exact reuse geometry of every operand immediately from the type signature.

<figure class="iai-figure" markdown="1">
![GEMM axis projections mapping (I, J, K) onto tiled operands A, B, and C](../diagrams/axis-projections-light.svg){ .iai-img-light }
![GEMM axis projections mapping (I, J, K) onto tiled operands A, B, and C](../diagrams/axis-projections-dark.svg){ .iai-img-dark }
<figcaption>Projecting the 3D logical index space <code>(I, J, K)</code> onto caller-owned tiled views <code>C(I, J)</code>, <code>A(I, K)</code>, and <code>B(K, J)</code>. Omitted axes expose broadcast and reuse geometry directly to the planner.</figcaption>
</figure>

### 3. Caller-owned `std::mdspan` mappings

`std::mdspan` is the only public data abstraction.
By composing each operand's axis projection (and any stencil shifts) with its mapping type (`layout_right`, `layout_left`, `layout_stride`, `layout_rtr`/`rtl`/`ltr`/`ltl`, or `layout_tiled_strided`), Iai determines the exact geometric relationship between problem coordinates and memory addresses—exploiting [tile-local view collapse](tiled-layouts.md#3-tile-local-view-collapse-the-bridge-to-iai) on aligned tiles and peel/body/remainder decomposition on unaligned `std::submdspan` slices.

---

## Independent memory-hierarchy scales

A recurring source of confusion in blocked code is conflating storage layout with cache blocking and register tiling.
Iai keeps three scales explicitly distinct:

| Scale | Unit | Hierarchy level | Owned by |
| :--- | :--- | :--- | :--- |
| **Physical storage tile** | Persistent contiguous tile in `layout_tiled` | Spatial colocation, cache lines, TLB reach, vector folding | Caller (in the `mdspan` layout type) |
| **Logical cache block / $K$-stage** | Partition of the iteration space (one or more tiles/slabs) | L1 / L2 / L3 temporal reuse and working-set capacity | `iai` planner (derived per call) |
| **Register / SIMD output fragment** | Small group of live outputs/accumulators updated together | CPU registers and vector lanes | `iai` executor (specialized at compile time) |

These three scales serve different hardware constraints and **need not have equal shapes**.
For example, a workload backed by $32 \times 32$ physical tiles can be traversed in larger multi-tile cache blocks while updating small register fragments inside each tile-local view, or a $2 \times 4 \times 1$ vector-folded stencil grid can be traversed in much larger 3D cache blocks.

<figure class="iai-figure" markdown="1">
![Separation of memory-hierarchy scales: cache blocks, physical tiles, and register fragments](../diagrams/hierarchy-scales-light.svg){ .iai-img-light }
![Separation of memory-hierarchy scales: cache blocks, physical tiles, and register fragments](../diagrams/hierarchy-scales-dark.svg){ .iai-img-dark }
<figcaption>Independent hierarchy scales in Iai: logical cache blocks govern L2/L3 residency and OpenMP work distribution, physical storage tiles govern spatial colocation in <code>layout_tiled</code>, and register/SIMD fragments govern inner-loop accumulators.</figcaption>
</figure>

---

## Execution phases, contracts, and work distribution

### Three synchronous phases

Every `iai` call executes synchronously and completes before returning, structured internally into three phases:

1. **Operation description:** Bindings, operation primitive, axis lists, neighborhood (if any), and updater callable.
2. **Preparation:** Compile-time classification of storage mappings, projections, and constant footprints, combined with once-per-call dynamic geometry (extents, tile grids, block counts, peel/body/remainder bounds). Plans remain strictly internal.
3. **Execution:** Consumes immutable plan metadata over caller-owned memory with zero heap allocations for operand packing.

### Opaque updaters and no hidden packing

- **Opaque updaters:** Callables are never parsed or algebraically rewritten. Iai does not assume linearity, associativity, or commutativity. In `md_reduce`, plan-selected contribution order may vary across schedules and affect floating-point rounding; in `stencil`, output visit order is unspecified while neighbor values always arrive in descriptor order. Only `md_copy` carries copy semantics authorizing a bulk `std::memcpy` fast path.
- **Disjoint outputs:** Current primitives target independent output coordinates—disjoint input and output storage (except exact element-for-element in-place aliasing in `md_map` with identical mappings and projections, and self-copy no-op in `md_copy`).
- **No implicit packing:** Unlike BLAS routines that silently pack matrices into scratch buffers on each call, Iai executes directly on the supplied mappings. When an application wants to pack, unpack, retile, or transpose data between phases, it invokes [`iai::md_copy`](../api/md-map.md#iaimd_copy) explicitly on caller-owned storage.

### Parallel ownership

Start with the logical output domain. Every admitted output belongs to exactly one partition.
Partitions cover the domain without gaps, and their writes must refer to distinct memory locations.
Several partitions may read the same input. A worker can process multiple partitions.

For GEMM, suppose two workers split the columns of a four-column output.
Both need all of `K`, even when the planner processes `K` in stages.

```text
                 J = 0,1        J = 2,3
each row of C    worker A       worker B
                   │              │
K = [0,4)        initialize     initialize
K = [4,7)        continue       continue
                   │              │
                 C[i,0:2]       C[i,2:4]
```

Both workers read the same row of `A`. Each reads its own columns of `B`.
The owner carries its partial results through the final short stage.
Splitting `K` between workers for the same output would require a separate rule for combining partial results.
An arbitrary reduction updater need not provide one.

A stencil changes the read domain. For a one-dimensional radius-one neighborhood on ten elements,
the first and last outputs remain untouched. Two partitions can share input elements 4 and 5.

```text
index          0 1 2 3 4 5 6 7 8 9
A reads        x x x x x x
B reads                x x x x x x
output owners  · A A A A B B B B ·
```

Here, writing into the input would allow one worker to overwrite a neighbor another still needs.
The [stencil contract](../api/stencil.md) requires disjoint storage even for serial execution.

### What the caller guarantees

Keep storage and captures alive until the call returns. Ensure that distinct output coordinates can be
written concurrently through the mapping and accessor. A proxy that updates a shared word can violate
this requirement even when the logical indices differ.

Use pure value-returning map and stencil functions. A reduction updater may modify its supplied accumulator.
Allow concurrent invocations, avoid shared mutable captures and never depend on visit order.
For example, capturing a read-only coefficient array is safe if its values remain stable.
Incrementing a shared counter in the callable can race. An `out` binding describes the destination's role.
It cannot prove that a captured pointer or a custom accessor respects the aliasing contract.

The [execution architecture](architecture.md) describes how storage order, locality and backend
assignment fit together, including the levels that can disappear for simple operations.
