# Execution architecture

The [execution model](iai.md) defines which outputs may run concurrently.
This page gives the existing CPU implementations a common vocabulary.
The primitives still have separate planners. The hierarchy describes responsibilities
and does not expose a public plan type or require six nested loops.

## From domain to worker

```text
Iteration domain      admitted logical output coordinates
└── Work group        workers that can cooperate or share locality
    └── Work partition  outputs assigned to one owner
        └── Local block   region chosen for reuse by that owner
            └── Output fragment  results kept live together
                └── Scalar operation  one update or contribution
```

Only ownership is essential to splitting the work. On a serial CPU one worker can cover the
entire domain. An OpenMP team can divide partitions among its threads and each thread can
consume more than one partition. A work group can consist of one worker. Neither a work group
nor a local block promises residency in any particular cache.

| Responsibility | Decisions |
| --- | --- |
| Storage | Project logical axes onto view dimensions. Report extents, strides, tile shapes and slice origins. |
| Primitive | Establish dependencies and legal bounds. Account for broadcasts, reduction stages or stencil halos. Select an eligible kernel. |
| Traversal | Choose outer and inner orders, block shapes and clipped regions. Keep element counts distinct from tile counts. |
| Backend | Determine available workers, assign independent work and ensure completion before return. |

A partition can be described by a half-open box or by a range of work indices that decode to boxes.
Clip the first and last boxes against the admitted bounds. An empty domain has no work.
For reductions the ownership coordinates are the free axes. A stage bounds the contributions
processed at once inside that ownership region. It adds no new owner.

## Storage order and execution order

Consider a 6 × 8 view bound as `out<I, J>` with 2 × 4 physical tiles.
The numbers below are **physical tile ordinals**. Both layouts use the same local offsets.

```text
RTL tile grid     LTL tile grid     offsets inside either tile
  0  1              0  3              0  2  4  6
  2  3              1  4              1  3  5  7
  4  5              2  5
```

Express orders from slowest to fastest using logical axes. In an aligned map following the
output layout, RTL visits tiles in `(I, J)` order and LTL in `(J, I)` order. Both visit
elements within each tile in `(J, I)` order because advancing `I` advances one element.
For `out<J, I>`, the same physical dimension now corresponds to logical axis `J`.
An inspector reporting dimension numbers needs that projection before its order can be
compared across operands. Physical adjacency alone says nothing about which worker runs first.

A transpose can give the input and output different unit-stride axes. The map conversion
kernel can block the traversal to accommodate both. For a stencil, even a unit-stride output
can have a shifted input that crosses a tile boundary. A kernel must handle that crossing
before assuming a constant input stride.

## When levels collapse

For [bulk copy](../api/md-map.md#iaimd_copy), matching projections and identical dense
mappings let the implementation use a single physical interval when the value type and
accessors permit byte copying. The CPU path can split that interval directly.

```text
source offsets       [0, 4)    [4, 8)    [8, 11)
                        ↓         ↓          ↓
destination offsets  [0, 4)    [4, 8)    [8, 11)
```

These illustrative ranges need no tile decoding, local block or explicit fragment.
An exact self-copy does no work. Transposing a square matrix changes the projection even
though the extents match, so an unchanged physical byte sequence generally gives the wrong result.

By contrast, a staged GEMM can retain an output fragment while visiting several input tiles.
A stencil may group many small physical tiles into one local block. Its read footprint includes
the halo, while the partition owns only its outputs. The two examples in
[parallel ownership](iai.md#parallel-ownership) show why the same ownership rule works for both.

## Backend boundaries

Current calls execute synchronously on the CPU. OpenMP scheduling can coordinate workers
and synchronize at completion. Independent writes avoid a lock on every update.
Code inside a callable cannot assume that neighboring partitions run together.

**Future GPU execution.** A device backend could assign a work group to a thread block
and split outputs among lanes. If the group stages a stencil tile in shared memory, workers
must collectively load the halo and make those writes visible before any lane reads another
lane's values. Reusing the buffer requires all readers to finish first. A group barrier
cannot synchronize separate groups. Each group can instead fetch its own overlapping halo
from immutable input. Device execution and these staging decisions remain future work.
