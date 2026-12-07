# Motivation and co-design

In shared-memory scientific computing, performance is governed by data movement across caches, TLBs, and vector units.
Achieving high efficiency requires coordinating **physical data placement** with **execution structure**—yet neither mechanism suffices on its own.

Iai is designed around this co-dependence as a single two-layer framework over standard C++26 `std::mdspan`:

- **[`layout_tiled`](tiled-layouts.md)** provides the rank-generic physical tiled storage mappings (usable standalone on CPUs and GPUs).
- **[`iai`](iai.md)** builds directly on those mappings to provide a declarative, locality- and layout-aware computation model over caller-owned views.

---

## Views, storage order, traversal order, and work distribution

An array view (`std::mdspan`) decouples logical coordinates from linear memory.
For rank $d \ge 1$ and shape $\mathbf{e} = (e_0, \dots, e_{d-1})$, the logical index space is

$$
\mathcal{I} = \bigl\{\mathbf{i} = (i_0, \dots, i_{d-1}) \in \mathbb{Z}^d \;\big|\; 0 \le i_a < e_a\bigr\},
$$

and a **layout mapping** $m : \mathcal{I} \to [0, S) \cap \mathbb{Z}$ assigns each logical index tuple an integer offset in caller-owned storage.
Because logical indexing is decoupled from physical offsets, three orthogonal choices control how a computation interacts with the memory hierarchy:

| Concept | What it specifies | Example |
| :--- | :--- | :--- |
| **Storage order** | Relative physical placement of elements in linear memory, determined by the layout mapping. | Row-major (`layout_right`), column-major (`layout_left`), or physically tiled (`layout_rtr`, `layout_rtl`, …). |
| **Traversal order** | Sequence in which a program visits logical coordinates within an execution region. | Iterating rows outer / columns inner vs. columns outer / rows inner, or visiting cache blocks in sequence. |
| **Work distribution** | Assignment of points or regions of the iteration space to parallel workers (e.g., OpenMP threads). | Partitioning disjoint output rows, tiles, or cache-block chunks across threads. |

---

## Spatial and temporal locality depend on all three choices

Locality is never a property of storage alone: contiguous storage helps only when accesses consume adjacent elements together, and logical reuse helps only when intervening accesses do not evict a value before its next use.

### Spatial locality: row traversal under two storage orders

Consider traversing a single row of an $8 \times 8$ matrix of 8-byte `double` values on a CPU with 64-byte cache lines:

- Under **row-major storage**, consecutive elements along the row have stride $1$. A single 64-byte cache-line transfer supplies all 8 elements needed along that row (**64 B loaded, 64 B used**).
- Under **column-major storage**, consecutive elements along the row step by stride $8$. Each access lands in a separate cache line (**64 B loaded, 8 B used** per miss), wasting 7/8 of every fetched line if lines are evicted before the next row is traversed.

<figure class="iai-figure" markdown="1">
![Row traversal under row-major vs column-major storage](../diagrams/row-traversal-light.svg){ .iai-img-light }
![Row traversal under row-major vs column-major storage](../diagrams/row-traversal-dark.svg){ .iai-img-dark }
<figcaption>Traversing row 1 of an 8 × 8 matrix of 8-byte elements under row-major vs. column-major storage. Color bands identify contiguous 64-byte cache lines (first three groups labeled <code>0</code>, <code>1</code>, <code>2</code>).</figcaption>
</figure>

### Temporal locality: input reuse in a five-point stencil

In a 2D five-point stencil, adjacent output points share input neighbors.
When a single worker updates consecutive points along a row, two of the five inputs for the next output are already resident in registers or L1 cache.
If distinct workers with private caches own adjacent points, each worker must fetch the overlapping inputs independently.

<figure class="iai-figure" markdown="1">
![Five-point stencil input reuse across adjacent row updates](../diagrams/stencil-reuse-light.svg){ .iai-img-light }
![Five-point stencil input reuse across adjacent row updates](../diagrams/stencil-reuse-dark.svg){ .iai-img-dark }
<figcaption>Input reuse as a five-point stencil advances one column along a row. Two of the five inputs needed at step <em>t</em> + 1 lie inside the cached footprint brought in at step <em>t</em>.</figcaption>
</figure>

A standard execution transformation for exposing reuse is **loop blocking** (cache blocking): partitioning the iteration space into processing blocks whose active input footprint (for a stencil, the output block plus its halo; for a matrix product, the active $A$, $B$, and $C$ panels) fits in cache.

---

## Why physical tiling and loop blocking are co-dependent

Each mechanism solves only half of the data-movement problem:

- **Loop blocking alone** shortens reuse distances and bounds the active working set, **but leaves physical placement unchanged**. Under conventional row- or column-major storage, a multidimensional sub-block still spans disjoint memory segments—degrading spatial locality, wasting cache lines along short block edges, and increasing TLB pressure. Worse, manual loop blocking forces application authors to encode hardware-specific loop nests directly in algorithm code.
- **Physical tiling alone** places each multidimensional tile into a contiguous memory interval, aligning transfers with cache lines and pages. **However, naive element-wise loops over tiled storage fail to exploit it**: evaluating nonlinear tiled offsets on every iteration introduces Euclidean division/modulo or piecewise-affine addressing that inflates instruction counts, blocks compiler strength reduction, and prevents auto-vectorization.

Neither storage layout nor loop transformation alone guarantees portable high performance.
The standard `mdspan` proposal ([P0009R18](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2022/p0009r18.html#why-custom-memory-layouts)) anticipated physical tiling as a prime motivation for custom layouts; closing the performance gap requires pairing those layouts with an execution layer that understands their tile geometry.

---

## One co-designed framework over caller-owned `std::mdspan`

```mermaid
flowchart LR
    subgraph App["Application (caller-owned memory)"]
        Buf["Raw allocations & std::mdspan views"]
    end

    subgraph LT["layout_tiled (standalone C++26 headers)"]
        Base["Base tiled policies\nrtr · rtl · ltr · ltl"]
        Sub["std::submdspan slicing\nlayout_tiled_strided"]
        Props["Structural contracts\npacked bijection · constant-stride axis · tile-local view collapse"]
    end

    subgraph IAI["iai (declarative execution layer)"]
        Ops["Operation primitives\nmd_map · md_copy · md_reduce · stencil"]
        Bind["Lazy operand bindings\nin · out · inout + named axes"]
        Plan["Derived traversal, blocking,\nfragments & OpenMP ownership"]
    end

    Buf --> Base
    Base --> Sub
    Base --> Props
    Sub --> Props
    Props --> Plan
    Ops --> Plan
    Bind --> Plan
    Plan -->|"Executes in place\n(no hidden packing)"| Buf
```

| Approach | Storage representation | Execution strategy | Integration model |
| :--- | :--- | :--- | :--- |
| **Fixed BLAS (e.g., BLIS)** | Transient runtime-packed panels | Derived internally (multilevel blocking + microkernel) | Fixed catalog of dense linear-algebra routines |
| **Stencil / tensor DSLs (e.g., YASK, Halide, TACO)** | Framework-managed folded/stage buffers | Compiled or searched from expression trees | Dedicated DSL, code generator, or framework containers |
| **View libraries (e.g., Kokkos, CuTe)** | Custom views / layout algebras | User-authored loop nests or explicit partitioning | C++ library; schedule remains user-prescribed |
| **Prescriptive layout wrappers (e.g., Noarr)** | Composable named-axis layout wrappers | User-prescribed traversal transforms | C++ library over library-specific wrappers |
| **Iai (`layout_tiled` + `iai`)** | **Rank-generic packed tiled `std::mdspan` mappings** | **Derived blocking, tile-local views, reuse & parallel ownership** | **Header-only C++26 over caller-owned `std::mdspan` with opaque updaters** |

Three core design principles follow directly from this positioning:

1. **Caller-owned standard views:** `std::mdspan` is the only public data abstraction. Neither `layout_tiled` nor `iai` allocates operand storage, hides data behind proprietary containers, or silently packs/copies arrays behind the user's back. Explicit layout conversions and retiling are expressed directly with [`iai::md_copy`](../api/md-map.md#iaimd_copy).
2. **Standalone usability, integrated strength:** `layout_tiled` has zero dependency on `iai` and can be linked standalone (`layout_tiled::layout_tiled`) wherever tiled `std::mdspan` views are needed (including GPU kernels). Using `layout_tiled` together with `iai` unlocks automatic tile-aware traversal, blocking, and parallelization without writing custom tiled loops.
3. **Coordination, not dogma:** Physical tiling is not universally faster than standard layouts—some memory-bound or 1D-streaming workloads prefer `std::layout_right` or `std::layout_left`. The principle is *coordinating execution with whatever storage mappings the caller supplies*.
