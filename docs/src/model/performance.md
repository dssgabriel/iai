# Performance and storage tuning

This page connects the storage and execution models to hardware reality: why fast tiled indexing alone is not enough, when physical tiling pays off (and when standard layouts win), and how experimental compile-time storage tuning fits into the workflow.

For detailed empirical data and assembly studies, see [Tiled indexing codegen](../../../design/layout-tiled/indexing-codegen.md) and the full [Iai architecture](../../../design/iai/architecture.md).

---

## Indexing codegen proves why co-design is necessary

`layout_tiled` applies aggressive compile-time optimizations to `basic_tiled_mapping`:

- **Extent-division-free Horner evaluation:** Dynamic logical extents are never divided by tile extents during `operator()` evaluation.
- **Compile-time `divmod`:** Power-of-two tile extents compile to shifts and masks; non-power-of-two tile extents compile to unsigned magic multiplications with **zero hardware `udiv`/`sdiv` instructions**, even in 4D (`layout_rtl<3, 5, 7, 11>`).
- **Generalized fast-dimension collapse:** Whenever $t_p \cdot \text{tstride}(p) = V$ (`layout_rtl`, `layout_ltr`, and folded layouts), outer and inner terms along the fast axis telescope into a single affine stride.

Isolated AArch64 assembly measurements (GCC 16 and Clang 23, `-std=c++26 -O3`) show static instruction counts dropping by **53%–92%** across base tiled layouts (down to 8–9 instructions for `layout_rtr<32, 32>` and 5–6 instructions for `layout_rtl<8, 8>` / `layout_ltr<8, 8>`), with zero runtime divisions.

Yet disassembling a naive triple-loop GEMM over those same optimized mappings reveals a decisive split:

- **Same-order tiled storage (`layout_rtr<32, 32>`) in a naive loop:** Even with 8–9 instructions and zero divisions, the inner $k$-loop remains **piecewise-affine** (`(k >> 5) * 1024 + (k & 31)`). Neither GCC nor Clang strip-mines $k$ at tile boundaries to prove contiguity, so the loop stays scalar (`fmadd` on scalar registers).
- **Mixed-order tiled storage (`layout_rtl` / `layout_ltr`) in a naive loop:** Because the fast dimension collapses to a pure linear stride, the inner loop shrinks to a 6-instruction linear pointer walk—and even non-power-of-two `24 × 24` tiles auto-vectorize directly.

Two practical conclusions follow:

1. **Storage-only indexing optimization cannot replace layout-aware execution.** Closing the gap on general tiled layouts requires hoisting tile coordinates and exposing tile-local contiguous subviews—which is exactly what `iai` automates.
2. **Non-power-of-two physical tiles are first-class.** Eliminating hardware division removes the traditional power-of-two restriction, letting applications and tuners pick register- or associativity-aligned tile shapes such as `<6, 8>`, `<12, 8>`, `<24, 24>`, or `<48, 48>` without indexing penalties.

---

## Physical tiling and vector folding

A concrete example of storage/execution co-design outside linear algebra is **vector folding**, popularized by the YASK stencil compiler.

YASK's "folded storage" is physical tiled storage sized to SIMD vector width: a $2 \times 4 \times 1$ fold places eight `double` values from a 2D cross-section into contiguous vector lanes—the exact tile organization expressed by `layout_rtl<2, 4, 1>` (local lane $x + 2 y$, with successive $z$ advancing linearly across microtiles).

Controlled Iai 3D stencil experiments demonstrate both halves of the co-design principle:

- **Execution over identical tiled storage matters dramatically:** On identical `2 × 4 × 1` microtile storage ($N = 256$), changing the vectorization axis in Clang from gathering across tiles to vectorizing within microtiles cut runtime by more than $2\times$ (96.1 ms $\to$ 41.8 ms).
- **Physical tiling is not automatically faster than standard layouts:** Strong SIMD-blocked execution over ordinary `std::layout_right` storage can match or outperform uncoordinated tiled execution, and copying a cache-block shape without matching vector-level access and reuse does not close the gap.

---

## Choosing storage layouts in practice

Because `iai` executes directly on caller-owned `std::mdspan` views without hidden packing, choosing storage is an explicit architectural decision:

- **Use standard layouts (`layout_right`, `layout_left`)** when the workload is purely 1D-streaming along the contiguous axis (e.g., unit-stride pointwise maps or small-radius stencils with strong row-wise vectorization) or when data is consumed only once without amortizing a pack.
- **Use persistent tiled layouts (`layout_tiled`)** when arrays undergo repeated multidimensional passes (iterative stencil time-stepping, repeated matrix/tensor contractions, multi-axis reductions) where spatial colocation across multiple axes and TLB efficiency amortize layout choice across the application lifecycle.
- **Use explicit [`iai::md_copy`](../api/md-map.md#iaimd_copy)** when transitioning between standard and tiled representations (or retiling / transposing between solver phases), keeping memory traffic and allocation ownership transparent.
- **Match inner order ($U$) to the hot vector axis** and **size tiles to the working scale** (small vector-sized tiles such as `rtl<2, 4, 1>` for folded 3D stencils; cache-sized tiles such as `rtr<32, 32>` or `rtr<64, 32>` for dense reductions and contractions).

---

## Experimental compile-time storage tuning (`iai::tuning`)

Selecting physical tile shapes and layout orders across multiple operands of a reduction (such as GEMM or batched tensor contraction) interacts directly with `iai`'s internal cache-blocking and register-fragment scheduler.

[`iai::tuning`](../api/tuning.md) *(experimental)* evaluates a user-supplied set of candidate tile extents and layout orders **at compile time** (`consteval`) against the reduction scheduler's cost model for a known exact workload shape:

1. Describe the workload (`reduction_workload`: exact extents, reduction axes, operand types and projections).
2. Supply candidate `(tile_extents, layouts)` pairs (`storage_candidates`).
3. Call `iai::tuning::recommend_storage<Workload, Candidates>()` at compile time to obtain the winning layout types (`config.layout_type<Operand>`) and schedule tag (`iai::tuning::use<config>()`).
4. Allocate caller-owned storage using those recommended layout types and pass the tag to `iai::md_reduce`.

See the [Storage tuning (experimental) API reference](../api/tuning.md) for the current interface and the [Tuning engine RFC](../../../design/iai/tuning/engine.md) for planned extensions.
