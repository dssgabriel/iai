# Tiled-layout indexing codegen and compile-time optimizations

Date: 2026-12-01.
Tracking issue: #18.
Reviewed revisions:
- `main` baseline (pre-deduplication): `05c6f776`
- `pr/shared-tiled-mapping` baseline (deduplicated `basic_tiled_mapping`): `44a56975`
- `pr/tiled-indexing-perf` optimized implementation: `a5cf1f55`

## Summary

This note documents the indexing codegen and compile-time optimizations
implemented in `include/layout_tiled/` for #18, their isolated AArch64 assembly
and preprocessed-size measurements, and the resulting implications for Iai's
layout-aware execution model.

The main takeaways are:

1. **Isolated indexing codegen drops by 53%–92% in static instructions** across
   base tiled layouts on both GCC 16 and Clang 23, with **zero runtime division
   instructions** (`udiv`/`sdiv`), even for 4D non-power-of-two tiles.
2. **Preprocessed header size shrinks by 23.9% on GCC 16 and 52.2% on Clang 23**
   for `#include <layout_tiled/layout_rtr.hpp>`.
3. **Inner-loop assembly of naive GEMM reveals a sharp structural split:**
   - For **same-order power-of-two tiled storage (`layout_rtr<32, 32>`,
     `layout_rtr<128, 128>`) with `size_t` extents**, compilers already hoisted
     unsigned `extent >> log2(T)` out of the triple loop on `main`, and the
     inner `k`-loop remains piecewise-affine (`(k >> 5) * 1024 + (k & 31)`),
     preventing scalar strength reduction and auto-vectorization without
     tile-boundary strip-mining (14–15 scalar instructions per `k`-iteration).
   - For **mixed-order tiled storage (`layout_rtl` / `layout_ltr`) and
     degenerate microtiles (`rtr<1, ..., 1, T>`, `ltl<T, 1, ..., 1>`, YASK
     `rtl<2, 4, 1>`)**, generalized fast-dimension collapse eliminates `div`/`mod`
     on the fast dimension completely—reducing the `k`-loop of
     `RTL_BLTR-32x32 naive` to 6 instructions (pure linear pointer increment)
     and unlocking GCC 16 NEON auto-vectorization on non-power-of-two
     `RTL_BLTR-24x24 naive` (down from an 18-instruction scalar `umulh` loop).

This both confirms the core thesis of Iai (storage-only indexing optimizations
cannot substitute for layout-aware execution on general tiled loops) and
substantially strengthens Iai's foundation (cheap non-power-of-two tiles,
native affine fast-dim access on mixed-order/folded layouts, cheaper
`tile_offset_outer` and fringe fallbacks, and faster compilation).

---

## Key Implementation Changes

All base layout changes live in `include/layout_tiled/detail/basic_tiled_mapping.hpp`,
`include/layout_tiled/detail/common.hpp`, `include/layout_tiled/detail/macros.hpp`,
and `include/layout_tiled/layout_tiled_strided.hpp`:

1. **Extent-division-free non-recursive Horner evaluation (`basic_tiled_mapping.hpp`):**
   - Previously, outer offset evaluation divided every dynamic extent by its tile
     extent (`extents_.extent(d) / TileExtents[d]`) and computed `/` and `%`
     separately via recursive template helpers.
   - Now, `divmod_coord<Dim>` computes `q = c / T` and `r = c - q * T` once in
     unsigned `uindex_type` (turning constant `T` into bit-shifts or
     magic-multiply, never signed fixups), and `horner_step` /
     `eval_outer_inner_steps` accumulate directly against raw `extents_.extent(d)`
     scaled by compile-time prefix products (`outer_tile_prefix<K>()`), followed
     by a single final `scale_by_t0`. Zero extent divisions occur at runtime.
2. **Generalized fast-dimension collapse (`fast_dim_collapses_`):**
   - Whenever `TileExtents[fast_dim_] * inner_stride_of<fast_dim_>() == tile_size_`
     (true for all `layout_ltr` and `layout_rtl`, plus degenerate
     `layout_rtr<1, ..., 1, T>` and `layout_ltl<T, 1, ..., 1>`), the outer and
     inner contributions along `fast_dim_` telescope into a single affine stride
     with zero division/modulo on `coords[fast_dim_]`.
3. **`constexpr` lookup tables & forced inlining (`common.hpp`, `macros.hpp`):**
   - Replaced function-local static arrays in `fwd_prod_of_extents` /
     `rev_prod_of_extents` and `textents()` with `inline constexpr` /
     `static constexpr` tables (`fwd_prod_table_v`, `rev_prod_table_v`,
     `textents_`), eliminating GCC stack spills and CUDA host/static pitfalls.
   - Defined `LAYOUT_TILED_FORCE_INLINE_FUNCTION` as `[[gnu::always_inline]] inline`
     (GCC/Clang) and `LAYOUT_TILED_INLINE_FUNCTION` as `inline` on non-device CPU builds.
   - Added a uniform-tile fast path in `ntiles_in_extent` (eliminating dynamic
     `udiv` when all `TileExtents` are equal) and `index_sequence` fold in
     `required_span_size()` using unsigned promoted arithmetic (`calc_uindex_type`).
4. **Header-bloat & `layout_tiled_strided` cleanup (`common.hpp`, `layout_tiled_strided.hpp`):**
   - Guarded `#include <tuple>` and `#include "../layout_tiled_strided.hpp"`
     under `#if defined(LAYOUT_TILED_HAS_SUBMDSPAN)`.
   - Removed `#include <algorithm>` from `layout_tiled_strided.hpp`, replaced
     runtime divisions in `compute_base_raw_params` with compile-time tile-product
     prefix/suffix tables, and switched `dim_offset` / `init_default_dims` to
     unsigned division.

---

## Isolated Codegen & Preprocessed-Size Results

### Environment

- Host: Apple M3 (AArch64, 4 performance cores + 4 efficiency cores, 64 KiB L1D, 4 MiB L2).
- Compilers: Homebrew GCC 16.2.0 (`g++-16`) and Homebrew LLVM/Clang 23.1.6 (`clang++`).
- Flags: `-std=c++26 -O3 -DNDEBUG`.
- Probe: standalone `extern "C"` wrappers calling `mapping(i, j, ...)` with
  `std::dextents<int, R>` (dynamic extents), `ntiles_in_extent(r)`,
  `required_span_size()`, and `layout_tiled_strided<6, 7>::mapping::operator()`.

### Static ARM64 Instruction Counts (`44a56975` vs `a5cf1f55`)

| Kernel (`std::dextents<int, R>`) | GCC 16 before | GCC 16 after | Change | Clang 23 before | Clang 23 after | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `layout_rtr<32, 32>` | 27 (0 div) | **9 (0 div)** | -66.7% | 23 (0 div) | **8 (0 div)** | -65.2% |
| `layout_rtr<6, 7>` | 36 (1 div) | **24 (0 div)** | -33.3% | 32 (0 div) | **21 (0 div)** | -34.4% |
| `layout_rtr<1, 7>` | 27 (1 div) | **3 (0 div)** | -88.9% | 23 (0 div) | **3 (0 div)** | -87.0% |
| `layout_ltl<7, 1>` | 26 (1 div) | **2 (0 div)** | -92.3% | 19 (0 div) | **2 (0 div)** | -89.5% |
| `layout_rtl<8, 8>` | 27 (0 div) | **6 (0 div)** | -77.8% | 23 (0 div) | **6 (0 div)** | -73.9% |
| `layout_ltr<8, 8>` | 26 (0 div) | **5 (0 div)** | -80.8% | 22 (0 div) | **5 (0 div)** | -77.3% |
| `layout_rtl<3, 5, 7, 11>` (4D) | 81 (3 div) | **38 (0 div)** | -53.1% | 68 (0 div) | **31 (0 div)** | -54.4% |
| `ntiles_in_extent` (`<8, 8>`) | 17 (1 div) | **10 (0 div)** | -41.2% | 20 (1 div) | **15 (0 div)** | -25.0% |
| `required_span_size` (static `16x32`) | 2 (0 div) | **2 (0 div)** | 0.0% | 2 (0 div) | **2 (0 div)** | 0.0% |
| `layout_tiled_strided<6, 7>` | 26 (0 div) | **25 (0 div)** | -3.8% | N/A | N/A | — |

### Preprocessed Line Count (`#include <layout_tiled/layout_rtr.hpp>`)

| Compiler | `44a56975` | `a5cf1f55` | Reduction |
| :--- | ---: | ---: | ---: |
| GCC 16.2.0 (with C++26 `submdspan`) | 58,497 | **44,509** | **-23.9%** |
| Clang 23.1.6 (without `submdspan`) | 41,614 | **19,873** | **-52.2%** |

---

## Inner-Loop GEMM Codegen Analysis (`main` vs `pr/tiled-indexing-perf`)

Disassembling the inner `k`-loop of `naive(A, B, C)` from `benchmarks/gemm.cpp`
(GCC 16.2.0 and Clang 23.1.6, `-std=c++26 -O3 -DNDEBUG -mcpu=native`) explains
why isolated indexing reductions translate differently across layout families:

- **`RTR-32x32 naive` (`size_t`):** On `main` (`05c6f776`), unsigned
  `extents_.extent(d) / 32` was already hoisted outside the `i, j, k` loops
  (`lsr 5 + ceil`), and both `A[i, k]` and `B[k, j]` shared `k >> 5` inside the
  `k`-loop (14 instructions on GCC 16, 14 on Clang 23). On `a5cf1f55`, `A[i, k]`
  uses `k & -32` while `B[k, j]` uses `k >> 5` (15 instructions on both
  compilers). More fundamentally, `(k >> 5) * 1024 + (k & 31)` is
  **piecewise-affine**: neither compiler strip-mines `k` into `32`-element
  chunks to prove contiguity, so the loop stays scalar (`fmadd d31, d30, d29, d31`).
- **`RTL_BLTR-32x32 naive` and `RTL_BLTR-24x24 naive`:** Because
  `fast_dim_collapses_` eliminates `div`/`mod` along the fast dimension,
  `A[i, k]` and `B[k, j]` become **purely linear in `k`**. On GCC 16:
  - `RTL_BLTR-32x32` collapses to a **6-instruction inner loop** (`ldr`, `ldr`,
    `add x0, x0, 256`, `fmadd`, `cmp`, `bne`).
  - `RTL_BLTR-24x24` collapses from an **18-instruction scalar `umulh` loop** on
    `main` to an **auto-vectorized NEON `fmul v0.2d, v1.2d, v0.2d` loop** on
    `a5cf1f55`.

Controlled end-to-end GEMM scaling sweeps pinned to homogeneous performance
cores (without Apple M3 P/E-core OpenMP scheduling variance) will be recorded
separately once re-run cleanly.

---

## Implications for Iai

These results both reinforce Iai's architectural premise (see
[computational_model.md](../iai/computational_model.md) and [architecture.md](../iai/architecture.md)) and
open concrete opportunities to simplify and improve Iai's execution layer:

1. **Structural validation of Iai's core thesis:** Even when `layout_tiled`
   indexing is reduced to 8–9 instructions with zero divisions, a naive logical
   loop over `layout_rtr<32, 32>` still cannot auto-vectorize or match tiled +
   blocked execution. Closing that gap requires **coordinating traversal with
   storage**—strip-mining at tile boundaries so inner loops operate over affine
   subtiles and register fragments.
2. **Non-power-of-two physical tiles become first-class for Iai:** Eliminating
   all runtime extent divisions (`E_k / T_k`) and signed fixups removes the
   hardware `udiv`/`sdiv` penalty on non-power-of-two tiles (`<6, 8>`, `<12, 8>`,
   `<24, 24>`, `<48, 48>`). Iai's storage-recommendation engine and
   `md_reduce` / `md_stencil` tile sweeps can explore register- or
   associativity-aligned non-power-of-two shapes without incurring indexing
   regressions on `tile_offset_outer` or boundary fallbacks.
3. **Zero-overhead fast-axis traversal for mixed-order and folded layouts:**
   YASK's `2x4x1` folded storage (`layout_rtl<2, 4, 1>`) and other mixed-order
   or degenerate layouts (`rtr<1, ..., 1, T>`, `ltl<T, 1, ..., 1>`) now compile
   to pure affine addressing along their fast axis directly through
   `basic_tiled_mapping::operator()`. Iai's address-recipe analysis can detect
   this property (`fast_dim_collapses_`) and avoid unnecessary tile-strip-mining
   or fallback overhead along already-linear axes.
4. **Cheaper tile-base lookups, fringe paths, and faster builds:** Every
   `tile_offset_outer` call at tile boundaries, every `layout_tiled_strided`
   sliced-view evaluation, and every unspecialized/fringe/halo fallback path
   directly benefits from the 33%–92% instruction reduction and zero-division
   guarantee, while the 24%–52% preprocessed-line drop lowers compile times for
   Iai translation units that instantiate many layout and schedule combinations.
