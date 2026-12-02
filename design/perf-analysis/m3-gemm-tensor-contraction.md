# Baseline GEMM and Tensor Contraction Performance Analysis on Apple M3

Date: 2026-12-02.
Reviewed revision: `main` (`8734eced`, immediately following PR `!7`).
Benchmarks analyzed: `benchmarks/gemm.cpp` and `benchmarks/tensor_contraction.cpp` (run via M3 cache-sized tile variants of the exact same pure-`std::mdspan` `ikj` kernels).

## Summary

This note documents a performance and AArch64 assembly analysis of the simplified
`ikj` GEMM and batched 3D tensor contraction baselines introduced in `!7`, measured
on 4 Apple M3 performance cores with GCC 16.2.0.

The main findings are:

1. **All non-unrolled `ikj` variants are L1 load/store-port bound at ~40–51 GFlop/s**
   (about 30%–40% of M3's ~130 GFlop/s 4-core FP64 NEON peak), because without
   register blocking the inner loop reloads and stores `C[i, j:j+2]` on every `k`
   iteration. This confirms they serve as clean, realistic pre-microkernel baselines
   ahead of Iai.
2. **Naive traversal of tiled layouts (`N-RTR-*`) collapses to 0.19×–0.26× of `N-R`**
   (`7.3–10.4 GFlop/s`). GCC cannot prove stride-1 contiguity across `j` through
   `layout_rtr::operator()` and falls back to scalar gathers (`ldr d`) + `uzp1`
   packing + scalar scatters (`str d`/`st1`) with per-element bit-shift/mask indexing.
3. **Pure data-layout packing (`LB-RTR-L1`) beats both `N-R` and `LB-R-*` across
   every matrix size in GEMM (`1.18×–1.27×` vs `N-R`, growing to `1.39×` vs
   `LB-R-L1` at `N = 8192`) with *identical* 1-FMLA inner-loop codegen.** Because a
   `64×64` tile occupies 2 contiguous 16 KiB OS pages instead of 64 scattered pages,
   it eliminates TLB thrashing and power-of-two L1D conflict misses as matrices grow
   from 6 MiB (`512`) to 1.5 GiB (`8192`).
4. **Single-level tiling exposes an L1-vs-L2 trade-off:** `LB-RTR-L2` (`256×256`
   tiles, 1.5 MiB working set) overflows M3's 128 KiB L1D by 12× and caps out at
   L2-streaming throughput (~34–38 GFlop/s), though it stays completely flat past L2
   capacity and overtakes `LB-R-*` at `N = 8192` (`1.22×` vs `LB-R-L1`). This
   directly motivates multi-level blocking and recursive tiled layouts (`#26`).
5. **Compile-time static tile extents unlock full SIMD unrolling when `TN <= 32`:**
   In 3D tensor contraction, `LB-RTR-L1` (`L1_TN = 32`, 16 NEON vectors) jumped to
   **80.5 GFlop/s** (`1.54×` vs `N-R`, `2.07×` vs `LB-R-L1`) because GCC 16
   completely unrolled the `j` loop into 16 straight-line `fmla`s and 8 paired
   `ldp q` loads. Neither `LB-R-L1` (dynamic `std::min` bound) nor `LB-RTR-L2` /
   GEMM `LB-RTR-L1` (`TN >= 64`, above GCC's full-unroll threshold) received this
   transformation.

---

## Experimental Setup & Platform Methodology

### Hardware & OS
- **SoC:** Apple M3 (fanless MacBook Air, 16 GiB unified memory, 16 KiB OS page size).
- **Cores:** 4 Performance (P) cores + 4 Efficiency (E) cores.
- **P-core cache hierarchy:**
  - L1D: **128 KiB** per P-core (`hw.perflevel0.l1dcachesize = 131072`).
  - L2: **16 MiB** shared across the 4 P-cores (`hw.perflevel0.l2cachesize = 16777216`,
    i.e., **4 MiB/core** equal share under 4-thread parallel execution).
- **Power / thermal state:** Low Power Mode OFF, browser and heavy background apps
  closed.

### macOS / Apple Silicon Benchmarking Caveats
- **Core placement:** macOS's Mach scheduler does not expose Linux `sched_setaffinity`
  (so `OMP_PROC_BIND` / `OMP_PLACES` are ignored). Work was kept on the 4 P-cores by
  running foreground processes (default/`USER_INITIATED` QoS, Low Power Mode OFF)
  with `OMP_NUM_THREADS=4` and `OMP_WAIT_POLICY=ACTIVE`.
- **Frequency locking:** Apple Silicon does not expose DVFS frequency locking or
  `cpufreq` governors to user space. Stability relies on `nanobench` warmups and
  limiting cumulative thermal soak on the fanless chassis.
- **Hardware counters:** macOS lacks Linux `perf_event_open`, so `nanobench` L1D/LLC
  hardware counter columns are `0`; microarchitectural attribution below is therefore
  backed by static AArch64 assembly inspection and working-set/page-footprint analysis.
- **BLAS omitted:** OpenBLAS was not installed locally, and Apple Accelerate routes
  `cblas_dgemm` to the Apple AMX matrix coprocessor, which is not an apples-to-apples
  comparison against NEON compiler output.

### Compiler & Flags
- **Compiler:** GCC 16.2.0 (`/opt/homebrew/opt/gcc/bin/g++-16`).
- **Flags:** `-std=c++26 -O3 -DNDEBUG -mcpu=native -fopenmp -Wall -Wextra -Wpedantic -Werror -DLAYOUT_TILED_BENCH_ENABLE_OMP`.
- **Kernels:** Identical `naive`, `loop_blocked`, and `loop_blocked_tiled` pure-`std::mdspan`
  `ikj` implementations from `!7` ($C = A \times B$, `alpha = 1.0`, `beta = 0.0`,
  `double`), with tile sizes adjusted from the repo's x86 defaults (48 KiB L1D /
  1.25 MiB L2) to fit Apple M3's caches:
  - **GEMM:**
    - `TILE_L1 = 64` → $3 \times 64^2 \times 8\text{ B} = \mathbf{96\text{ KiB}} \le 128\text{ KiB}$ L1D/core.
    - `TILE_L2 = 256` → $3 \times 256^2 \times 8\text{ B} = \mathbf{1.5\text{ MiB}}$/core ($6\text{ MiB} \le 16\text{ MiB}$ shared L2).
  - **Tensor Contraction** ($C[b,i,j] = \sum_k A[b,i,k] B[b,k,j]$):
    - `L1 = (TB=4, TM=32, TN=32, TK=32)` → $3 \times 4 \times 32^2 \times 8\text{ B} = \mathbf{96\text{ KiB}} \le 128\text{ KiB}$ L1D/core.
    - `L2 = (TB=4, TM=128, TN=128, TK=128)` → $3 \times 4 \times 128^2 \times 8\text{ B} = \mathbf{1.5\text{ MiB}}$/core ($6\text{ MiB} \le 16\text{ MiB}$ shared L2).
- **Epoch budget (thermal management on fanless MBA):**
  - Default 11 epochs for GEMM `512`/`1024` and TC `128`.
  - 5 epochs (`warmup(1)`) for GEMM `2048` and TC `256`.
  - 3 epochs (`warmup(1)`) for GEMM `4096` (LB-only) and TC `384` (LB-only).
  - 2 epochs (`warmup(0)`, all 1.5 GiB pages already faulted by parallel `fill_*`)
    for GEMM `8192` (LB-only).
  - All numerical checks (`-DLAYOUT_TILED_BENCH_ENABLE_CHECKS`) passed before timing.

---

## Results

### GEMM ($2N^3$ FLOPs, 4 P-cores)

| Variant | `512` (6 MiB) GFlop/s (vs `N-R`) | `1024` (24 MiB) GFlop/s (vs `N-R`) | `2048` (96 MiB) GFlop/s (vs `N-R`) | `4096` (384 MiB) GFlop/s (vs `LB-R-L1`) | `8192` (1.5 GiB) GFlop/s (vs `LB-R-L1`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `N-R` | 40.06 (`1.00×`) | 41.28 (`1.00×`) | 37.45 (`1.00×`) | — | — |
| `LB-R-L1` | 41.55 (`1.04×`) | 36.60 (`0.89×`) | 34.84 (`0.93×`) | 31.75 (`1.00×`) | 27.77 (`1.00×`) |
| `LB-R-L2` | 42.25 (`1.05×`) | 41.63 (`1.01×`) | 36.40 (`0.97×`) | 32.54 (`1.02×`) | 29.01 (`1.04×`) |
| `N-RTR-L1` | 10.23 (`0.26×`) | 10.01 (`0.24×`) | 7.30 (`0.19×`) | — | — |
| `N-RTR-L2` | 10.41 (`0.26×`) | 10.38 (`0.25×`) | 9.31 (`0.25×`) | — | — |
| **`LB-RTR-L1`** | **50.98 (`1.27×`)** | **49.63 (`1.20×`)** | **44.07 (`1.18×`)** | **41.91 (`1.32×`)** | **38.60 (`1.39×`)** |
| `LB-RTR-L2` | 48.28 (`1.21×`) | 38.32 (`0.93×`) | 33.89 (`0.91×`) | 33.73 (`1.06×`) | 34.01 (`1.22×`) |

Measurement error (`nanobench` median-relative MAD) stayed under 1% for nearly all
entries (`0.09%` for `LB-RTR-L1` and `0.43%` for `LB-RTR-L2` at `8192`; max `4.2%`
for `LB-R-L1` at `8192` and `4.9%` for `N-R` at `512`).

### Batched 3D Tensor Contraction ($2N^4$ FLOPs, 4 P-cores)

| Variant | `128` (48 MiB) GFlop/s (vs `N-R`) | `256` (384 MiB) GFlop/s (vs `N-R`) | `384` (1.27 GiB) GFlop/s (vs `LB-R-L1`) |
| :--- | ---: | ---: | ---: |
| `N-R` | 52.13 (`1.00×`) | 44.66 (`1.00×`) | — |
| `LB-R-L1` | 41.19 (`0.79×`) | 38.42 (`0.86×`) | 32.13 (`1.00×`) |
| `LB-R-L2` | 42.08 (`0.81×`) | 38.70 (`0.87×`) | 38.50 (`1.20×`) |
| `N-RTR-L1` | 10.18 (`0.20×`) | 9.19 (`0.21×`) | — |
| `N-RTR-L2` | 10.18 (`0.20×`) | 9.12 (`0.20×`) | — |
| **`LB-RTR-L1`** | **80.48 (`1.54×`)** | **67.18 (`1.50×`)** | **66.55 (`2.07×`)** |
| `LB-RTR-L2` | 42.52 (`0.82×`) | 37.24 (`0.83×`) | 36.75 (`1.14×`) |

Measurement error stayed below `2.0%` across all runs (`0.12%` for `LB-RTR-L1` at `384`).

---

## Assembly-Grounded Root-Cause Analysis

Static instruction counts of the generated OpenMP worker functions (`._omp_fn.0`,
GCC 16.2.0 `-O3 -DNDEBUG -mcpu=native -fopenmp`):

| Benchmark | Kernel | Vector `fmla v` | Scalar `fmadd d` | `ldr q` | `ldp q` | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| GEMM | `N-R` | 1 | 1 (tail) | 2 | 0 | Contiguous 2-wide NEON loop + scalar tail |
| GEMM | `LB-R-L1` / `L2` | 1 | 1 (tail) | 2 | 0 | Identical 1-FMLA loop + runtime `min` tail check |
| GEMM | `N-RTR-L1` / `L2` | 1 | 1 (tail) | 4 (`ldr d` gather) | 0 | Scalar gather (`ldr d` + `uzp1`) + scalar scatter (`str d`/`st1`) |
| GEMM | `LB-RTR-L1` / `L2` | 1 | 0 | 2 | 0 | Identical 1-FMLA loop, constant trip count, no scalar tail |
| TC | `N-R`, `LB-R-*`, `LB-RTR-L2` | 1 | 0–1 | 2 | 0 | Same 1-FMLA inner loop |
| TC | `N-RTR-L1` / `L2` | 1 | 1 (tail) | 3 (`ldr d` gather) | 0 | Scalar gather + `uzp1` + scalar scatter |
| TC | **`LB-RTR-L1` (`TN=32`)** | **16** | **0** | **16** | **8** | **Complete `j`-loop unrolling (16 NEON vectors, zero branch)** |

### 1. Why `N-R` and `LB-R-*` plateau around ~40 GFlop/s
For all non-unrolled variants, GCC emits the following 7-instruction inner loop:
```asm
L67:
    ldr   q30, [x2, x0]          ; B[k, j:j+2]
    ldr   q29, [x1, x0]          ; C[i, j:j+2]  (reloaded from L1 every k)
    fmla  v29.2d, v30.2d, v31.2d ; C += a * B
    str   q29, [x1, x0]          ; C[i, j:j+2]  (stored back to L1 every k)
    add   x0, x0, 16
    cmp   x0, 512                ; (dynamic bound register in N-R / LB-R-*)
    bne   L67
```
Without register blocking over `k`, every 4 FP64 FLOPs (one 128-bit NEON `fmla`)
requires 2 vector loads, 1 vector store, and loop control. Execution is therefore
**L1 load/store-port and store-forwarding bound** at ~10–13 GFlop/s per P-core
(~40–50 GFlop/s across 4 P-cores), far below M3's ~130 GFlop/s FP64 FMA peak.

### 2. Why `N-RTR-*` collapses to 0.19×–0.26× of `N-R`
In `naive(layout_rtr)`, the inner `j` loop crosses tile boundaries and evaluates
piecewise-affine tiled offsets `(j >> log2(T)) * tile_stride + (j & (T - 1))`.
Because GCC cannot prove contiguity across `j`, it emits per-element scalar loads
and vector packing/unpacking:
```asm
    ldr   d27, [x4, x5, lsl 3]
    ldr   d30, [x4, x23, lsl 3]
    ldr   d31, [x1, x0]
    ldr   d29, [x1, x3, lsl 3]
    uzp1  v30.2d, v30.2d, v27.2d
    uzp1  v31.2d, v31.2d, v29.2d
    fmla  v31.2d, v30.2d, v25.d[0]
    str   d31, [x1, x0]
    st1   {v31.d}[1], [x5]
```
This reproduces the finding from `design/layout-tiled/indexing-codegen.md` at full
benchmark scale: tiled storage *without* tile-aware traversal severely degrades
performance.

### 3. Why `LB-R-*` underperforms `N-R` at small/medium sizes and degrades at `4096`/`8192`
- **Small/medium sizes (`512`–`2048` GEMM, `128`–`256` TC):** A single full row of
  `B` (`4–16 KiB`) fits comfortably inside M3's 128 KiB L1D. `N-R` streams a single
  uninterrupted `j` loop that the hardware prefetcher tracks effortlessly. `LB-R-L1`
  chops `j` into short `64`-element (or `32`-element) segments with dynamic
  `std::min(y + TN, N)` bounds, adding scalar-tail checks (`cmp x6, x11`) on every
  `k` iteration and disrupting linear stream prefetching.
- **Large sizes (`4096`–`8192` GEMM):** Row strides reach **32 KiB** (2 M3 16 KiB
  pages) at `4096` and **64 KiB** (4 M3 pages) at `8192`. Stepping down a `64`-row
  block of `B` and `C` touches **128 distinct OS pages per tile** and hits
  power-of-two L1D set-associativity conflict misses, driving `LB-R-L1` down by 33%
  (`41.55 → 27.77 GFlop/s`).

### 4. Why `LB-RTR-L1` dominates GEMM everywhere (`1.27×` vs `N-R`, `1.39×` vs `LB-R-L1` at `8192`)
Because `loop_blocked_tiled<64, 64, 64>` compiles to the **exact same 1-FMLA inner
loop** as `LB-R-L1`, its speedup is cleanly isolated to **data layout (automatic
packing)** plus elimination of the scalar tail check:
- Each `64×64` tile is **32 KiB contiguous = 2 OS pages** (vs 64 scattered pages in
  `LB-R-L1` at `N = 8192`), virtually eliminating intra-tile TLB misses.
- Contiguous tiles eliminate power-of-two conflict misses across rows of `A`, `B`,
  and `C` — the 96 KiB working set remains L1D-resident.
- The hardware prefetcher sees clean linear streams across each 32 KiB tile.
- Consequently, across a **256× increase in matrix footprint** (`6 MiB → 1.5 GiB`),
  `LB-RTR-L1` stays between `38.6` and `51.0 GFlop/s` (the mild drop from `41.9` at
  `4096` to `38.6` at `8192` also likely includes minor fanless MBA thermal soak
  during the ~4-minute `8192` run).

### 5. Why `LB-RTR-L1` beats `LB-RTR-L2` everywhere, yet `LB-RTR-L2` catches up at `8192`
- A `256×256` tile is **512 KiB per matrix (1.5 MiB working set)**, overflowing
  M3's 128 KiB L1D by 12×. Across the `i` loop, `tB` is evicted from L1D and
  re-streamed from L2, capping `LB-RTR-L2` at L2-streaming throughput (~34–38 GFlop/s).
- Once matrices exceed M3's 16 MiB shared L2 (`N >= 2048`), `LB-RTR-L2` holds flat
  at `33.9 → 33.7 → 34.0 GFlop/s` all the way to `8192` because its 1.5 MiB tiles
  remain L2-resident and TLB-friendly, overtaking both `LB-R-L1` (`1.22×`) and
  `LB-R-L2` (`1.17×`).
- Single-level tiling therefore forces a choice between L1 hit rate and L2/DRAM
  blocking. On M3, L1 tiles win because the generous 16 MiB L2 passively holds many
  32 KiB tiles; on CPUs with smaller per-core L2s (e.g., 1–2 MiB x86 server cores),
  combining L2 and L1 blocking via **multi-level / recursive tiled layouts (`#26`)**
  or **Iai's hierarchical schedule** captures both benefits simultaneously.

### 6. Why Tensor Contraction `LB-RTR-L1` reached 80.5 GFlop/s (`2.07×` vs `LB-R-L1`)
In `tensor_contraction_m3`, `L1_TN = 32` corresponds to **16 NEON `v2d` vectors**
— at or below GCC 16's complete-unroll threshold. Because `CTile`/`BTile` carry
compile-time static extents `std::extents<size_t, 4, 32, 32>`, GCC completely
unrolled the inner `j` loop into **16 straight-line `fmla`s and 8 paired `ldp q`
loads**, removing inner-loop branch overhead and exposing full out-of-order ILP.

By contrast:
- `LB-R-L1` (also `TN = 32`) used a runtime bound `j_end = std::min(j0 + 32, N)`,
  preventing full unrolling (`1 fmla` per iteration → `32–41 GFlop/s`).
- `LB-RTR-L2` (`L2_TN = 128`, 64 vectors) and GEMM `LB-RTR-L1` (`TILE_L1 = 64`, 32
  vectors) exceeded GCC's full-unroll threshold and stayed at `1 fmla` per iteration.

---

## Implications for Benchmarks, Iai, and Future Work

1. **Watch the `TN = 32` unrolling cliff when comparing baselines:**
   The repository's default `TILE_L1 = 32` in `benchmarks/gemm.cpp` and `L1_TN = 32`
   in `benchmarks/tensor_contraction.cpp` both sit at the `16`-vector boundary (NEON
   `double`: 16 vectors; AVX-512 `double`: 4 vectors), where static tile extents in
   `loop_blocked_tiled` can trigger full compiler unrolling that `loop_blocked`
   (dynamic `std::min` bound) does not get. When reporting layout-only vs
   codegen+layout gains in the manuscript, inspect assembly (or compare against
   `TILE_L1 = 64` as done here) so the two effects are clearly distinguished.
2. **Clear motivation for Iai (`!8`–`!12`):**
   Even with optimal L1-contiguous tiled storage (`LB-RTR-L1`), pure `ikj` loops
   without register blocking top out at ~40–51 GFlop/s (GEMM) and ~67–80 GFlop/s
   (unrolled TC) on 4 M3 P-cores — leaving substantial headroom to the ~130 GFlop/s
   NEON FP64 peak that Iai's register-blocked microkernels target.
3. **Clear motivation for recursive tiled layouts (`#26`):**
   The divergence between `LB-RTR-L1` (best L1 hit rate, smaller L2/TLB span) and
   `LB-RTR-L2` (flat scaling from `2048` to `8192`, L1 thrashing) empirically
   motivates 2-level hierarchical tile layouts (`L2` macro-tiles composed of `L1`
   micro-tiles).
4. **Publication measurements:**
   Re-run on a Linux HPC node with locked CPU frequency (`cpupower`), pinned cores
   (`OMP_PROC_BIND=true`, `OMP_PLACES=cores`), hardware `perf_event` counters
   (`L1D misses`, `LLC misses`, `dTLB`), and a non-AMX BLAS baseline (OpenBLAS /
   MKL) for final manuscript figures.
