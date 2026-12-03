# 3D Stencil Performance Analysis on Apple M3 (`aarch64` NEON)

Date: 2026-12-03.
Reviewed revision: `pr/iai-benchmarks` (`b982a353`, `!12` rebased on `0013db96`).
Benchmark analyzed: `benchmarks/stencil_3d.cpp` (11 aligned `{N, LB, IAI}` + storage variants across 49-point star, 27-point box, and 7-point star stencils).

## Summary

This note documents a performance and AArch64 assembly analysis of the aligned 3D stencil benchmark suite on 4 Apple M3 performance cores with GCC 16.2.0, and contrasts the 49-point star results against prior AVX-512 measurements on an Intel Tiger Lake laptop (including YASK).

The main findings are:

1. **The initial stencil execution policy is too x86/AVX-512-centric, leaving major FP64 NEON throughput on the table:**
   On the 49-point weighted star (`R=8`), **every single variant compiled to 100% scalar FP64 code (`fmla.2d = 0`) under GCC 16 on AArch64**, capping peak performance at **15.38 GFLOP/s** (`IAI-RTR-L1` at `N=256`, `3.36×` vs `N-R`) — less than half of the **32.1–41.8 GFLOP/s** achieved by `IAI+TILED` and **45.1–47.8 GFLOP/s** achieved by YASK on a lower-peak 4-core Intel Tiger Lake AVX-512 laptop.
2. **Compile-time halo splitting in `iai::stencil` unlocks NEON vectorization where hand-written tiled loop blocking fails:**
   On `StarR1` and `Box`, `LB-RTR-L1` / `LB-RTR-L2` suffer an inner-loop branch (`if (has_fast_box && ...)`), forcing GCC 16 into **100% scalar** code (`0` NEON instructions). `IAI-RTR-*` hoists interior vs. halo cuts into compile-time `static_stencil_row_schedule` spans, emitting branchless NEON `.2d` loops (`24–48` `fadd.2d` on 7-point star, `52` `fmla.2d` on 27-point box) and beating `LB-RTR-*` by **`1.86×–3.30×`**.
3. **Physical tiled storage eliminates power-of-two L1D conflict-miss cliffs:**
   On the 27-point box at `N = 256` (256 MiB, where `layout_right`'s plane stride `512 KiB = 32 × 16 KiB` aliases M3's 8-way 128 KiB L1D sets), `N-R` collapses to **10.00 GFLOP/s** and `IAI-R` to **22.20 GFLOP/s**, while **`IAI-RTR-L2`** reaches **50.06 GFLOP/s** (`5.01×` vs `N-R`, `2.26×` vs `IAI-R`). At non-power-of-two `N = 384`, `IAI-R` recovers to **65.30 GFLOP/s** (~50% of M3's 4-core NEON FP64 peak), while `IAI-RTR-L2` holds completely flat at **48.74 GFLOP/s** (-2.6%).
4. **Hardcoded AVX-512 microtile folding (`IAI-RTL-2X4X1`) hurts on AArch64 NEON:**
   `layout_rtl<2, 4, 1>` (8 doubles = 64 B = 512-bit AVX-512 width) paired with `stencil_microtile_policy<Rank>::enabled = false` falls back to the general native piece executor over a 2-element inner run, dropping to **6.4–9.5 GFLOP/s** across all patterns.
5. **Architectural takeaway:**
   Achieving near-SoL stencil codegen portably across x86 (AVX2/AVX-512) and AArch64 (NEON/SVE) requires **(a)** an explicit target machine model / tuning engine selecting vector width, microtile fold shape, register blocking, and cache budgets per architecture, and **(b)** recursive tiled layouts (`#26`) to align cache-level work partitioning with physical storage without forcing a single `8³`-vs-`32³` trade-off. Because upstream Intel YASK is x86-64/Intel-only, solving this in Iai directly strengthens Iai's cross-architecture portability story.

---

## Experimental Setup & Platform Methodology

### Hardware & OS
- **SoC:** Apple M3 (`arm64`, fanless MacBook Air, 16 GiB unified memory, 16 KiB OS page size).
- **Cores:** 4 Performance (P) cores + 4 Efficiency (E) cores.
- **P-core cache hierarchy:**
  - L1D: **128 KiB** per P-core (`8`-way, `16 KiB` per way / set stride).
  - L2: **16 MiB** shared across the 4 P-cores (`4 MiB`/core equal share under 4-thread execution).
- **Runtime environment:** `OMP_NUM_THREADS=4`, `OMP_WAIT_POLICY=ACTIVE`, foreground process (P-core placement via macOS QoS, matching [m3-gemm-tensor-contraction.md](m3-gemm-tensor-contraction.md)).

### Compiler & Benchmark Configuration
- **Compiler:** GCC 16.2.0 (`/opt/homebrew/opt/gcc/bin/g++-16`).
- **Flags:** `-std=c++26 -O3 -DNDEBUG -march=native -fopenmp -Wall -Wextra -Wpedantic -DLAYOUT_TILED_BENCH_ENABLE_OMP` (using libstdc++ C++26 `<mdspan>`).
- **Timing protocol:** `nanobench` with `11` epochs, `50 ms` min epoch time, `3` warmups. All 11 variants passed full numerical validation (`-DLAYOUT_TILED_BENCH_ENABLE_CHECKS=ON`) prior to timing.
- **Layouts & tile sizes:**
  - `R`: `std::layout_right`
  - `RTR-L1`: `layout_rtr<8, 8, 8>` (4 KiB per tile)
  - `RTR-L2`: `layout_rtr<32, 32, 32>` (256 KiB per tile)
  - `RTL-2X4X1`: `layout_rtl<2, 4, 1>` (64 B per microtile; YASK-style 512-bit fold)
- **Active input + output grid footprints (`2 × N³ × 8 B`):**
  - `N = 128`: **32 MiB** (straddling 16 MiB shared L2)
  - `N = 256`: **256 MiB** (DRAM-resident, power-of-two strides)
  - `N = 384`: **864 MiB** (DRAM-resident, non-power-of-two control)
- **Caveats:** As on all Apple Silicon macOS runs, DVFS frequency locking and Linux `perf_event_open` hardware counters are unavailable; microarchitectural attribution below is backed by static AArch64 `objdump` assembly inspection and cache-set/footprint modeling.

---

## Results

### 49-point Weighted Star (`-p star -r 8`, 97 FLOPs/update, 4 P-cores)

| Variant | `128` (32 MiB) GFLOP/s (vs `N-R`) | `256` (256 MiB) GFLOP/s (vs `N-R`) | `384` (864 MiB) GFLOP/s (vs `N-R`) |
| :--- | ---: | ---: | ---: |
| `N-R` | 4.83 (`1.00×`) | 4.58 (`1.00×`) | 4.08 (`1.00×`) |
| `LB-R-L1` | 13.20 (`2.73×`) | 10.67 (`2.33×`) | 11.81 (`2.90×`) |
| `LB-R-L2` | 12.26 (`2.54×`) | 10.17 (`2.22×`) | 10.70 (`2.63×`) |
| `N-RTR-L1` | 10.88 (`2.25×`) | 9.19 (`2.01×`) | 8.52 (`2.09×`) |
| `N-RTR-L2` | 9.45 (`1.95×`) | 5.81 (`1.27×`) | 6.86 (`1.68×`) |
| `LB-RTR-L1` | 11.19 (`2.31×`) | 11.99 (`2.62×`) | 11.55 (`2.83×`) |
| `LB-RTR-L2` | 9.99 (`2.07×`) | 10.14 (`2.21×`) | 9.60 (`2.36×`) |
| `IAI-R` | **14.34 (`2.97×`)** | 10.66 (`2.33×`) | 11.90 (`2.92×`) |
| **`IAI-RTR-L1`** | 13.66 (`2.83×`) | **15.38 (`3.36×`)** | **13.76 (`3.38×`)** |
| `IAI-RTR-L2` | 12.84 (`2.66×`) | 13.24 (`2.89×`) | 12.33 (`3.03×`) |
| `IAI-RTL-2X4X1` | 9.52 (`1.97×`) | 8.25 (`1.80×`) | 6.44 (`1.58×`) |

Measurement error (`nanobench` median-relative MAD) stayed under `1.1%` across all `N = 128` and `N = 256` entries and under `3.1%` at `N = 384` (except `IAI-RTL-2X4X1` at `384`, `17.1%` due to thermal drift at the end of the sweep).

### Cross-Architecture Contrast: 49-point Star vs. Tiger Lake AVX-512

Comparing the `N = 128` and `N = 256` 49-point star results against the earlier 4-core Intel Tiger Lake laptop study (AVX-512, 512-bit vectorization, microtile folding enabled):

| Platform / ISA | Size | `NAIVE` (`N-R`) | `BLOCKING` (`LB-R`) | Best `IAI+TILED` | `YASK` (x86-only) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Tiger Lake (x86 AVX-512)** | `128` | 6.07 GFLOP/s | 6.01 GFLOP/s | **41.37 GFLOP/s** | **45.08 GFLOP/s** |
| **Tiger Lake (x86 AVX-512)** | `256` | 5.50 GFLOP/s | 5.63 GFLOP/s | **32.12 GFLOP/s** | **47.78 GFLOP/s** |
| **Apple M3 (`arm64` NEON)** | `128` | 4.83 GFLOP/s | 13.20 GFLOP/s | 13.66 GFLOP/s (`IAI-RTR-L1`) | N/A (unsupported) |
| **Apple M3 (`arm64` NEON)** | `256` | 4.58 GFLOP/s | 10.67 GFLOP/s | 15.38 GFLOP/s (`IAI-RTR-L1`) | N/A (unsupported) |

Even though Apple M3's 4 P-cores have substantially higher raw FP64 compute (~130 GFLOP/s NEON peak) and memory bandwidth than the Tiger Lake laptop, `IAI+TILED` on M3 reaches less than half of Tiger Lake's throughput on the 49-point stencil because GCC 16 fails to vectorize the 49-point expression on NEON and the folded microtile kernel is neither enabled nor tuned for 128-bit NEON.

### 27-point Box (`-p box`, `R=1`, 53 FLOPs/update, 4 P-cores)

| Variant | `256` (256 MiB, PoT) GFLOP/s (vs `N-R`) | `384` (864 MiB, non-PoT) GFLOP/s (vs `N-R`) |
| :--- | ---: | ---: |
| `N-R` | 10.00 (`1.00×`) | 38.64 (`1.00×`) |
| `LB-R-L1` | 23.90 (`2.39×`) | 44.17 (`1.14×`) |
| `LB-R-L2` | 19.70 (`1.97×`) | 31.77 (`0.82×`) |
| `N-RTR-L1` | 15.81 (`1.58×`) | 15.13 (`0.39×`) |
| `N-RTR-L2` | 16.35 (`1.64×`) | 15.19 (`0.39×`) |
| `LB-RTR-L1` | 21.30 (`2.13×`) | 20.21 (`0.52×`) |
| `LB-RTR-L2` | 26.98 (`2.70×`) | 25.71 (`0.67×`) |
| `IAI-R` | 22.20 (`2.22×`) | **65.30 (`1.69×`)** |
| `IAI-RTR-L1` | 25.87 (`2.59×`) | 25.29 (`0.65×`) |
| **`IAI-RTR-L2`** | **50.06 (`5.01×`)** | 48.74 (`1.26×`) |
| `IAI-RTL-2X4X1` | 8.22 (`0.82×`) | 8.24 (`0.21×`) |

Measurement error stayed below `0.5%` across all `N = 256` runs and below `2.8%` across all `N = 384` runs.

### 7-point Star (`-p star -r 1`, 6 FLOPs/update, memory-BW bound, 4 P-cores)

| Variant | `128` (32 MiB) GLUP/s (vs `N-R`) | `256` (256 MiB) GLUP/s (vs `N-R`) | `384` (864 MiB) GLUP/s (vs `N-R`) |
| :--- | ---: | ---: | ---: |
| `N-R` | 2.60 (`1.00×`) | **2.49 (`1.00×`)** | 2.62 (`1.00×`) |
| `LB-R-L1` | 2.39 (`0.92×`) | 1.89 (`0.76×`) | 1.48 (`0.56×`) |
| `LB-R-L2` | 2.02 (`0.78×`) | 0.98 (`0.39×`) | 1.10 (`0.42×`) |
| `N-RTR-L1` | 1.07 (`0.41×`) | 0.75 (`0.30×`) | 0.73 (`0.28×`) |
| `N-RTR-L2` | 1.11 (`0.43×`) | 0.91 (`0.36×`) | 0.80 (`0.31×`) |
| `LB-RTR-L1` | 1.20 (`0.46×`) | 1.00 (`0.40×`) | 1.07 (`0.41×`) |
| `LB-RTR-L2` | 1.18 (`0.46×`) | 1.03 (`0.42×`) | 1.09 (`0.42×`) |
| `IAI-R` | 2.94 (`1.13×`) | 2.16 (`0.87×`) | **2.79 (`1.07×`)** |
| `IAI-RTR-L1` | 2.61 (`1.00×`) | 1.84 (`0.74×`) | 1.89 (`0.72×`) |
| **`IAI-RTR-L2`** | **3.90 (`1.50×`)** | 2.42 (`0.97×`) | 2.73 (`1.04×`) |
| `IAI-RTL-2X4X1` | 1.11 (`0.43×`) | 0.99 (`0.40×`) | 1.09 (`0.42×`) |

At `N = 384`, `2.79 GLUP/s` corresponds to ~45 GB/s minimum stream traffic (~67 GB/s with write-allocate), effectively saturating 4-P-core DRAM bandwidth.

---

## Assembly-Grounded Root-Cause Analysis

Static instruction counts of the compiled benchmark kernels (`objdump -d -C` on GCC 16.2.0 `-O3 -DNDEBUG -march=native -fopenmp`):

| Pattern | Kernel Family | Vector `fmla.2d` | Vector `fadd.2d` | Scalar `fmadd d` | Scalar `fadd d` | `ldr q` | `ldr d` | Codegen Summary |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **49-pt Star (`R=8`)** | `N-R` | **0** | 0 | 48 | 0 | 2 | 66 | Scalar only (`collapse(3)`) |
| **49-pt Star (`R=8`)** | `LB-R-L1` / `L2` | **0** | 0 | 48 | 0 | 2 | 53–54 | Scalar only despite `#pragma omp simd` |
| **49-pt Star (`R=8`)** | `N-RTR-*` / `LB-RTR-*` | **0** | 0 | 48–144 | 0 | 0 | 52–157 | Scalar only |
| **49-pt Star (`R=8`)** | `IAI-R` | **0** | 0 | 96 | 0 | 3 | 32 | Scalar only (2× unrolled) |
| **49-pt Star (`R=8`)** | `IAI-RTR-L1` / `L2` | **0** | 0 | 48 | 0 | 8 | 16 | Scalar only, branchless tile spans |
| **49-pt Star (`R=8`)** | `IAI-RTL-2X4X1` | **0** | 0 | 48–144 | 0 | 8–9 | 16–73 | Scalar only, short 2-elem inner run |
| **27-pt Box (`R=1`)** | `N-R` / `N-RTR-*` | **0** | 0 | 26–52 | 0 | 0 | 27–54 | Scalar only |
| **27-pt Box (`R=1`)** | `LB-RTR-L1` / `L2` | **0** | 0 | 78 | 0 | 0 | 81 | Scalar only (inner-loop `if` blocks SIMD) |
| **27-pt Box (`R=1`)** | `LB-R-L1` / `L2` | **26** | 0 | 26 | 0 | 27 | 27 | 2-wide NEON loop + scalar tail |
| **27-pt Box (`R=1`)** | `IAI-R` | **26** | 0 | 78 | 0 | 30 | 79 | 2-wide NEON loop, long contiguous runs |
| **27-pt Box (`R=1`)** | `IAI-RTR-L1` / `L2` | **52** | 0 | 78 | 0 | 55 | 37–41 | 2-wide NEON interior + scalar halo fringe |
| **7-pt Star (`R=1`)** | `N-R` / `N-RTR-*` / `LB-RTR-*` | 0 | **0** | 0 | 6–18 | 0 | 7–21 | Scalar only |
| **7-pt Star (`R=1`)** | `LB-R-L1` / `L2` | 0 | **6** | 0 | 6 | 7 | 7 | 2-wide NEON loop + scalar tail |
| **7-pt Star (`R=1`)** | `IAI-R` | 0 | **12** | 0 | 24 | 17 | 28 | 2-wide NEON loop |
| **7-pt Star (`R=1`)** | `IAI-RTR-L1` / `L2` | 0 | **24–48** | 0 | 36 | 30–58 | 44 | 2-wide NEON interior + scalar halo fringe |

### 1. Why Every 49-point Star Variant Failed to Vectorize
In `StarR8`, a single output point evaluates 49 weighted neighbors across 17 `i`-planes, 17 `j`-rows, and 17 `k`-offsets. Under GCC 16 on AArch64 (128-bit NEON, 32 `v` registers), the auto-vectorizer rejects the 49-point expression across **every** implementation — including `LB-R-*` with `#pragma omp simd` and `IAI-*`. With all variants running scalar `fmadd d`, throughput is governed by cache/TLB locality:
- `N-R` streams 17 `i`-planes × 17 `j`-rows concurrently, thrashing L1D/L2 (`4.08–4.83 GFLOP/s`).
- `IAI-RTR-L1` (`8×8×8` = 4 KiB/tile) keeps a tile plus its 6 axial halo tiles (~52 KiB) inside M3's 128 KiB L1D and eliminates per-element tile math via pre-resolved tile origins (`15.38 GFLOP/s` at `256`, `13.76 GFLOP/s` at `384`).
- `IAI-RTR-L2` (`32×32×32` = 256 KiB/tile; ~896 KiB with 6 depth-8 halo faces) overflows M3's 128 KiB L1D by 7×, dropping behind `IAI-RTR-L1` (`13.24` vs `15.38 GFLOP/s`).

### 2. Why `IAI-RTR-*` Beats `LB-RTR-*` by `1.9×–3.3×` on `StarR1` and `Box`
`loop_blocked_tiled` checks `if (has_fast_box && i >= halo && i < Tile - halo && ...)` inside the innermost `k` loop, preventing GCC from vectorizing the loop (`0` NEON ops). `iai::stencil` instead partitions each tile's `k` row at compile time (`static_stencil_row_schedule`) into branchless interior and boundary spans with hoisted source-tile pointers, allowing GCC to emit full NEON `.2d` vector loops for the interior spans (`k = 1..31` on `32³`, `k = 1..7` on `8³`).

### 3. Why `N = 256` vs. `N = 384` Exposes a 2.9× Cliff on `Box`
- On Apple M3, L1D is 128 KiB / 8-way = **16 KiB per way (set stride)**.
- At `N = 256`, `layout_right`'s `i`-plane stride is `256² × 8 B = 512 KiB = 32 × 16 KiB` and its `j`-row stride is `2 KiB` (`1/8` of 16 KiB). The 9 input streams (`3` planes × `3` rows) plus the output stream suffer severe L1D set-associativity conflict misses, pinning `IAI-R` at **22.20 GFLOP/s** and `N-R` at **10.00 GFLOP/s**.
- `IAI-RTR-L2` packs each `32×32×32` tile contiguously (only 3 active `32×32` planes = 24 KiB in L1D for `R=1`), eliminating cross-plane aliasing and holding steady at **50.06 GFLOP/s (`256`)** and **48.74 GFLOP/s (`384`)**.
- At non-power-of-two `N = 384` (`j`-row stride = `3 KiB`, coprime to `16 KiB`), `IAI-R` breaks the conflict-miss cliff and surges to **65.30 GFLOP/s** because it streams long 64-element contiguous NEON rows without per-tile scalar `k`-fringe peel (`IAI-RTR-L2` peels 2 scalar elements per 32-element row; `IAI-RTR-L1` peels 2 per 8 elements — 25% scalar overhead — capping `IAI-RTR-L1` at ~25.5 GFLOP/s).

### 4. Why `IAI-RTL-2X4X1` Underperforms on Apple M3
`layout_rtl<2, 4, 1>` stores 8-double (64 B) folded microtiles designed for AVX-512 explicit vector folding. On Apple M3:
1. `stencil_microtile_policy<Rank>::enabled` defaults to `false`, so `IAI-RTL-2X4X1` falls back to the general native piece executor instead of a folded SIMD microkernel.
2. Even with microtiles enabled, `2×4×1` is sized for 512-bit AVX-512 rather than 128-bit NEON (2 doubles) and leaves an inner contiguous length of only 2 along axis `I`.

---

## Implications for Iai's Architecture & Roadmap

1. **Machine-modeled tuner & vectorization strategy (`design/iai/tuning/engine.md`):**
   Relying on compiler auto-vectorization of large stencil expressions (such as 49-point stars) is brittle across compilers and ISAs — what auto-vectorized or folded cleanly on x86 AVX-512 collapsed to scalar code on GCC 16 AArch64 NEON. Iai needs an explicit machine model (SIMD register width, register count, L1D/L2 sizes and associativity) driving:
   - explicit SIMD packet / microtile emission (or chunked accumulation that stays within target register pressure),
   - architecture-appropriate microtile fold shapes (e.g., NEON-sized or SVE-sized rather than hardcoded 512-bit `<2, 4, 1>`), and
   - target-aware cache block budgets instead of fixed `256 KiB` / `1024 KiB` constants in `stencil_execution_shape`.
2. **Recursive tiled layouts (`#26`) for layout–dispatch alignment:**
   Single-level tiling forced an unavoidable split between `RTR-L1` (`8³`, winning `StarR8` due to L1D capacity, losing `Box`/`StarR1` due to 25% `k`-fringe overhead) and `RTR-L2` (`32³`, winning `Box`/`StarR1` and eliminating PoT aliasing, overflowing L1D on `StarR8`). Recursive / hierarchical tiled layouts allow work distribution (macro-blocks for L2/OpenMP ownership) and inner SIMD/register microtiles (for L1D/vectorization) to match cleanly on any architecture.
3. **Portability advantage over YASK:**
   Upstream Intel YASK is x86-64/Intel-specific and cannot run on `aarch64` (Apple Silicon, Neoverse V2/Grace, Fugaku). Closing the AArch64 NEON/SVE codegen gap via Iai's machine model and recursive tiled layouts delivers portable, near-SoL stencil performance across both x86 and ARM HPC architectures from a single standard C++26 `mdspan` codebase.
