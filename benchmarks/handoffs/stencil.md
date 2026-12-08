# Supercomputer Benchmark Handoff: `stencil` — Selected 3 Flagship Stencils (Section 3.6.4 / 3.6.5)

Self-contained execution handoff for an agent tasked with running the **three
selected flagship `iai::stencil` benchmarks** on a supercomputer node
(**4× NVIDIA Grace** or **2× AMD EPYC Turin**) for **Section 3.6.4 / 3.6.5
(Stencil computations)** of Chapter 3.

---

## 1. Selected 3 Flagship Stencils & Rationale

Among `stencil_2d` and the four `stencil_3d` patterns, these **three** span
dimensionality, bandwidth vs. reuse intensity, axial vs. diagonal neighbors,
YASK-style vector folding, and unaligned `submdspan` halo interiors with zero
redundancy:

1. **`stencil_3d -p star -r 8` (3D 49-point weighted high-order star stencil):**
   Flagship HPC seismic/acoustic stencil (YASK's canonical workload). Deep
   radius-8 halo stresses multi-tile fringe address recipes, rolling vector
   reuse, `IAI-RTL-2X4X1` (YASK-style vector folding expressed as
   `layout_rtl<2,4,1>`), `IAI-RTR-L2`, and unaligned `IAI-SUBU-RTR-L2`.
2. **`stencil_3d -p box` (3D 27-point compact cube stencil):**
   Stresses dense **off-axis diagonal neighbors** `(±1, ±1, ±1)` where affine
   traversals touch 9 strided lines per output row, directly showcasing 3D
   physical-tile spatial locality across all 27 neighbors.
3. **`stencil_2d -d 1` (2D 5-point cross stencil):**
   Provides the clean **bandwidth-bound 2D baseline** contrasting against the
   two reuse-rich 3D stencils, showing `IAI-R` matching hand-blocked affine
   storage and `IAI-RTR` / `IAI-SUBU-RTR` sustaining memory bandwidth without
   tiled-indexing penalty.

*(Optional single-size opaque-updater check on 1 socket: `stencil_3d -p
nonlinear -n 384`, confirming nonlinear opaque callbacks pay no special-case
penalty.)*

---

## 2. Target Node Profiles & Sizing Rule

| Parameter | 4× NVIDIA Grace (Neoverse V2) | 2× AMD EPYC Turin (Zen 5, 9005) |
| --- | --- | --- |
| Sockets / NUMA domains | 4 sockets (4 NUMA domains) | 2 sockets (2–8 NUMA domains) |
| Cores | 4 × 72 = **288 cores** (no SMT) | 2 × 128–192 = **256–384 physical cores** (1 thread/core) |
| SIMD ISA (FP64) | Arm SVE 128-bit (2× FP64) | AVX-512 512-bit (8× FP64) |
| **Aggregate LLC (L3)** | 4 × 114 MiB = **456 MiB** | 2 × 384–512 MiB = **768–1024 MiB** |
| DRAM Bandwidth (node) | ~1.8–2.0 TB/s (LPDDR5X) | ~0.9–1.2 TB/s (24-ch DDR5) |

> **Memory & LLC Note:** `stencil_3d` allocates ~8–10 arrays simultaneously
> (different layouts and padded `submdspan` buffers), so peak RAM is roughly
> `10 × N³ × 8 B` (`N = 512` ≈ 10 GiB RAM; `N = 640` ≈ 20 GiB RAM; `N = 768` ≈
> 36 GiB RAM—all fit comfortably on Grace/Turin nodes). A single input+output
> pair exceeds 1-socket LLC at `N ≥ 384` (864 MiB) on Grace and `N ≥ 512`
> (2 GiB) on Turin.

---

## 3. Environment Capture & Build Protocol

Run inside an **exclusive node allocation** (`--exclusive`, single job per node,
strictly sequential benchmark invocations).

### 3.1 Capture Node Metadata
```bash
OUT_DIR="results/stencil_$(hostname)_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
{
  echo "=== GIT ==="; git rev-parse HEAD; git status --short
  echo "=== HOST ==="; uname -a; lscpu; numactl --hardware
  echo "=== COMPILER ==="; $CXX --version
  echo "=== ENV ==="; env | grep -E 'SLURM|OMP' || true
} > "$OUT_DIR/metadata.txt"
```

### 3.2 Build Checks & Timed Binaries
Use **GCC ≥ 15** (preferred for C++26 `<mdspan>` + `<submdspan>`) or **Clang ≥ 20**
(pass `-DIAI_ENABLE_KOKKOS_MDSPAN=ON` if needed). `benchmarks/CMakeLists.txt`
already passes `-march=native`.

```bash
# 1. Correctness preflight build
cmake -G "Ninja Multi-Config" -B build/sc-checks \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_CHECKS=ON
cmake --build build/sc-checks --config Release \
  --target layout_tiled.benchmarks.stencil_2d layout_tiled.benchmarks.stencil_3d

# 2. Timed production build
cmake -G "Ninja Multi-Config" -B build/sc-timed \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_CHECKS=OFF
cmake --build build/sc-timed --config Release \
  --target layout_tiled.benchmarks.stencil_2d layout_tiled.benchmarks.stencil_3d
```

### 3.3 Mandatory Preflight Verification (Abort on Any Failure)
```bash
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.stencil_2d -n 512
for pat in "star -r 8" "box" "nonlinear"; do
  OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
    ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.stencil_3d -n 64 -p $pat
done
```

---

## 4. Threading & NUMA Regimes

```bash
# Single core (isolates vectorization, microtile reuse, and fringe codegen)
RUN_1C="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores"

# Single socket / 1 NUMA domain (primary evaluation)
#   Grace: S1=72 | Turin: S1=<cores_per_socket, e.g. 128 or 192>
RUN_1S="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=$S1 OMP_PROC_BIND=close OMP_PLACES=cores"

# Full node (multi-socket scaling)
#   Grace: FN=288 | Turin: FN=<total_physical_cores>
RUN_FN="env OMP_NUM_THREADS=$FN OMP_PROC_BIND=spread OMP_PLACES=cores"
```

---

## 5. Benchmark Matrix & Commands

```bash
BIN=build/sc-timed/benchmarks/Release
```

### 5.1 Divisibility & Problem-Size Sweeps
- **`stencil_3d`** (requires `N % 32 == 0` and `2 * radius * delta < N`):
  - `RUN_1C`: `N = 128, 256`
  - `RUN_1S`: `N = 128, 256, 384, 512`
  - `RUN_FN`: `N = 256, 384, 512, 640` (and `768` if walltime permits)
- **`stencil_2d`** (requires `N % 256 == 0`):
  - `RUN_1C`: `N = 2048, 4096, 8192`
  - `RUN_1S`: `N = 2048, 4096, 8192, 16384`
  - `RUN_FN`: `N = 4096, 8192, 16384, 24576`

### 5.2 Commands
```bash
# 1. 3D 49-pt star (radius 8)
for N in $S3D_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.stencil_3d -p star -r 8 -n $N \
    -o "$OUT_DIR/stencil3d_star_r8_${TAG}.csv"
done

# 2. 3D 27-pt box (radius 1)
for N in $S3D_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.stencil_3d -p box -n $N \
    -o "$OUT_DIR/stencil3d_box_${TAG}.csv"
done

# 3. 2D 5-pt cross (delta 1)
for N in $S2D_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.stencil_2d -d 1 -n $N \
    -o "$OUT_DIR/stencil2d_${TAG}.csv"
done

# Optional opaque-updater check (once at RUN_1S)
$RUN_1S $BIN/layout_tiled.benchmarks.stencil_3d -p nonlinear -n 384 \
  -o "$OUT_DIR/stencil3d_nonlinear_1s.csv"
```

> **Walltime control for large 3D grids (`N ≥ 512`):** Naive tiled loops
> (`N-RTR-L1`, `N-RTR-L2`) can dominate runtime at `N = 640/768`. If walltime is
> tight at `N ≥ 512`, pass `-i` to run the key manuscript variants explicitly:
> `N-R`, `LB-R-L2`, `LB-RTR-L2`, `SUB-RTR-L2`, `IAI-R`, `IAI-RTR-L2`,
> `IAI-RTL-2X4X1` *(3D only)*, `IAI-SUBA-RTR-L2`, `IAI-SUBU-RTR-L2`.

---

## 6. Derived Metrics, Interpretation & Escalation Gates

### Metrics to Compute from CSV
- **Throughput (`GLUPS` — billion lattice updates/s):**
  - `stencil_2d` (`D = 1`): `(N - 2)^2 / elapsed / 1e9`
  - `stencil_3d -p box` (`r = 1`): `(N - 2)^3 / elapsed / 1e9`
  - `stencil_3d -p star -r 8` (`r = 8`): `(N - 16)^3 / elapsed / 1e9`
- **Minimum effective memory bandwidth (`GB/s`):**
  `2 * interior_cells * 8 / elapsed / 1e9` (assumes ideal temporal reuse: 1 read
  + 1 write stream; compare directly against `STREAM-COPY` from Suite 1).
- **Key comparisons to tabulate:**
  - `IAI-R` vs. `N-R` and `LB-R-L2` (layout-aware execution on standard storage),
  - `IAI-RTR-L2` & `IAI-RTL-2X4X1` vs. `LB-RTR-L2` & `SUB-RTR-L2` (native tiled
    & YASK-style folded storage),
  - `IAI-SUBA-RTR-L2` & `IAI-SUBU-RTR-L2` vs. `IAI-RTR-L2` (zero/minimal
    overhead of aligned and unaligned `layout_tiled_strided` `submdspan` views).

### Stop / Escalate Immediately If
- Any `sc-checks` binary fails.
- On `stencil_3d -p star -r 8` (`N ≥ 384`), `IAI-RTR-L2` or `IAI-RTL-2X4X1`
  trails `N-R` (inspect `IAI_ALWAYS_INLINE_ATTR` / SIMD width detection in
  `include/iai/detail/stencil_microtile.hpp` for the target ISA).
- `IAI-SUBU-RTR-L2` trails `IAI-RTR-L2` by more than ~15–20% on large grids
  (`N ≥ 384`), which would indicate an unaligned peel/body/remainder regression.
- Any timed row shows nanobench median dispersion `error % > 3%`.

### Deliverables
Return `<OUT_DIR>/metadata.txt`, all raw `.csv` files (`1C`, `1S`, `FN`), and
`<OUT_DIR>/summary.md` with derived `GLUPS`, effective `GB/s`, `% of
STREAM-COPY`, variant speedups, and scaling (`1C → 1S → FN`).
