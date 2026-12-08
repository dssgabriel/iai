# Supercomputer Benchmark Handoff: `md_copy` & `md_map` (Section 3.6.2)

Self-contained execution handoff for an agent tasked with running the
`iai::md_copy` and `iai::md_map` benchmarks on a supercomputer node
(**4× NVIDIA Grace** or **2× AMD EPYC Turin**) for **Section 3.6.2 (Pointwise
operations and layout conversions)** of Chapter 3.

---

## 1. Target Node Profiles & Sizing Rule

| Parameter | 4× NVIDIA Grace (Neoverse V2) | 2× AMD EPYC Turin (Zen 5, 9005) |
| --- | --- | --- |
| Sockets / NUMA domains | 4 sockets (4 NUMA domains) | 2 sockets (2–8 NUMA domains depending on NPS1/2/4) |
| Cores | 4 × 72 = **288 cores** (no SMT) | 2 × 128–192 = **256–384 physical cores** (1 thread/core) |
| SIMD ISA (FP64) | Arm SVE 128-bit (2× FP64) | AVX-512 512-bit (8× FP64) |
| L1D / L2 per core | 64 KiB / 1 MiB | 48 KiB / 1 MiB |
| **Aggregate LLC (L3)** | 4 × 114 MiB = **456 MiB** | 2 × 384–512 MiB = **768–1024 MiB** |
| DRAM Bandwidth (node) | ~1.8–2.0 TB/s (LPDDR5X) | ~0.9–1.2 TB/s (24-ch DDR5) |

> **Critical Sizing Rule:** Laptop sizes (`3072²`, `192³`) fit entirely inside a
> Grace or Turin L3 cache. True **DRAM streaming** runs MUST use working sets
> **≥ 4× active LLC** (`≥ 2 GiB` on 1 socket; `≥ 4–8 GiB` on full node).

---

## 2. Environment Capture & Build Protocol

Run inside an **exclusive node allocation** (`--exclusive`, single job per node,
strictly sequential benchmark invocations).

### 2.1 Capture Node Metadata
```bash
OUT_DIR="results/md_map_copy_$(hostname)_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
{
  echo "=== GIT ==="; git rev-parse HEAD; git status --short
  echo "=== HOST ==="; uname -a; lscpu; numactl --hardware
  echo "=== COMPILER ==="; $CXX --version
  echo "=== ENV ==="; env | grep -E 'SLURM|OMP' || true
} > "$OUT_DIR/metadata.txt"
```

### 2.2 Build Checks & Timed Binaries
Use **GCC ≥ 15** (preferred for C++26 `<mdspan>` + `<submdspan>`) or **Clang ≥ 20**
(pass `-DIAI_ENABLE_KOKKOS_MDSPAN=ON` if the standard library lacks `<submdspan>`).
`benchmarks/CMakeLists.txt` already passes `-march=native`.

```bash
# 1. Correctness preflight build
cmake -G "Ninja Multi-Config" -B build/sc-checks \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_CHECKS=ON
cmake --build build/sc-checks --config Release \
  --target layout_tiled.benchmarks.md_copy layout_tiled.benchmarks.md_map

# 2. Timed production build
cmake -G "Ninja Multi-Config" -B build/sc-timed \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_CHECKS=OFF
cmake --build build/sc-timed --config Release \
  --target layout_tiled.benchmarks.md_copy layout_tiled.benchmarks.md_map
```

### 2.3 Mandatory Preflight Verification (Abort on Any Failure)
```bash
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.md_copy -n 192 -d 32
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.md_map -n 192 -d 32
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.md_copy -m 192 -n 384 -k transpose
```

---

## 3. Threading & NUMA Regimes

Both binaries allocate with `MemorySlice` (anonymous `mmap`, OS first-touch
initialized in parallel OpenMP loops). Run three thread/NUMA regimes:

```bash
# Single core (isolates instruction overhead, div/mod, SIMD vectorization)
RUN_1C="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores"

# Single socket / 1 NUMA domain (primary comparison; eliminates cross-socket traffic)
#   Grace: S1=72 | Turin: S1=<cores_per_socket, e.g. 128 or 192>
RUN_1S="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=$S1 OMP_PROC_BIND=close OMP_PLACES=cores"

# Full node (multi-socket scaling and NUMA first-touch validation)
#   Grace: FN=288 | Turin: FN=<total_physical_cores>
RUN_FN="env OMP_NUM_THREADS=$FN OMP_PROC_BIND=spread OMP_PLACES=cores"
```

---

## 4. Benchmark Matrix & Commands

**Divisibility constraints:**
- 2D kernels: `N % 64 == 0` (`N % 24 == 0` additionally required for `retile`).
- 3D kernels: `D % 8 == 0` (and `D >= 4` for `halo3d` / `subdomain3d`).

### 4.1 Working-Set Sizes

| Regime | 4× NVIDIA Grace | 2× AMD EPYC Turin |
| --- | --- | --- |
| **L3-resident** (`RUN_1C`, `RUN_1S`) | `N2D=2048` (64–96 MiB), `N3D=128` (32–64 MiB) | `N2D=4096` (256–384 MiB), `N3D=192` (108–216 MiB) |
| **DRAM-streaming, 1 socket** (`RUN_1S`) | `N2D=12288` (2.25–3.38 GiB), `N3D=512` (2–4 GiB) | `N2D=16384` (4–6 GiB), `N3D=512` (2–4 GiB) |
| **DRAM-streaming, full node** (`RUN_FN`) | `N2D=16384` & `24576` (4–13.5 GiB), `N3D=640` (3.9–7.8 GiB) | `N2D=16384` & `24576` (4–13.5 GiB), `N3D=640` (3.9–7.8 GiB) |

### 4.2 Core Manuscript Benchmarks (4 Selected Benchmarks for Section 3.6.2)

Execute for each `(TAG, RUN, N2D, N3D)` tuple:

```bash
BIN=build/sc-timed/benchmarks/Release

# 1. dense + pack2d + pack3d (STREAM Copy ceiling & GEMM/stencil conversion amortization)
$RUN $BIN/layout_tiled.benchmarks.md_copy -k dense  -n $N2D -o "$OUT_DIR/md_copy_${TAG}.csv"
$RUN $BIN/layout_tiled.benchmarks.md_copy -k pack2d -n $N2D -o "$OUT_DIR/md_copy_${TAG}.csv"
$RUN $BIN/layout_tiled.benchmarks.md_copy -k pack3d -d $N3D -o "$OUT_DIR/md_copy_${TAG}.csv"

# 2. transpose (power-of-two conflict test + non-power-of-two control)
$RUN $BIN/layout_tiled.benchmarks.md_copy -k transpose -n 16384 -o "$OUT_DIR/md_copy_${TAG}.csv"
$RUN $BIN/layout_tiled.benchmarks.md_copy -k transpose -n 12288 -o "$OUT_DIR/md_copy_${TAG}.csv"

# 3. broadcast (C(i,j) = A(i,j)*scale(j) + bias(i) across R, rtr, rtl, ltl, mixed)
$RUN $BIN/layout_tiled.benchmarks.md_map  -k broadcast -n $N2D -o "$OUT_DIR/md_map_${TAG}.csv"

# 4. halo3d & subdomain3d (unaligned 3D submdspan interior & halo pack -> Ch. 4 bridge)
$RUN $BIN/layout_tiled.benchmarks.md_copy -k halo3d      -d $N3D -o "$OUT_DIR/md_copy_${TAG}.csv"
$RUN $BIN/layout_tiled.benchmarks.md_map  -k subdomain3d -d $N3D -o "$OUT_DIR/md_map_${TAG}.csv"
```

### 4.3 Supporting Kernels (Run Once at `RUN_1S` DRAM for Completeness)
```bash
$RUN_1S $BIN/layout_tiled.benchmarks.md_copy -k retile  -n 12288 -o "$OUT_DIR/md_copy_extra_1s.csv"
$RUN_1S $BIN/layout_tiled.benchmarks.md_copy -k perm3d  -d 512   -o "$OUT_DIR/md_copy_extra_1s.csv"
$RUN_1S $BIN/layout_tiled.benchmarks.md_map  -k triad   -n 12288 -o "$OUT_DIR/md_map_extra_1s.csv"
$RUN_1S $BIN/layout_tiled.benchmarks.md_map  -k compute -n 12288 -o "$OUT_DIR/md_map_extra_1s.csv"
```

---

## 5. Derived Metrics, Interpretation & Escalation Gates

### Metrics to Compute from CSV
- Each nanobench CSV `title` embeds exact useful bytes as `(<BYTES>B)`.
- **`useful_GB/s = BYTES / elapsed / 1e9`** (use the `elapsed` column, which is median seconds per invocation).
- **`% ceiling = useful_GB/s / baseline_GB/s`** (where the first variant in each kernel is `STREAM-COPY`, `STREAM-TRIAD`, or `FLAT-VEC`).
- Record nanobench `error %` (median absolute deviation) and flag any row `> 3%`.

### Expected Roofline Caveats to Document
- Ordinary cached DRAM stores incur **write-allocate (read-for-ownership)**
  traffic (3 DRAM streams for 2 useful streams). Out-of-place DRAM transposes
  and permutations therefore naturally cap around **40–65% of `STREAM-COPY`**
  without architecture-specific non-temporal streaming stores (`vmovntpd`/`stnp`)
  and ISA transpose intrinsics.
- Record whether `IAI-TR-RTR` eliminates power-of-two conflict misses relative
  to `N-TR-R` and `HB-TR-R` at `16384²`.

### Stop / Escalate Immediately If
- Any `sc-checks` binary fails.
- 1-socket `STREAM-COPY` DRAM bandwidth is `< 60%` of advertised socket memory
  bandwidth (check NUMA binding, NPS mode, and clock governor).
- `dense` `IAI-R` or `IAI-RTR` falls below `85%` of `STREAM-COPY`.
- `broadcast` `IAI-R` falls below `80%` of `STREAM-COPY` or `IAI-RTR` fails to
  beat `N-RTR` by at least 2×.

### Deliverables
Return `<OUT_DIR>/metadata.txt`, all raw `.csv` files, and `<OUT_DIR>/summary.md`
with per-kernel Markdown tables (`1C`, `1S`, `FN`, L3 vs. DRAM) and any flagged
anomalies.
