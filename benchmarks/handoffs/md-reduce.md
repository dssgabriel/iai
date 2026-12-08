# Supercomputer Benchmark Handoff: `md_reduce` — GEMV, GEMM & Batched TC (Section 3.6.3)

Self-contained execution handoff for an agent tasked with running the
`iai::md_reduce` benchmarks (**GEMV**, **GEMM**, and **batched 3D tensor
contraction**) on a supercomputer node (**4× NVIDIA Grace** or **2× AMD EPYC
Turin**) for **Section 3.6.3 (Matrix products and tensor contractions)** of
Chapter 3.

---

## 1. Target Node Profiles & Hardware Ceilings

| Parameter | 4× NVIDIA Grace (Neoverse V2) | 2× AMD EPYC Turin (Zen 5, 9005) |
| --- | --- | --- |
| Sockets / NUMA domains | 4 sockets (4 NUMA domains) | 2 sockets (2–8 NUMA domains depending on NPS1/2/4) |
| Cores | 4 × 72 = **288 cores** (no SMT) | 2 × 128–192 = **256–384 physical cores** (1 thread/core) |
| SIMD ISA (FP64) | Arm SVE 128-bit (2× FP64, 2× FMA = **4 FLOP/cycle/core**) | AVX-512 512-bit (8× FP64, 2× FMA = **16 FLOP/cycle/core**) |
| L1D / L2 per core | 64 KiB / 1 MiB | 48 KiB / 1 MiB |
| **Aggregate LLC (L3)** | 4 × 114 MiB = **456 MiB** | 2 × 384–512 MiB = **768–1024 MiB** |
| DRAM Bandwidth (node) | ~1.8–2.0 TB/s (LPDDR5X) | ~0.9–1.2 TB/s (24-ch DDR5) |
| Preferred Vendor BLAS | **NVPL BLAS** or **ArmPL** (fallback: OpenBLAS) | **AOCL-BLIS** (fallback: OpenBLAS Zen5) |

Record the exact sustained core clock frequency (GHz) during a heavy compute run
so theoretical FP64 peak (`cores × FLOP_per_cycle × clock_GHz`) is accurate.

---

## 2. Environment Capture & Build Protocol

Run inside an **exclusive node allocation** (`--exclusive`, single job per node,
strictly sequential benchmark invocations).

### 2.1 Capture Node & BLAS Metadata
```bash
OUT_DIR="results/md_reduce_$(hostname)_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
{
  echo "=== GIT ==="; git rev-parse HEAD; git status --short
  echo "=== HOST ==="; uname -a; lscpu; numactl --hardware
  echo "=== COMPILER ==="; $CXX --version
  echo "=== BLAS ==="; ldd build/sc-timed/benchmarks/Release/layout_tiled.benchmarks.gemm 2>/dev/null || true
  echo "=== ENV ==="; env | grep -E 'SLURM|OMP|BLAS|BLIS|MKL|ARMPL|NVPL' || true
} > "$OUT_DIR/metadata.txt"
```

### 2.2 Build Checks & Timed Binaries
Use **GCC ≥ 15** (preferred for C++26 `<mdspan>` + `<submdspan>`) or **Clang ≥ 20**
(pass `-DIAI_ENABLE_KOKKOS_MDSPAN=ON` if needed). Link the node's vendor BLAS
so `BLAS-L` (GEMV) and `BLAS-R` (GEMM) represent the real SOTA ceiling.

```bash
# 1. Correctness preflight build
cmake -G "Ninja Multi-Config" -B build/sc-checks \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_BLAS=ON \
  -DIAI_BENCH_ENABLE_CHECKS=ON
cmake --build build/sc-checks --config Release \
  --target layout_tiled.benchmarks.gemv layout_tiled.benchmarks.gemm layout_tiled.benchmarks.tensor_contraction

# 2. Timed production build (default GEMM tiles: 64x32x64)
cmake -G "Ninja Multi-Config" -B build/sc-timed \
  -DCMAKE_CXX_COMPILER=$CXX \
  -DIAI_ENABLE_KOKKOS_MDSPAN=OFF \
  -DIAI_BUILD_BENCHMARKS=ON \
  -DIAI_BENCH_ENABLE_OMP=ON \
  -DIAI_BENCH_ENABLE_BLAS=ON \
  -DIAI_BENCH_ENABLE_CHECKS=OFF
cmake --build build/sc-timed --config Release \
  --target layout_tiled.benchmarks.gemv layout_tiled.benchmarks.gemm layout_tiled.benchmarks.tensor_contraction
```

> **Optional Turin AVX-512 GEMM tile check:** On 512-bit AVX-512 (8× FP64), also
> test a second GEMM build directory (`build/sc-timed-gemm64`) with
> `-DIAI_BENCH_GEMM_TILE_I=64 -DIAI_BENCH_GEMM_TILE_J=64 -DIAI_BENCH_GEMM_TILE_K=64`
> to compare `64×32×64` vs. `64×64×64`.

Confirm CMake logs print `Enabling BLAS for gemm benchmark` and `Enabling BLAS
for gemv benchmark` (and re-run `ldd` into `metadata.txt` after building).

### 2.3 Mandatory Preflight Verification (Abort on Any Failure)
```bash
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  OPENBLAS_NUM_THREADS=16 BLIS_NUM_THREADS=16 ARMPL_NUM_THREADS=16 \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.gemv -n 512
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  OPENBLAS_NUM_THREADS=16 BLIS_NUM_THREADS=16 ARMPL_NUM_THREADS=16 \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.gemm -n 256
OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/sc-checks/benchmarks/Release/layout_tiled.benchmarks.tensor_contraction -n 128
```

---

## 3. Threading & NUMA Regimes

Always synchronize BLAS thread counts with `OMP_NUM_THREADS` and check stderr
for `OpenBLAS threads: ...` (or vendor equivalent) to guarantee fair comparison:

```bash
# Single core (isolates register-fragment micro-kernel & FP64 SoL)
RUN_1C="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 ARMPL_NUM_THREADS=1 NVPL_BLAS_NUM_THREADS=1"

# Single socket / 1 NUMA domain (primary evaluation)
#   Grace: S1=72 | Turin: S1=<cores_per_socket, e.g. 128 or 192>
RUN_1S="numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=$S1 OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=$S1 BLIS_NUM_THREADS=$S1 ARMPL_NUM_THREADS=$S1 NVPL_BLAS_NUM_THREADS=$S1"

# Full node (multi-socket scaling)
#   Grace: FN=288 | Turin: FN=<total_physical_cores>
RUN_FN="env OMP_NUM_THREADS=$FN OMP_PROC_BIND=spread OMP_PLACES=cores OPENBLAS_NUM_THREADS=$FN BLIS_NUM_THREADS=$FN ARMPL_NUM_THREADS=$FN NVPL_BLAS_NUM_THREADS=$FN"
```

---

## 4. Benchmark Matrix & Commands

```bash
BIN=build/sc-timed/benchmarks/Release
```

### 4.1 GEMV (`benchmarks/gemv.cpp`) — Bandwidth-Bound Reduction
- **Layout:** `layout_rtl<8, 128>` (`N % 128 == 0`).
- **Variants:** `N-L`, `LB-L` (automatically run for `N <= 8192`), `LB-RTL`,
  `SUB-RTL`, `IAI-RTL`, `BLAS-L`.
- **Size sweep:**
  - `RUN_1C`: `N = 2048, 4096, 8192, 16384`
  - `RUN_1S`: `N = 2048, 4096, 8192, 16384, 24576` (`24576² = 4.5 GiB`, true DRAM)
  - `RUN_FN`: `N = 8192, 16384, 24576, 32768` (`32768² = 8 GiB`, full-node DRAM)
```bash
for N in $GEMV_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.gemv -n $N -o "$OUT_DIR/gemv_${TAG}.csv"
done
```
- **Metrics:**
  - Effective bandwidth: `(N*N + 2*N) * 8 / elapsed / 1e9` (`GB/s`, compare to
    `STREAM-COPY` from Suite 1).
  - Throughput: `2 * N^2 / elapsed / 1e9` (`GFLOP/s`), `% of BLAS-L`.

### 4.2 GEMM (`benchmarks/gemm.cpp`) — Compute-Bound Reduction
- **Layout:** `layout_rtr<TILE_I, TILE_J>` / `<TILE_I, TILE_K>` / `<TILE_K, TILE_J>`
  (default `64×32×64`, requires `N % 64 == 0`).
- **Variants:** `N-R` (`N <= 4096`), `BLAS-R`, `LB-R` (`N <= 4096`), `LB-RTR`,
  `SUB-RTR`, `IAI-RTR`.
- **Size sweep:**
  - `RUN_1C`: `N = 512, 1024, 2048` (skip `N > 2048` on 1 core unless filtering
    out `naive` via `-i`).
  - `RUN_1S`: `N = 512, 1024, 2048, 4096, 8192`
  - `RUN_FN`: `N = 2048, 4096, 8192, 12288` (`12288`: 3.69 TFLOP, 3.4 GiB total)
```bash
for N in $GEMM_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.gemm -n $N -o "$OUT_DIR/gemm_${TAG}.csv"
done
```
*(If `N=4096` `N-R` takes too long on `RUN_1S`, run `-i blas`, `-i lb`, `-i dt`,
`-i sub-rtr`, `-i iai` individually and append to the same CSV.)*
- **Metrics:** `2 * N^3 / elapsed / 1e9` (`GFLOP/s`), `% of BLAS-R`, and `% of
  hardware FP64 Peak`.

### 4.3 Batched 3D Tensor Contraction (`benchmarks/tensor_contraction.cpp`)
- **Operation:** `C[b,i,j] = sum_k A[b,i,k] * B[b,k,j]` (`N × N × N`,
  `2 * N^4` FLOPs, `3 * N^3 * 8 B` total storage).
- **Divisibility:** `N % 64 == 0` (`N % 32 == 0` for `--l1-only`).
- **Variants:** `N-R` (`N <= 256`), `LB-R-L1`, `LB-R-L2`, `LB-RTR-L1`,
  `SUB-RTR-L1`, `LB-RTR-L2`, `LB-RTR-BATCH1`, `SUB-RTR-L2`, `SUB-RTR-BATCH1`,
  `IAI-RTR-L2`, `IAI-RTR-BATCH1`.
- **Size sweep (watch `O(N⁴)` compute cost!):**
  - `RUN_1C`: `N = 64, 128, 256` (`256`: 8.6 GFLOP, 384 MiB)
  - `RUN_1S`: `N = 128, 256, 384, 512` (`512`: 137 GFLOP, 3.0 GiB)
  - `RUN_FN`: `N = 256, 384, 512, 640, 768` (`768`: 696 GFLOP, 10.1 GiB)
```bash
for N in $TC_SIZES; do
  $RUN $BIN/layout_tiled.benchmarks.tensor_contraction -n $N -o "$OUT_DIR/tc_${TAG}.csv"
done
```
- **Metrics:** `2 * N^4 / elapsed / 1e9` (`GFLOP/s`), `% of hardware FP64 Peak`,
  and speedups of `IAI-RTR-L2` & `IAI-RTR-BATCH1` over `LB-R-L2`, `LB-RTR-L2`,
  and `SUB-RTR-L2`.

---

## 5. Acceptance Checks & Escalation Triggers

### Stop / Escalate Immediately If
- Any `sc-checks` binary exits non-zero.
- `BLAS-R` or `BLAS-L` does not scale from `1C → 1S` (usually means single-thread
  BLAS library or mismatched `OPENBLAS_NUM_THREADS`/`BLIS_NUM_THREADS`/OpenMP
  nesting collision).
- On `RUN_1C` GEMM (`N=1024`/`2048`), `IAI-RTR` achieves `< 50%` of hardware
  1-core FP64 peak (capture disassembly of the hot register-fragment loop with
  `objdump -d` to check FMA/SVE/AVX-512 emission).
- Any timed row shows nanobench median dispersion `error % > 3%`.

### Deliverables
Return `<OUT_DIR>/metadata.txt`, all raw `.csv` files (`1C`, `1S`, `FN`), and
`<OUT_DIR>/summary.md` with derived `GB/s` (GEMV), `GFLOP/s` (GEMM/TC), `% of
BLAS`, `% of FP64 Peak`, and scaling ratios (`1C → 1S → FN`).
