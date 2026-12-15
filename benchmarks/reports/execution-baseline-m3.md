# Iai execution baseline on Apple M3

Use [84600b82](https://github.com/dssgabriel/iai/commit/84600b82f73c19152497b3bb4e6acd93dcfd93d8)
as the fixed reference for [the execution refactor](https://github.com/dssgabriel/iai/issues/60).
This is the head of PR 2 at measurement time, before the characterization tests.
The [full results](execution-baseline-m3.csv) contain 270 measurements across 186 distinct
combinations of executable, case and implementation, including the comparison kernels.

## Selected measurements

Compare the same implementation across revisions. The table samples tiled paths and
uses the same folded layout across all 3D patterns. Each row gives the median of the
run medians and the median of the within-run MdAPEs.

| Case | Implementation | Median (µs) | MdAPE |
| --- | --- | ---: | ---: |
| GEMV | `IAI-RTL` | 1,996.334 | 2.79% |
| GEMM | `IAI-RTR` | 2,523.792 | 4.57% |
| Tensor contraction | `IAI-RTR-L2` | 5,599.041 | 2.49% |
| Tensor contraction | `IAI-RTR-BATCH1` | 5,502.666 | 1.74% |
| Dense copy | `IAI-RTR` | 21.863 | 0.93% |
| Triad | `IAI-RTR` | 17.332 | 3.52% |
| 2D cross | `IAI-RTR-L1` | 37.464 | 0.20% |
| 3D star R8 | `IAI-RTL-2X4X1` | 4,587.295 | 0.36% |
| 3D star R1 | `IAI-RTL-2X4X1` | 1,071.603 | 1.60% |
| 3D box R1 | `IAI-RTL-2X4X1` | 2,535.935 | 2.28% |
| 3D asymmetric R1 | `IAI-RTL-2X4X1` | 1,423.429 | 1.06% |
| 3D nonlinear R1 | `IAI-RTL-2X4X1` | 1,110.539 | 3.35% |

GEMV and GEMM had first-run MdAPEs of 19.36% and 14.16% for the Iai paths.
We retained those runs and repeated all three reductions four more times.
Tensor contraction with batch size one ranged from 5.15 to 6.57 ms across runs.
Within-run MdAPE alone misses this variation. Repeat noisy comparisons on the same
machine before attributing a difference to a code change.

## Reproduction

Measured on 2026-12-15 on an Apple M3 with four performance and four efficiency cores,
16 GB of memory and macOS 27.2.1 (26B131). The OS chose thread placement.
We used Homebrew Clang 23.1.7 with libomp, CMake 4.5.1 and Ninja 1.13.2.
The two source directories below point to local checkouts of
[Kokkos mdspan](https://github.com/kokkos/mdspan/commit/e632e5d1b5c312f2c2e4cb222591db6a4f75dc57)
and [the nanobench fork](https://github.com/dssgabriel/nanobench/commit/cecfe34774cbc9bcb9b4704824801ab573091a83).
Pin both revisions to avoid changes to the benchmark harness.

```sh
export CXX=/opt/homebrew/opt/llvm/bin/clang++
cmake -G Ninja -S . -B bench -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DIAI_ENABLE_OPENMP=ON \
  -DIAI_BUILD_BENCHMARKS=ON -DFETCHCONTENT_SOURCE_DIR_MDSPAN="$MDSPAN" \
  -DFETCHCONTENT_SOURCE_DIR_NANOBENCH="$NANOBENCH"
cmake --build bench -j4

export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE
unset IAI_PLC_BUDGET IAI_SLC_BUDGET
for b in gemv gemm tensor_contraction stencil_2d stencil_3d md_copy md_map; do
  ./bench/benchmarks/layout_tiled.benchmarks.$b > "$b.csv"
done
for p in star box asymmetric nonlinear; do
  ./bench/benchmarks/layout_tiled.benchmarks.stencil_3d -p "$p" -r 1 > "stencil_3d-$p.csv"
done
for n in 2 3 4 5; do
  for b in gemv gemm tensor_contraction; do
    ./bench/benchmarks/layout_tiled.benchmarks.$b > "$b.$n.csv"
  done
done
```

- The benchmark targets used `-O3 -DNDEBUG -std=c++26 -march=native -g3 -fopenmp=libomp`.
  BLAS and benchmark correctness checks were off. Clang reported missed vectorization
  at the blocked comparison loop in `stencil_3d_common.hpp` line 223.
- Each process ran every enabled implementation at the executable's default sizes.
  Copy and map used 384 × 384 matrices and a spatial extent of 64. The CSV case labels
  give the actual slice and permutation sizes. GEMV used 4096², GEMM used 512²
  with 64 × 32 × 64 tiles and tensor contraction used extent 128.
  The 2D cross used 512² and all 3D cases used 128³ with spacing one.
  The default 3D run was the radius-eight star.
- Each run used 11 epochs. Copy, map and stencils used three warmup iterations and a
  50 ms minimum epoch. Reductions used nanobench defaults of zero warmup iterations
  and a 1 ms minimum epoch. The CSV stores the median seconds per operation and
  `100 × median(abs(elapsed − median(elapsed)) / elapsed)` for that run.
- For subsequent PRs, compare against this revision and the immediate parent separately.
  Match rows by benchmark, case and implementation. Report elapsed time change as
  `100 × (candidate median / reference median − 1)` percent. Positive values mean slower execution.

## Build costs

We timed one invocation of `/usr/bin/time -p cmake --build <directory> -j4` per row.
Wall times exclude configuration, dependency downloads and installation.
These single samples include linking and can vary with filesystem caches.

| Build | Wall time | Scope |
| --- | ---: | --- |
| Clean | 24.75 s | Fresh Release Ninja tree, nanobench and all seven executables |
| Incremental | 3.16 s | Touch only `benchmarks/md_map.cpp`, rebuild and relink that executable |
| Installed consumer | 0.36 s | Fresh Release Ninja tree, compile and link the client below |

For the client, install the same build and configure a separate CMake 4.5 project
using the same compiler, module scanning disabled and the install prefix on the
package search path. Use `find_package(iai REQUIRED)` and link only `iai::iai`.
The resulting executable ran successfully with the four-thread environment above.

```cpp
#include <iai/md_map.hpp>
auto main() -> int {
  int data[256]{};
  std::mdspan<int, std::extents<std::size_t, 256>> view{data};
  iai::md_map(iai::out<0>(view), [] { return 7; });
  return data[255] != 7;
}
```
