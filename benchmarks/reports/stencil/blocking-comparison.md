# Ordinary loop blocking versus physical tiling

This follow-up corrects a limitation of the earlier
general lowering comparison: its
`CB-IJK-SR-L2` baseline parallelizes only the outermost block loop and does not
explicitly request inner-loop SIMD. Comparing against it does not isolate a
benefit of physical tiling, nor establish a limit for ordinary loop blocking.

## What was weak in the previous baseline

Actual disassembly of the same full benchmark binary confirms that the old
49-point cache-blocked bodies use scalar FMA arithmetic (`vfmadd…sd`), with no
packed FMA sites. The SIMD-enabled bodies contain packed arithmetic
(`vfmadd…pd`) and scalar tails. This is direct codegen evidence; absence of an
explicit SIMD pragma alone would not establish failed vectorization.

Outer-axis-only OpenMP distribution can also restrict parallelism on small
objects. However, the 256³, radius-eight, block-32 case already has eight outer
blocks for four workers. Insufficient task count does not explain its large gap.
The new comparison changes SIMD authorization and block scheduling together;
it is not an isolated ablation of those changes. Screening four block sizes
then identifies a stronger ordinary-loop baseline. None of these gains require
physically tiled storage.

## Baseline and measurement

`benchmarks/stencil_3d.cpp` now adds `CBSIMD-IJK-SR-L1`,
`CBSIMD-IJK-SR-L2` and `CBSIMD-IJK-SR-B<tile>`. These are ordinary cubic
cache-blocked loops over `std::layout_right`, with
`omp parallel for collapse(3) schedule(static)` across block coordinates and
`omp simd` over contiguous innermost elements. They do not use the Iai executor
or tiled mappings. Static sizes are 8 and 32; runtime sizes 16 and 64 complete
this screen. Existing variants are preserved for comparison.

The full benchmark executable is rebuilt. Every measured variant uses this
same binary, input, operator evaluation order and timing harness. Two sizes
(128³ and 256³), five shapes (star-7, weighted star-49, weighted box-27,
weighted asymmetric-13 and nonlinear-7), eleven variants and three shuffled
trials give 330 isolated process runs. Each process uses 11 nanobench epochs
with a 50-ms minimum epoch time. Allocation, initialization and checks are
outside timing.

The configuration is GCC 16.2.1, `-O3 -DNDEBUG -march=native -fopenmp`,
Intel Core i5-1135G7, four physical cores (CPUs 0–3), spread binding,
`OMP_PLACES='{0},{1},{2},{3}'`, dynamic teams disabled and active waiting.
No compilers, profilers or other benchmarks run during the reported timings.
An initial 79-run prefix, including timings that overlapped the tail of Debug
checks, was excluded and replaced with isolated reruns. Original excluded
records are preserved separately; reported medians use three clean trials. Host frequency
policy is unchanged; trial ranges remain relevant.

The new ordinary-loop kernels pass 72 independent reference checks across
all shapes, static/runtime spacing, boundaries and ragged block sizes. The
rebuilt full Debug benchmark also passes all 15 variants for all six static/runtime
pattern cases.
The isolated ordinary-blocked 49-point bodies contain packed FMA arithmetic
and no per-output helper calls. The two call sites are OpenMP team queries.

Raw binaries, commands, source snapshots, checks and measurements are retained
in `results/stencil/blocking-control-2026-11-02/`. The isolated baseline-only
build is a compile/check/disassembly aid; final timed comparisons use the full
benchmark binary. No core executor or physical layout code changed.

The stronger ordinary blocked baseline changes the conclusion substantially.
For the large 49-point case, **Iai affine and simple SIMD-blocked ordinary loops
are essentially tied**. Iai native and manual DT are slower than that baseline.
The earlier advantage versus the old blocked loop does not establish a physical
tiling benefit.

These are fresh, interleaved measurements; absolute latencies are higher than
in the preceding session. All ratios below use only this follow-up session,
never a mixture of old and new times.

### 256³, weighted 49-point star

| Approach | Median ms | Trial range ms | Time / best ordinary blocking |
|---|---:|---:|---:|
| CBSIMD-IJK-SR-L1 | 94.579 | 91.925–98.496 | 1.251× |
| CBSIMD-IJK-SR-B16 | 75.626 | 75.524–75.939 | 1.000× |
| CBSIMD-IJK-SR-L2 | 116.562 | 115.682–117.422 | 1.541× |
| CBSIMD-IJK-SR-B64 | 118.814 | 116.869–120.976 | 1.571× |
| IAI-IJK-SR | 76.233 | 75.854–76.618 | 1.008× |
| IAI-IJK-TR-L1 | 189.389 | 188.444–192.960 | 2.504× |
| IAI-IJK-TR-L2 | 135.537 | 135.372–135.915 | 1.792× |
| DT-IJK-TR-L1 | 500.413 | 496.367–500.640 | 6.617× |
| DT-IJK-TR-L2 | 479.724 | 477.219–485.917 | 6.343× |
| ROW-IJK-SR | 155.616 | 153.577–157.913 | 2.058× |
| CB-IJK-SR-L2 | 214.884 | 214.574–215.748 | 2.841× |

The best screened ordinary block is 16³. Its time and Iai affine differ by
less than 1%, with overlapping trial ranges. Native-32 is approximately 1.79×
slower and native-8 approximately 2.50× slower. Manual DT is 6.34–6.62× slower.
The stronger 32³ baseline alone also improves substantially over the older
32³ loop; changing block size further narrows the apparent Iai advantage.

### All measured patterns

Latencies in milliseconds. `B` is the cubic ordinary SIMD block size with the
lowest median among 8, 16, 32 and 64. All Iai and DT columns use the same runs
and hardware configuration.

| N | Pattern | Best ordinary blocking (B) | Iai affine | Iai native-8 | Iai native-32 | DT-8 | DT-32 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 7-point star | 4.009 (16) | 3.622 | 4.615 | 3.594 | 5.749 | 4.893 |
| 128 | 49-point star | 7.525 (16) | 6.707 | 21.757 | 15.983 | 54.114 | 52.390 |
| 128 | 27-point box | 4.755 (64) | 4.743 | 10.067 | 5.860 | 16.482 | 12.887 |
| 128 | 13-point asymmetric | 4.285 (64) | 3.851 | 5.690 | 4.336 | 8.401 | 7.320 |
| 128 | 7-point nonlinear | 3.850 (64) | 3.628 | 4.505 | 3.740 | 6.043 | 4.972 |
| 256 | 7-point star | 34.944 (16) | 26.189 | 38.500 | 31.454 | 47.052 | 42.308 |
| 256 | 49-point star | 75.626 (16) | 76.233 | 189.389 | 135.537 | 500.413 | 479.724 |
| 256 | 27-point box | 44.782 (16) | 34.837 | 78.341 | 47.408 | 131.180 | 109.781 |
| 256 | 13-point asymmetric | 37.063 (8) | 27.215 | 47.387 | 33.876 | 65.249 | 62.967 |
| 256 | 7-point nonlinear | 33.559 (16) | 27.750 | 39.227 | 31.992 | 45.079 | 42.813 |

Speedups relative to the best screened ordinary blocking (greater than one is
faster):

| Approach | Geometric mean over ten cases | Worst | Best |
|---|---:|---:|---:|
| IAI-IJK-SR | 1.152× | 0.992× | 1.362× |
| IAI-IJK-TR-L1 | 0.646× | 0.346× | 0.908× |
| IAI-IJK-TR-L2 | 0.884× | 0.471× | 1.115× |
| DT-IJK-TR-L1 | 0.414× | 0.139× | 0.744× |
| DT-IJK-TR-L2 | 0.466× | 0.144× | 0.826× |

Iai affine remains competitive across these cases and wins several cheap
large-object cases through its execution policy. Native-32 sometimes beats
ordinary cubic blocking on cheap stencils, but offers no material advantage over
Iai affine in this screen. Thus physical tiling has not justified its cost for
the target 49-point workload. This conclusion concerns the tested 8³/32³
physical tiles; larger or anisotropic tiles and fused time steps remain unmeasured.

## Interpretation limits

Best-of-four ordinary blocking is a diagnostic screen, not an optimality claim
or a new workload-specific library policy. Cube size, compiler specialization,
traversal, vectorization and scheduling still differ between implementations.
A speedup against an older loop nest cannot be assigned solely to storage.
The workload is one eager stencil application, not fused simulation steps.

Physical tile fringes remain important: with radius eight, an 8³ tile has no
fully local output center. In a complete 32³ tile, only its central 16³ region
(12.5%) has the entire 49-point neighborhood within that tile. Manual DT uses
global tiled indexing for the other centers. Iai resolves tile sources outside
its element loops, but still manages fringe schedules, source origins and
short SIMD spans. Logical cache-block boundaries in ordinary storage do not
change neighbor strides.

## Reproduction

After rebuilding the release benchmark, for example:

```sh
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=spread \
OMP_PLACES='{0},{1},{2},{3}' OMP_WAIT_POLICY=ACTIVE \
taskset -c 0-3 build/stencil-release/benchmarks/layout_tiled.benchmarks.stencil_3d \
  --size 256 --radius 8 --implementation CBSIMD-IJK-SR-B16 --tile 16
```

Use `CBSIMD-IJK-SR-L1` and `CBSIMD-IJK-SR-L2` for constant sizes 8/32,
and `CBSIMD-IJK-SR-B64 --tile 64` for the other runtime control. The operator
and sizing options are shared with all existing variants.
