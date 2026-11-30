# Reduction tuning comparison

GEMM benefits from keeping the register fragment and the cache schedule
independently tunable. In this comparison, the automatic schedule with
Clang's `4×8` fragment delivered 6–7% less throughput than `4×16` at both
matrix sizes. Complete execution widened the gap at N=512. The contraction
comparison points to intermediate-sized physical panels as a candidate, but
the relative timings exceeded the dispersion limit. Fragment-sized storage
also exposed a cost the current stage selector misses.

## GEMM with fixed physical tiles

Every run uses `benchmarks/gemm.cpp` with physical `(I,J,K)=(64,32,64)` tiles.
The fragment width and executor are the experimental variables. Each timing
cell is median ms / nominal GFLOP/s / MdAPE. † marks a run above the 3% limit.

| N | Executor | `4×8` | `4×16` |
|---:|---|---:|---:|
| 512 | Automatic, staged | 2.147 / 125.03 / 2.90% | 2.020 / 132.90 / 1.19% |
| 512 | Complete | 2.358 / 113.84 / 2.84% | 2.077 / 129.23 / 0.97% |
| 512 | Blocked | 2.149 / 124.92 / 2.46% | 2.062 / 130.20 / 1.28% |
| 1024 | Automatic, staged | 18.021 / 119.17 / 1.98% | 16.816 / 127.70 / 2.65% |
| 1024 | Complete | 19.967 / 107.55 / 3.28% † | 17.394 / 123.46 / 3.54% † |
| 1024 | Blocked | 17.524 / 122.54 / 2.60% | 17.003 / 126.30 / 3.15% † |

| Executor | Block in physical tiles `(I,J,K)` | Working set at that scope | Output work items at N=512 / 1024 |
|---|---|---:|---:|
| Automatic, staged | `(2,2,2)` | 256 KiB | 32 / 128 |
| Complete | `(1,1,8)` / `(1,1,16)` | 400 / 784 KiB | 128 / 512 |
| Blocked | `(2,4,1)` | 256 KiB | 16 / 64 |

The complete executor retains the fragment across all K tiles and stores its
output once. The staged executor shares operand tiles across a larger output
region, retains fragments across two K tiles, and materializes partial output
between stages. The blocked path groups more output tiles per work item and
materializes output between individual K tiles. At N=512, staged execution
improves `4×8` throughput by 9.8% over complete execution and improves
`4×16` throughput by 2.8%. At N=1024, the 2.8% elapsed-time difference
between blocked and staged `4×8` is small relative to run dispersion.

Automatic selects the same block shape at both sizes and for both fragment
widths. The two GEMMs still differ in the number of K stages (four versus
eight), output work items, and total matrix footprint (6 versus 24 MiB, with
an 8 MiB LLC). The 29% automatic throughput loss at N=1024 in the earlier
battery run did not recur in this session. The sessions differ in power
source, epoch protocol, and build context, so the comparison cannot establish
which difference explains the change. The data here expose an
executor-by-fragment interaction without isolating stage length by itself.

## Contraction with fixed logical extents

Every run uses the `IAI-TRRR` case in `benchmarks/tensor_contraction.cpp`,
with the same FP64 `C[b,i,j] = sum_k A[b,i,k] B[b,k,j]` and a `4×8`
fragment. The batch extent and all matrix extents are N. The reduction and
column axes are unchanged. Smaller storage tiles change both the code
specialization and the schedule choices available to it.

| Physical tile `(B,M,N,K)` | Executor request | N=64 | N=128 |
|---|---|---:|---:|
| `(8,64,64,64)` | Automatic | 0.311 / 107.83 / 3.74% † | 9.705 / 55.32 / 5.57% † |
| `(1,32,32,32)` | Automatic | 0.302 / 111.18 / 4.05% † | 5.196 / 103.32 / 5.49% † |
| `(1,32,32,32)` | Forced staged | 0.310 / 108.38 / 3.23% † | 5.185 / 103.55 / 4.94% † |
| `(1,4,8,16)` | Automatic | 0.321 / 104.60 / 3.53% † | 5.736 / 93.59 / 12.36% † |
| `(1,4,8,16)` | Forced staged | 0.424 / 79.23 / 6.32% † | 13.265 / 40.47 / 1.10% |

| Physical tile | Effective executor | K tiles per stage at N=64 / 128 | Output work items at N=64 / 128 |
|---|---|---:|---:|
| `(8,64,64,64)` | Complete / directly blocked | 1 / 1 | 8 / 64 |
| `(1,32,32,32)` | Complete | 2 / 4 | 256 / 2,048 |
| `(1,32,32,32)` | Forced staged | 2 / 4 | 64 / 256 |
| `(1,4,8,16)` | Complete | 4 / 8 | 8,192 / 65,536 |
| `(1,4,8,16)` | Forced staged | 4 / 4 | 512 / 4,096 |

- At N=128, the stock tile alone requires 768 KiB across A, B, and C. It
  exceeds Iai's 256 KiB cache-block budget, so the automatic selector
  falls back to the direct blocked path and writes partial output between
  its two K tiles. For both smaller layouts, a complete reduction over one
  output tile fits the modeled budget. The two panel medians are near
  5.2 ms versus the stock 9.7 ms. Their dispersion makes the size of the
  gain provisional.
- At N=128, forcing stages with `(1,4,8,16)` reduces the number of output
  work items by 16×. It also changes execution from a full-K register
  reduction to two K stages with an intermediate C store and reload. The
  `(1,4,4,4)` block contains 16 A and 16 B input bindings in each stage.
  Across 4,096 output work items and two stages that is 262,144 input
  tile bindings. The staged panel uses a `(1,2,4,4)` block and 6,144
  bindings for the same contraction. These counts describe binding work
  computed from the selected projections.
  Grouping tasks alone leaves substantial work per physical tile in the
  current executor.
- The complete fragment leaf in each of the three layouts contains eight
  packed ZMM FMAs in the two-step K loop. In both forced-staged builds,
  the four-tile first-stage leaf uses packed ZMM FMAs and the continuation
  leaf mixes ZMM, YMM and XMM packed FMAs. The N=128 stock blocked leaf
  also mixes all three widths. A `4×8` fragment and a 512-bit compiler
  preference therefore do not determine the actual FMA width across paths.
  Static assembly and binding counts identify mechanisms to model. These
  timings do not apportion the cost among them.

## What to borrow from stencils and GEMM libraries

Use the stencil principle of matching storage to the vector access pattern
and scheduling multiple storage tiles as a separate choice. For this
contraction, contiguous output columns already give stride-one lanes in B
and C. A is invariant across those lanes and can use a scalar broadcast.
All three physical shapes provide that access pattern. A `32×32` output
tile already has room for many `4×8` fragments with no fragment tails.
The reuse to preserve is across free axes and across K. A smaller batch
tile exposes independent work here because both inputs carry the batch axis.
Grouping batches can amortize scheduling but does not reuse either operand
for this projection. If an input omits batch, its reuse changes the decision.
[Computational model](../../../design/iai/computational_model.md)

| Reference | Transfer to Iai |
|---|---|
| GotoBLAS | The packed operand panels, streamed L2 data, and TLB constraints separate data movement from the inner kernel. Use distinct projected operand footprints and traversal order to choose Iai cache blocks. Consider page reach and residency in addition to bytes. [Goto and van de Geijn](https://dl.acm.org/doi/10.1145/1356052.1356053) |
| BLIS | Cache-level `MC/NC/KC` blocking and register-level `MR/NR` are independent. Packed A and B micropanels organize operand delivery to a microkernel that holds an `MR×NR` C fragment over a K panel. Iai shares the hierarchy, and typically consumes persistent native tiles directly. Its general row-major tile internals differ from BLIS's operand-specific micropanels. [BLIS microkernel documentation](https://github.com/flame/blis/blob/master/docs/KernelsHowTo.md#gemm-microkernel) |
| TBLIS | Tensor modes can be projected into matrix-like blocks while folding any needed reordering into the packing of the panels. This offers a reference for an explicit packed path if a frequent projection cannot efficiently consume existing storage. [Matthews, High-Performance Tensor Contraction without Transposition](https://arxiv.org/abs/1607.00291) |
| CUTLASS | CTA tiles, warp tiles and instruction fragments are separate. Shared-memory staging and register staging use layouts suited to their own scopes. Keep the hierarchy and account for reuse and parallelism at each level. Iai's CPU stages bind tiles in place, while CUTLASS stages data through distinct GPU memory spaces. [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) |
| cuBLASLt | The public API separates matrix layout descriptors from algorithm selection, and exposes heuristics and algorithm configurations including tile IDs and split K. This supports an analogy to Iai's independent storage and execution recommendations. [cuBLASLt reference](https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api) |
| cuTENSOR | The public API describes tensors by extents and strides, recommends regular mode order and large stride-one extents, and lets a plan select and reuse an implementation. This supports layout-aware planning and reusable execution metadata. [cuTENSOR user guide](https://docs.nvidia.com/cuda/cutensor/latest/user_guide.html) |

Keep the direct native-tile path and a staged executor. The useful change is
to tune the combination of physical tile, register fragment, output ownership
block, and K stage. For new storage, generate vector-compatible panel
candidates as well as small tiles. When storage is fixed, search schedule
candidates that preserve its layout. Both policies should model accumulator
chains and operand reuse, partial-output transfers, the number of tile
bindings, and work per output item. Compare complete and staged execution
even when both fit the cache budget. The current rule selects complete based
on the capacity test alone.

Favor constexpr filtering and ranking for static extents, and a bounded
selection over precompiled executors for dynamic extents. Any calibrated data
should live in a target/compiler profile outside the kernel. The storage
query should return a recommendation for the supplied workload and reuse
assumptions. Its useful output is a physical layout together with a
compatible execution schedule. Retain the stock layout as a candidate and
validate the ranking on multiple shapes and compilers before promoting a
default. The `(1,32,32,32)` contraction is a candidate for that validation.
[Iai tuning engine specification](../../../design/iai/tuning/engine.md)

## Protocol and artifacts

The two repository drivers were compiled from temporary source copies with
Clang 23.1.5, C++23, `-O3 -DNDEBUG -march=native -fopenmp
-ffp-contract=fast -mprefer-vector-width=512` and libomp. The `4×16`
variant restores the old AVX-512VL fragment default through an include
overlay. GEMM uses the driver's executor selector. The contraction copies
keep only the timed Iai row, vary its physical tile constants, and substitute
the existing forced-staged call where indicated. Driver inputs, preparation
and arithmetic were retained. Checked `-O1` builds passed before timing:
elementwise GEMM checks and the repository's norm-based contraction checks.

Four workers ran on physical CPUs 0–3 on the Tiger Lake i5-1135G7 on AC.
The effective Watt policy matched `benchmarks/watt-benchmark.toml`, with
the performance governor, EPP and platform profile, turbo disabled, and
requested clocks fixed at 2.4 GHz. Per-core active APERF/MPERF averages
across the invocations were 2.373–2.400 GHz. Peak sampled temperature was
63 °C, with no throttle-counter increments. The monitor ran on CPU 7.
OpenMP dynamic teams were off, placement was one worker per listed CPU,
and the wait policy was passive.

Each experiment used one process with 21 epochs of nanobench revision
`cecfe34774cbc9bcb9b4704824801ab573091a83`, a 20 ms minimum epoch time,
four warmups, and a predeclared 3% MdAPE limit. Timing covers
the reduction call, including schedule selection and synchronization,
after inputs were already stored in the selected layout. Nominal work is
`2N³` for GEMM and `2N⁴` for the batched contraction. Ten of 22 rows met
the limit. Only one contraction row met it, so the contraction timings do
not establish a ranking. The campaign covers one compiler, one CPU, one
vector-width preference, and aligned sizes.

Raw CSVs, executable and build provenance, commands, reference-check logs,
frequency logs, schedule probe, and assembly are under
`local-artifacts/iai-tuning.6N8v9D/`.
