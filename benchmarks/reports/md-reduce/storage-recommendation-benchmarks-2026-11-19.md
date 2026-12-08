# Compile-time storage recommendation benchmarks

At N=128 the recommended layout reduced batched contraction median
time from 9.702 ms to 5.707 ms, a 41.2% reduction. The other three
workloads selected their stock layout and schedule. Their median
differences ranged from 0.3% lower to 1.4% higher and remain
unresolved. [Storage recommendation API](../../../docs/src/api/tuning.md)

## Matched driver results

Each timing cell gives median ms / nominal GFLOP/s / MdAPE. All
eight runs met the predeclared 5% MdAPE limit.

| Workload | Stock `md_reduce` | Recommended storage and tagged execution | Median time change |
|---|---:|---:|---:|
| GEMM N=512 | 2.138 / 125.53 / 2.84% | 2.169 / 123.76 / 0.99% | +1.4% |
| GEMM N=1024 | 17.921 / 119.83 / 0.70% | 18.078 / 118.79 / 1.31% | +0.9% |
| Contraction N=64 | 0.310 / 108.35 / 1.39% | 0.309 / 108.67 / 1.44% | −0.3% |
| Contraction N=128 | 9.702 / 55.34 / 1.39% | 5.707 / 94.07 / 2.11% | −41.2% |

Both GEMMs retained physical `(I,J,K)=(64,32,64)` and a staged
block of `(2,2,2)` physical tiles. The N=64 contraction retained
`(B,M,N,K)=(8,64,64,64)` and the complete executor. Every selected
operand layout uses right order inside and outside each tile.

At N=128 the selector chose `(1,64,64,64)`. With the stock batch
tile of eight, one physical A/B/C tile set requires 768 KiB. With
batch tile one, the projected input and output region for one complete
output tile across both K tiles requires 160 KiB. That fits the
256 KiB complete-reduction budget. The selected executor keeps each
fragment live across the full K reduction and stores C once. The
stock executor materializes partial C between physical K tiles.
The smaller batch tile also raises the output work-item count from
64 to 512. The measured 1.70× throughput gain covers that combined
layout and executor change.

The fresh N=128 stock time agrees with the earlier 9.705 ms median
for the same storage. That earlier run and its alternative panel
timings exceeded their dispersion limit. The present result compares
against the fresh matched stock run and establishes a gain for this
candidate set and host. [Earlier contraction tuning comparison](tuning-comparison-2026-11-18.md)

## Candidates and protocol

- GEMM candidates were stock `(64,32,64)` with right orders,
  the same shape with mixed native packed orders, `(16,16,64)`
  and `(4,8,64)` with mixed orders, and `(32,16,64)` and
  `(64,64,64)` with right orders. The mixed candidate uses
  `rtl` for A, `ltr` for B, and `rtr` for C.
- Contraction candidates were `(8,64,64,64)`, `(1,64,64,64)`,
  `(1,32,32,32)`, `(1,32,64,32)`, and `(1,16,16,64)`,
  all with right orders. The stock candidate comes first in both
  lists and wins a tie.

Temporary copies of `benchmarks/gemm.cpp` and
`benchmarks/tensor_contraction.cpp` retain the drivers' FP64
initializers, operand projections, and update arithmetic. Each
binary includes both paths. The stock path calls the existing
`layout_aware_reduce` helper. The recommended path constructs
views in the selected layouts and calls `md_reduce` with
`tuning::use<config>()`. Both use the same dynamic mdspan extents
types. Elementwise checks against the drivers' reference routines
passed in the timed binaries for all eight configurations.

Clang 23.1.5 compiled with `-O3 -march=native -fopenmp
-ffp-contract=fast -mprefer-vector-width=512`. Four libomp
workers ran on physical CPUs 0–3 of the Tiger Lake i5-1135G7.
The effective Watt policy kept AC power, turbo off, and the
requested clock fixed at 2.4 GHz. Active per-core averages were
2.38663–2.39989 GHz, peak temperature was 64 °C, and throttle
counters did not increase.

Each case ran once using the counter-free pinned nanobench build,
with four warmups, 31 epochs, and an 80 ms configured epoch target.
The shortest actual epoch was 75.27 ms. Timings cover reduction and
synchronization with input data already in the selected layouts.
Allocation and input preparation are outside the timed calls.
Nominal work is `2N³` for GEMM and `2N⁴` for contraction.

Sources, candidate lists, build commands, selections, correctness
logs, raw epochs, and CPU records are under
`local-artifacts/iai-recommend-bench.9c0cho/`.
