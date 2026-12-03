# Optimized YASK comparison

Completed on 2026-11-04. At N256, the best tested spatial YASK configuration is
2.63× faster than Iai affine and 3.30× faster than native 32³ for one update.
For 32 dependent updates those ratios are 2.49× and 3.06×. The tested forced
temporal configuration has a slower median than spatial YASK at both sizes.

This follow-up enables YASK's CPU optimizations and measures both one update
and 32 consecutive Jacobi updates. It complements the earlier
single-step comparison,
which disabled temporal blocking, tuning and expression reordering.

## Problem and validation

The operator is the benchmark's double-precision 3D radius-eight axial cross:
49 points, center coefficient 1.25, and coefficient
`(-1)^(d+1)/(d+1)` for all six axial neighbors at distance `d=1..8`.
Both implementations use the same hashed N³ initial values and useful domain
`(N-16)³`. The outer eight cells on every face retain their original hashed
values at every time level; both ping-pong buffers start with those boundaries.
Each repeated-step batch computes exactly 32 dependent updates from time zero.

A separate ordinary-storage coordinate implementation creates cached final
references for each size and step count. It uses ordered additions with
contraction disabled. The timed Iai and YASK builds both use GCC 16.2.1,
`-O3 -march=native -fopenmp`, production contraction defaults and no fast-math.
YASK explicitly permits expression reordering in its generator. Every batch
checks every final logical output and both time slots' fixed boundary bands.
The normalized error is `max_abs_error / max(1, max_abs_reference)`;
the acceptance threshold is `5e-12`. Absolute errors alone are misleading for
this operator: the N256 reference norm grows to approximately `4.38e29` after
32 updates. This is a throughput test of the existing weighted operator, not
a stable physical time integrator.

Iai uses the existing benchmark's static offsets, compile-time weighted
accumulator, one output assignment and public eager `iai::stencil` calls.
Affine means `layout_right`; native means `layout_rtr<8,8,8>` or
`layout_rtr<32,32,32>`. The frozen Iai headers match the current implementation
at `b61717ba`. There is no Iai multi-step fusion: 32 calls include their usual
planning, work partitioning and synchronization.

## Enabled YASK features

The unpatched official source is pinned to
[`aa34aa56fa3d65257bb774cd4e90e0739cfd4492`](https://github.com/intel/yask/tree/aa34aa56fa3d65257bb774cd4e90e0739cfd4492).
Both AVX2 and AVX-512 generated kernels are built with native compiler ISA
support. Their default folds are `(1,4,1)` and `(2,4,1)`, respectively.

- Generator `opt-comb`, `opt-reorder`, `opt-cse` and `opt-pair` are explicitly
  enabled. Reordering is off by default in this YASK revision.
- Vector folding, rolling vector buffers, pointer/stride access and early loads
  are enabled; software prefetch distances are one iteration to L1 and two to L2.
- Spatial blocks use YASK's offline autotuner, with its CPU block target `b`,
  search radius 16 and 0.1-second trials. Each candidate has a 60-second budget;
  convergence and any budget stops are recorded separately.
- Temporal blocking is screened at requested depths two and four, alongside a
  spatial-only control. Actual depth is read from YASK's final setup diagnostics;
  the public block-size setting can precede an internal depth reduction.

The tuner runs on zero-filled training data, outside the reported kernel times.
Real initial data and both time-slot states are restored afterward. Final
process trials load frozen configurations and disable further tuning. MPI and
device offload do not apply to this single-laptop CPU comparison. These are
compatible enabled features and a bounded tuning search, not an exhaustive
search of every possible fold, prefetch distance or thread hierarchy.

All eight final tuning searches converged within budget, taking 168.392 seconds
in total. AVX-512 won the spatial screening. Every search with requested temporal
depth two or four selected spatial dimensions that reduced the actual private
temporal depth to one. To retain a real temporal comparison, the original 64³
blocks were screened at actual depths two and four for both targets at N256.
AVX-512 with depth four won that temporal screen and was carried to N128.
The temporal rows below therefore use explicitly forced, spatially untuned
64³ blocks; they must not be described as the tuner's optimal temporal result.

| N | Mode | Generator target | Spatial blocks | Actual temporal depth |
|---:|---|---|---|---:|
| 128 | Tuned spatial | AVX-512 | 32 × 32 × 60 | 0 |
| 256 | Tuned spatial | AVX-512 | 80 × 16 × 44 | 0 |
| 128 | Forced temporal | AVX-512 | 64 × 64 × 64 | 4 |
| 256 | Forced temporal | AVX-512 | 64 × 64 × 64 | 4 |

## Timing protocol

The i5-1135G7 uses four physical cores, CPUs 0–3, with
`OMP_NUM_THREADS=4`, `OMP_DYNAMIC=FALSE`, `OMP_PROC_BIND=spread`,
`OMP_PLACES='{0},{1},{2},{3}'` and `OMP_WAIT_POLICY=ACTIVE`.
No build, correctness job, profiler or other benchmark overlaps a tuning or
timing window.

The laptop's existing `powersave` governor remains in effect; frequency policy
and CPU details are recorded in `machine.json`. No fixed-frequency claim is made.

Both adapters reset both fields outside each batch timestamp, execute the
complete operation including synchronization inside it, and validate afterward.
Each process runs three warmup batches and five epochs; each epoch accumulates
at least 50 ms of kernel time, using separately reset batches as necessary.
The reported value is the median of three process medians, with process order
shuffled and interleaved across implementations. Allocation, packing,
reference generation and offline tuning are excluded. The single-step results
use this same reset protocol and should not be subtracted directly from the
earlier nanobench dataset.

YASK also runs an initial correctness batch before its three explicit warmup
batches. Time-slot wrapping is enabled through the public API to restore
physical ring slots after tuning and between batches; every reset write checks
its coverage. A genuine post-tuner regression verifies the restored data,
rather than assuming that point setters reset the logical time window.

## Measurements

Elapsed medians in milliseconds; each cell is the median of three process
medians. Temporal execution is meaningful only in the repeated-step case.

| N | Steps | Iai affine | Iai native 8³ | Iai native 32³ | YASK tuned spatial | YASK forced temporal |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 5.015 | 10.046 | 8.987 | 2.209 | — |
| 256 | 1 | 52.670 | 80.949 | 66.191 | 20.061 | — |
| 128 | 32 | 139.405 | 322.947 | 299.642 | 66.538 | 102.895 |
| 256 | 32 | 1825.682 | 3121.884 | 2242.992 | 731.858 | 817.710 |

For one update, YASK's spatial speedups over affine/native-8³/native-32³ are
2.27×/4.55×/4.07× at N128 and 2.63×/4.04×/3.30× at N256. For 32 updates they
are 2.10×/4.85×/4.50× and 2.49×/4.27×/3.06×, respectively.

N256, 32-update process ranges and useful update rates:

| Implementation | Process range, ms | Median billion useful updates/s |
|---|---:|---:|
| Iai affine | 1686.538–1934.416 | 0.2423 |
| Iai native 8³ | 2947.238–3122.149 | 0.1417 |
| Iai native 32³ | 2176.494–2673.747 | 0.1972 |
| YASK tuned spatial | 688.120–817.302 | 0.6044 |
| YASK forced temporal | 803.441–894.768 | 0.5410 |

The forced depth-four mode increases median elapsed time by 54.6% at N128 and
11.7% at N256 relative to tuned spatial YASK. The N256 YASK process ranges
overlap, so the smaller difference should not be treated as a precise universal
penalty. These measurements establish no temporal-blocking gain for the tested
configurations; they do not rule out other temporal shapes or stencil problems.
The performance gap to Iai is present in single-step execution and therefore
cannot be attributed solely to multi-step temporal blocking.

All 54 processes and 270 measured epochs pass their full-output and boundary
checks. The largest observed normalized error is `1.4446898421869633e-15`.
Every timed YASK process has tuning disabled, four outer threads, one inner
thread, and verified actual depth zero or four as appropriate. The useful-update
rates count `(N-16)³ × steps`, independent of any extra scheduling work.

## Reproduction artifacts

`results/stencil/yask-optimized-2026-11-04/` contains the custom YASK equation,
build scripts and exact commands, both adapters, independent reference source
and manifests, frozen configurations, tuning diagnostics and raw process
results. `run_trials.py` launches the frozen jobs with the stated affinity and
OpenMP settings. The provenance-only `iai_multistep-contract-off` executable is
not used for timing.

`comparison/summary.csv` and `summary.json` contain all medians and process
ranges; `measurements.json` and per-process stdout/stderr retain all samples and
checks. `candidate-summary.json` records every tuning and screening outcome;
`final-plans.json` records the exact final invocations, and
`final-artifact-sha256.json` hashes the adapters, binaries, libraries and configs.
Sources and raw artifacts remain local and ignored; the normal library and
benchmark build acquire no YASK dependency.
