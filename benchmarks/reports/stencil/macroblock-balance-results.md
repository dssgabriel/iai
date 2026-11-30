# Balanced ownership and block-level execution

This implements balanced macroblock ownership and block-level execution,
building on `4b104fec` and its fixed-frequency macroblock baseline.
Implementation, independent review, validation and measurements are complete
as of 2026-11-05. The folded backend remains opt-in.

## Implementation

Worker ownership is now explicit: a half-open range of storage-order cache-block
IDs, independent of the physical microtile and the cache-block shape. Analytical
prefix weights count admitted scalar outputs, including clipped first and last
tiles. Weighted static assignment inverts those prefixes to balance worker
targets without allocating or enumerating a prefix array. Saturated weights
retain a defined count-based fallback. Executor ownership uses the actual
OpenMP team size. Serial execution uses the same geometry.

Optional internal policy members select `assignment` (0 weighted static,
1 equal-count static, 2 dynamic), `footprint` (0 live-window estimate, 1 full
region), `kernel` (0 block leaf, 1 row ablation), and positive `grain` (cache
blocks per ownership group). Specializations containing only the older
mode/shape/budget members remain valid. Dynamic execution claims groups rather
than individual outputs. Its planner load term uses contiguous equal-count
ownership as a surrogate; it does not predict demand-driven worker assignment.

Planning reports full-region `footprint_bytes` separately from `live_bytes`.
The live-window heuristic retains one physical slab on the slowest outer axis,
rounded source reach, remaining region dimensions, output stores and the local
source cache. This is a traversal-dependent estimate, not guaranteed cache
residency or measured traffic. The bounded shape search retains power-of-two
growth alongside 1.5x growth and local quarter-step refinements. Its score
includes clipped traffic, row setup and an analytical weighted-ownership load
bound. Equal-count/dynamic surrogates use at most eight direct-prefix worker
samples, including both endpoint workers. Exact prefix inversion occurs in
worker assignment, outside candidate scoring.

Full-footprint admission and the row-leaf control are conservative defaults
after the first screen. The live model and whole-block leaf remain available
independently. Neither is silently promoted based on a promising structural
argument when the measured combination loses.

One outlined source-restricted cache-block leaf contains the bounded row loops.
The block control inlines row computation; the default retains outlined row
leaves because broader scope has not consistently improved generated code.
Complete-block admission is checked once; global partial microtiles retain the
coordinate fallback. Bases increment within rows. Compile-time source/lane
recipes and object-representation `std::memcpy` loads are preserved, including
unused indeterminate lanes in sparse neighborhoods. Destination pointers remain
unrestricted for captured reads of previous same-coordinate outputs.

There is no public API change, implicit packing, field scratch, temporal fusion,
new alignment assumption, intrinsic or GPU executor. Physical tiles remain a
layout property. Ownership ranges and cache boxes remain integer geometry;
the CPU executor supplies team assignment separately.

## Review and validation

A separate adversarial agent approved header SHA256
`fc3cfb628967dcf1ce3c140e574593bd875008ba75f83160b7801f2b2f61bcec`
for the first candidate and
`6b28bbdba8032f03147f334cd92e3971a7743683f6dc9c62b9a79a3e2c47ad37`
for the corrected final candidate.
Accepted review changes avoid rescoring a candidate already evaluated at the
previous growth step, reuse one cost probe rather than copying a plan for each
evaluation, and correct worker sampling to include the final worker when the
sample interval is not divisible. The reviewer checked ownership bounds,
saturation, mapping order, dynamic grouping, block admission, alias scopes and
sparse-source copies. Remaining planner-cost concerns are performance questions
to measure, not correctness approvals inferred from timings. The subsequent
correction replaces costly candidate ownership inversions with a saturated
analytical bound, hoists shape-independent coverage/row factors, restores the
original doubling candidate family, and uses conservative defaults. Independent
review checked the bound and its exact uniform-group case against the executor's
ownership rule and approved the final source.

Final-source checks passed: six optimized planner tests with one/four workers;
two callback tests in each default, count/live/block/grouped and
dynamic/full/automatic configuration with one/four workers; reduced actual
OpenMP teams; and two portable Clang ASan/UBSan tests. The planner tests compare
rank1/2/3 prefixes and load bounds with independent enumeration, including clipped
lanes, saturation, grouping and uniform exact cases. Callback tests cover four
layout orders, float/double, nonlinear diagonal/duplicate taps, identities, inout
and captured previous-output reads. Commands and logs are under
`validation/corrected/`. The
earlier cancelled full33-test rebuild is not counted as a pass. No compilation
or execution of `benchmarks/stencil_2d.cpp` is authorized in this pass.

## Measurement protocol

The experiment preserves the weighted center-first 49-point axial cross,
double precision, hashed initial fields and cached coordinate oracle at
N128/N256. One or32 dependent eager Jacobi calls use fixed original halos in
both buffers. Active Iai fields are allocated at 64-byte alignment by the
harness. Setup/reset/checking stay outside each batch timestamp; calls and
synchronization remain inside it.

A bounded screen separates assignment, full/live footprint, row/block scope
and ownership grain at a fixed 32-cube cache region. Additional fixed old and
YASK shapes are diagnostic controls, never production dispatch. Final trials
compare the new automatic path and fixed32 dynamic control against the previously
captured stable automatic/streaming/fixed and affine/native32/YASK controls.
Baseline measurements come from `macroblock-2026-11-04/comparison-fixed2400/`
and are reused without rebuilding or retuning. An unnecessary full-control rerun
was stopped; its redundant control samples are excluded from this report.
Completed new-version samples were retained and only three missing new trials
were run afterward. Three process repeats each
perform three warmup batches and five epochs, each accumulating at least50ms of
kernel time. Medians and ranges refer to process medians, not confidence intervals.

The user's Watt configuration requests performance governor/EPP/platform profile,
turbo disabled, and 2400-MHz minimum/maximum scaling limits. Loaded correctness
checks must verify the policy before timing. Four distinct physical CPUs0-3
use spread binding, dynamic teams off and active waiting. Monitoring records
policy/frequency/thermal counters; invalid windows are stopped and excluded.
No builds, tests or profilers may overlap a timing window. No DRAM counters
or YASK retuning are part of this pass; YASK's temporal depth is zero.

## Final results

All 24 new-version process trials and 120 measured epochs passed numerical
checks. Maximum normalized error was `1.4446898421869633e-15`. Both measurement
windows retained the requested policy; four core median frequencies were
2400 MHz, the maximum observed temperature was 54.05°C, and no thermal-throttling
counter increased. Baselines use the same fixed-frequency policy and frozen
binaries/configurations. No further baseline timing is needed for this report.

Cells show **milliseconds per complete batch**, median [minimum–maximum] of
three process medians. The 32-step columns include all 32 dependent calls.
Ranges describe observed samples, not confidence intervals.

| Implementation | N128, 1 step | N128, 32 steps | N256, 1 step | N256, 32 steps |
|---|---:|---:|---:|---:|
| Iai affine | 5.23 [4.99–5.39] | 175.12 [170.36–176.49] | 60.71 [60.23–61.94] | 1987.53 [1934.56–1996.39] |
| Iai native, physical `32³` | 13.43 [13.32–15.28] | 426.50 [425.97–427.69] | 99.29 [95.59–101.07] | 3188.57 [3180.95–3229.69] |
| Previous folded automatic | 5.86 [5.84–6.08] | 188.79 [188.03–189.11] | 53.65 [53.06–53.86] | 1730.83 [1719.79–1791.32] |
| Previous folded streaming | 5.36 [5.18–5.38] | 171.13 [167.34–187.28] | 64.61 [63.70–65.11] | 2213.00 [2180.86–2414.17] |
| Previous folded fixed `(16,32,64)` | 5.39 [5.34–5.39] | 171.63 [171.02–172.93] | 50.54 [50.34–50.55] | 1639.84 [1627.37–1653.17] |
| New folded automatic | 5.59 [5.47–5.63] | 176.30 [172.83–215.53] | 51.04 [48.94–64.63] | 1643.57 [1637.36–1690.01] |
| New fixed `32³`, dynamic | 5.01 [5.01–5.41] | 161.98 [160.11–163.19] | 49.31 [48.06–52.77] | 1583.04 [1581.23–1591.12] |
| YASK spatial, 512-bit | 3.02 [2.84–3.18] | 91.81 [91.25–91.92] | 28.06 [27.88–28.67] | 906.71 [900.58–910.82] |

The new automatic path is **5.0–7.1% faster than previous automatic** across
these four cases. At N256 it is approximately equal to the previous fixed-shape
control; this is a modest automatic-scheduling improvement, not a breakthrough.
At N128 the previous streaming/fixed choices remain faster than new automatic.
The fixed32 dynamic diagnostic is 2.5–7.6% faster than the previous fixed control,
but it uses a forced shape and must not be presented as automatic performance.
YASK spatial remains **1.81–1.92x faster than new automatic**, or 1.66–1.76x
faster than the new fixed dynamic control. YASK temporal depth is zero.

Automatic selects physical `(19,6,40)`, logical `(38,24,40)`, at both sizes.
The full footprint estimate is 1019712 bytes; the live estimate is 171840.
Its four worker output estimates are `(379392,338048,367232,320256)` at N128
and `(3465600,3465600,3465600,3427200)` at N256. Fixed32 weighted ownership gives
`(360448,368640,335872,339968)` and `(3481600,3440640,3473408,3428352)`,
respectively, versus the old equal-count distributions
`(401408,401408,401408,200704)` and `(3686400,3686400,3686400,2764800)`.
Dynamic distribution is demand-driven; no per-worker output prediction is claimed.

## Ablations and rejected defaults

The corrected single-process screen holds logical `32³` geometry fixed when
comparing weighted static with dynamic assignment. It also compares automatic
full/row, live/row and full/block combinations. These are screening medians,
not three-repeat performance claims:

| Corrected control | N128, 1 step (ms) | N256, 1 step (ms) |
|---|---:|---:|
| Automatic, full footprint, row leaf | 5.789 | 50.811 |
| Automatic, live-window estimate, row leaf | 5.859 | 61.326 |
| Automatic, full footprint, whole-block leaf | 5.596 | 51.917 |
| Fixed `32³`, weighted static, row leaf | 5.356 | 51.771 |
| Fixed `32³`, dynamic, row leaf | 5.046 | 49.167 |

The live model selected logical `(56,112,28)` at N128 and `(128,80,64)` at
N256. It balances N128 output counts exactly but still does not improve time;
output balance and a nominal live capacity are insufficient to predict locality
and generated-code costs. Whole-block scope also has mixed results. Both options
remain implemented independently, with full-footprint/row as conservative defaults.
Ownership grain and the first row/block/count/dynamic controls are retained in
`screen/` and `first-source/`; all candidates, including losers, are preserved.

## Planner cost and generated code

An isolated planner probe uses runtime extents, 100 warmups, five epochs of
1000 calls and three process repeats pinned to CPU0 under the same frequency
policy. Old default planning costs about 4.43/4.45 microseconds at N128/N256.
The first implementation cost 414/566 microseconds because every candidate
inverted worker prefixes. The corrected default costs **13.03/13.33
microseconds**. It remains roughly three times the previous planner cost, adding
about nine microseconds per stencil call; this is below 0.2% of the reported
N128 kernel time. Exact prefix inversion remains in execution ownership only.

Static assembly preserves packed 256-bit arithmetic in the row leaf. The old
row leaf is 3877 bytes versus 3899 now; both contain no integer division. The
new conservative block wrapper is 336 bytes and calls the row leaf. The optional
whole-block leaf is 4349 bytes, also with no integer division. Its wider compiler
scope has not consistently translated into faster execution. The emitted
planner grows from 30798 to40821 bytes; additional search/model complexity
therefore still has a code-size cost. Function-wide stack-address counts include
intentional source-cache storage and fallback temporaries, not just spills.
These are static full-function observations, not a hot-path profile. No new
MAQAO campaign was run in this pass.

The implementation delivers more balanced ownership and modest measured gains.
It retains experimental controls rather than claiming every proposed model or
kernel boundary improves performance. The remaining YASK gap is substantial;
this pass provides no evidence that scheduling changes alone can close it.

## Artifacts

`results/stencil/macroblock-balance-2026-11-05/` contains frozen before/after
includes and harnesses, build commands and hashes, variant definitions,
inspector output, correctness logs, complete screen/final trials, power
monitoring and static assembly extraction. These local experiment artifacts
are ignored by version control; the plan and report retain the conclusions.
