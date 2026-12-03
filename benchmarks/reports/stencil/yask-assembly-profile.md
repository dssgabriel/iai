# YASK versus Iai: assembly and counter diagnosis

2026-11-07. This analyzes the prepared rolling-source implementation. Production
headers were not changed during this investigation. Wider-fragment and padded
layouts below are isolated diagnostic builds, not merged optimizations.

Follow-up: subsequent implementation qualification did not
reproduce the wide driver's timing gain under nanobench, despite equivalent hot
assembly. The timings below describe this profiling protocol; widening alone
has not established a reliable end-to-end benchmark speedup.
A subsequent static audit normalizes actual operand bytes
and identifies temporary traffic and permutation-control loads missed by the
initial instruction-count assessment.

## Findings

The dominant avoidable difference in this case is execution width. Iai's host
policy selects 32 bytes whenever `__AVX__` is defined, including this target with
512-bit support. Consequently it executes two four-double phases per physical
eight-double tile. YASK executes eight outputs per iteration. Both perform the
same 97 FLOPs per output: one multiplication and 48 fused multiply-adds.

A diagnostic selecting 64-byte fragments and asking GCC to prefer 512-bit vectors
reduces the profiled runtime by 44%. The carry budget remains half the register
count: 16 registers, rather than 32. Changing the outer storage stride to reduce
cache conflicts adds a smaller improvement. Together these probes reduce the
observed gap from 2.11x to 1.12x, without an equation DSL or handwritten intrinsics.
This establishes a promising direction for this workload, not a universal width
policy or a benchmark-qualified production improvement.

The residual differences include excessive stack materialization in Iai and
YASK's explicit prefetching. The profiles do not assign independent percentages
to these interacting effects. Macroblock dispatch and OpenMP overhead account
for little of the original gap.

## Experiment and provenance

- Intel Core i5-1135G7; four physical cores, CPU IDs 0–3; four OpenMP workers,
  spread binding, explicit places `{0},{1},{2},{3}`, dynamic teams disabled.
- AC power and the existing Watt configuration: performance governor/EPP,
  minimum and maximum 2400 MHz, turbo disabled. All policy checks passed and
  thermal-throttle counters were unchanged. Counter-pass cycles/reference-cycles
  ratios agree at approximately 0.9898 across implementations and probes.
- Double-precision, radius-eight, 3D axial cross; logical field 256 cubed,
  admitted output region 240 cubed. Identical coefficients, coefficient order,
  hashed input and independent scalar oracle.
- Three warmups, then 24 single-step calls with immutable input. Allocation,
  initialization, validation and teardown are outside the perf region of interest.
  All runs passed: zero bad values; normalized maximum error about 2.95e-16.
  Extra diagnostic padding was checked to remain untouched.
- Separate compute-counter and cache-counter passes, plus cycle sampling for
  the original pair. These are profiling experiments, not reruns of unchanged
  nanobench controls. Each experiment was invoked once and retained.
- Perf inherits counters into all OpenMP workers. Task-clock is approximately
  four times region wall time. Every reported event was scheduled 100%; no
  multiplex scaling. `:u` excludes kernel and hypervisor work.
- GCC `-O3 -march=native -fopenmp`, no LTO. YASK uses the frozen generated
  512-bit kernel from revision `aa34aa56fa3d65257bb774cd4e90e0739cfd4492`.
  The Iai profile's full-span function matches the production function up to
  address relocation and vector-register renaming: 4741 bytes, 638 instructions.

Raw records, executable/source hashes, commands, before/after CPU state, oracle
results, assembly and reports are under
`results/stencil/yask-iai-profile-2026-11-07`.
`counter-summary.json`, `analysis-metadata.json`, `probe-build-commands.json`,
`assembly/profile-production-equivalence.json` and the `run_*.py` drivers
capture the experiment. Rerunning drivers skips existing records.

## Retired work and cache behavior

Counts are summed across workers and normalized by 331,776,000 useful outputs.
Wall time is the compute-counter region divided by 24, not a nanobench median;
MdAPE is unavailable for this profiling protocol.

| Implementation / diagnostic | Profile ms/call | Cycles/output | Instructions/output | Stores/output | L1 load misses/output |
|---|---:|---:|---:|---:|---:|
| Current Iai, 256-bit | 60.35 | 41.25 | 42.99 | 12.16 | 1.364 |
| Same, one extra outer-Z tile | 53.49 | 36.85 | 42.99 | 12.16 | 0.607 |
| Iai, 512-bit diagnostic | 33.73 | 23.19 | 22.82 | 5.98 | 0.672 |
| Same, one extra outer-Z tile | 32.12 | 22.11 | 22.82 | 5.98 | 0.253 |
| Same, YASK-sized outer allocations | 32.82 | 22.52 | 22.83 | 5.98 | 0.188 |
| YASK, 512-bit | 28.62 | 19.41 | 22.87 | 2.69 | 0.064 |

Both original implementations retire exactly the expected packed arithmetic:
Iai's 256-bit arithmetic event is 8,045,568,000; YASK's 512-bit event is
4,022,784,000. The corresponding opposite-width events are zero. Every 512-bit
Iai probe also produces 4,022,784,000 512-bit counts and zero 256-bit counts.
FMA counts twice, so these totals each correspond to 97 FLOPs per output,
consistent with manual inspection of the assembly.

The raw retired-load event is 20.85/output for current Iai and 12.72 for YASK,
but **this event includes software prefetch instructions**. It must not be
presented as a direct comparison of demand reads. Likewise L1/L2/L3 retired
load misses are not DRAM byte counts. See Intel's
[Tiger Lake event definitions](https://perfmon-events.intel.com/platforms/tigerlake/core-events/core/).
YASK's prefetching changes demand-miss behavior without necessarily reducing
total lower-level traffic by the same ratio.

Cycle sampling attributes 97.08% of Iai samples to the full-span kernel and
98.56% of YASK samples to `calc_vectors`. Iai's OpenMP team-barrier wait is
2.40%. Preparation, block enumeration, coordinate fringes and scheduling are
therefore not the main source of the approximately twofold difference here.
Sampling skid prevents assigning an exact stall cost to an individual opcode.

## What the assembly actually does

Addresses below refer to the production Iai executable and frozen YASK shared
library. The profiling Iai function is relocated but structurally equivalent.

| Main-loop property | Iai 256-bit, each phase | Iai 512-bit probe | YASK 512-bit |
|---|---:|---:|---:|
| Outputs/iteration | 4 | 8 | 8 |
| Instructions/iteration | 169 | 178 | 181 |
| Vector FMAs + multiplications | 48 + 1 | 48 + 1 | 48 + 1 |
| Stack-reading instructions | 65 / 62 by phase | 61 | 48 |
| Stack-writing instructions | 47 | 46 | 20 |
| Field-reading instructions | 17 | 13 | 26 |
| Field-writing instructions | 1 | 1 | 1 |
| Permutations/shuffles | 17 | 21 | 20 |
| Software prefetch instructions | 0 | 0 | 26 |

Stack reads include scalar address metadata and arithmetic instructions with
stack operands, not only explicit reload instructions. Field reads count
instructions, not unique cache lines. YASK sometimes reads an aligned field
vector again as a permutation or FMA operand. These static counts explain why
simply minimizing the number of source loads is an insufficient cost model.

Iai's two hot loops are `0x403ef0..0x404484` and `0x404770..0x404cfd`.
Each advances by eight physical elements while writing four outputs. The other
phase traverses the span again for the remaining four lanes. Before arithmetic,
there is a substantial run of rolling-state copies, new source loads and stores
into the complete source cache. For example:

```asm
403ef0: vmovdqa   0x48(%rsp), %ymm3
403f03: vmovdqa64 %ymm31, 0x5e8(%rsp)
403f32: vmovdqa   %ymm3, 0x608(%rsp)
403fba: vmovdqu   (%r10,%rdx,8), %ymm1
404024: vmovdqa   %ymm1, 0x248(%rsp)
```

The neighborhood array and opaque updater do inline. There are no calls or
integer divides in these hot loops. The problem is the resulting liveness and
materialization, not a residual per-point API call. The carry budget constrains
selected cross-iteration state; it does **not** bound the complete source cache,
reconstructed neighbors, coefficients and accumulator that the compiler sees.
The stack frame is 1608 bytes. Widening the execution fragment halves the number
of loop iterations and arithmetic instructions per output, but leaves substantial
stack copying: 46 stack writes per eight outputs in the probe.

YASK's dominant loop is `0x481e0..0x48718`. Its generated code loads aligned
eight-double source vectors, forms cross-tile neighbors with `vpermt2q` and
`valignq`, evaluates the FMA chain, then issues a masked eight-double store:

```asm
481fe: vmovdqa64 (%rax,%r11,1), %zmm11
4822b: vpermt2q  (%rax,%r13,1), %zmm16, %zmm11
48331: vmulpd    coefficient(%rip), %zmm24, %zmm22
4835e: vfmadd132pd %zmm30, %zmm22, %zmm10
       # ... remaining terms ...
48547: vfmadd231pd 0x5c8(%rsp), %zmm28, %zmm5
48552: vmovapd   %zmm5, (%rcx){%k1}
```

YASK also spills and moves rolling state through the stack. Its advantage is
less copying per output and direct consumption of many non-carried source
vectors, rather than keeping every fresh source in a common cache first.
Its generated source declares a 16-vector rolling Z buffer and shifts that
buffer between iterations. It also inserts L1/L2 prefetches ahead of use.
The original Iai has 4.52 times as many retired stores per output; the wider
probe still has 2.22 times as many. Wider stores also move more bytes, so these
instruction ratios are not byte-traffic ratios.

Both kernels have a dependent accumulation chain within each output vector.
That accumulator resets for the next vector: it is not a loop-carried reduction
that would forbid overlap between iterations. YASK does not win here through
fewer arithmetic operations or a different algebraic factorization.

## Outer padding and cache-set conflicts

Both use a physical fold of `2 x 4 x 1` doubles, but their complete storage
mappings are not identical. At logical N=256:

| Mapping | Physical tile grid | J stride, bytes | I stride, bytes | J/I L1 set increments |
|---|---|---:|---:|---|
| Iai packed | 128 x 64 x 256 | 16,384 | 1,048,576 | 0 / 0 |
| Iai Z+1 probe | 128 x 64 x 257 | 16,448 | 1,052,672 | 1 / 0 |
| YASK actual allocation | 130 x 66 x 258 | 16,512 | 1,089,792 | 2 / 4 |

This CPU has a 48-KiB, 12-way L1 data cache with 64 sets and 64-byte lines.
With Iai's original strides, the center, eight other I-axis tiles and four other
J-axis tiles map to one set: 13 distinct source lines already exceed its 12 ways,
before accounting for output and stack state. This occurs at N128 too.

The Z+1 diagnostic retains exactly the original output box and hot-loop code,
changing allocation/mapping strides only. Instructions and stores per output
remain effectively unchanged, while L1 load misses fall by 55% and cycles by
11%. Padding therefore has a demonstrated performance effect consistent with
the cache-set calculation. It also changes other cache/TLB relationships; these
counters do not isolate L1 conflicts as its only effect.

YASK reports allocated spatial extents of `260 x 264 x 258`, including pads
`10/10`, `12/12`, `9/9` around a `240 x 240 x 240` domain. Its allocator rounds
halos to the fold and adds extra vector padding. Its optional odd-inner-vector
padding is **not** active in this allocation: the Z extent is even. Do not
attribute this run to that optional feature.

A further 512-bit probe uses those same outer allocated extents. It reduces
L1 demand misses further but is slightly slower than Z+1 in this screen. Matching
allocation dimensions alone does not reproduce YASK's leading-pad offsets,
prefetches, kernel or scheduling. There is no evidence for blindly copying its
padding constants as a universal policy.

## MAQAO: useful evidence and limits

MAQAO 2026.1.0 CQA, with `uarch=TIGER_LAKE`, identifies the two Iai loops and
YASK's main loop. CSV reports independently confirm the instruction counts,
256-bit versus 512-bit computation, extensive memory operands and YASK's
prefetching. Its FP vector-width efficiency is about 47.6% for Iai and 100% for
YASK. This helped prevent treating the presence of vector instructions as proof
that vectorization was equally effective.

CQA's idealized L1 estimates are 40.5–42 cycles per four Iai outputs and 50.5
per eight YASK outputs. These are far below the measured normalized costs.
They do not model this actual cache-set behavior and are not a runtime prediction
or an additive explanation of the gap. Its `RecMII=1` also must not be read as
the latency of the within-iteration FMA chain. Manual assembly inspection,
hardware counters and the controlled probes supply the missing context.

MAQAO was useful for structural checking. The important additional finding—the
outer-stride conflict—came from inspecting real allocation extents and testing
their consequences, rather than from CQA identifying a new optimization.

## General improvements justified by this investigation

1. Separate target vector width from carry-register capacity. Support a portable
   target/resource policy and verify compiler code generation. Retain the
   half-register carry default; avoid an unconditional 256-bit fragment cap on
   targets where wider execution is useful. The diagnostic changes both the
   fragment policy and GCC's preferred vector width, so neither change alone
   has been independently qualified here.
2. Separate carried source state from transient source access. Prepare constant
   selectors and transitions, but avoid storing every entering/non-carried source
   into the same cache before invoking the updater. Include total temporary
   liveness, copies and store traffic in the cost model, not just carry count.
3. Make padded outer tile strides representable by caller-owned storage mappings
   and usable by planning. Allocation remains outside Iai. Assess associativity
   and stride congruences alongside total footprint; do not specialize for N256.
4. Evaluate bounded, target-controlled prefetching after fixing width and temporary
   traffic. These results show YASK uses it effectively, but do not measure its
   isolated benefit. Preserve a portable fallback and source-access safety.

No public API change, larger register budget, heap allocation, temporal blocking
or stencil-specific equation recognition was needed for the successful probes.
General implementation and benchmark qualification remain future work.
