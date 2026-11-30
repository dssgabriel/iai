# Compiler comparison and YASK source audit

2026-11-07. No production code changed. Two low-reasoning agents independently
inspected YASK compiler and runtime sources; the primary agent checked the
recommendations against actual Iai assembly and compiled the current compact
leaf with Clang. The source is the frozen YASK revision
`aa34aa56fa3d65257bb774cd4e90e0739cfd4492`, matching the saved generated kernel.

Terminology clarification (2026-11-16): YASK's "folded storage" is physical
tiled storage in Iai's terminology. The measured `2×4×1` fold corresponds to
our `layout_rtl<2,4,1>` microtile organization, with differences in full allocation
padding and halos. See the [computational model](../../../design/iai/computational_model.md) for the
connection to our tiled layouts and the thesis argument about coordinated
storage, access and reuse. This clarification does not change the experiment.

## Compiler flags

The GCC baseline uses GCC 16.2.1 with:

```text
-O3 -DNDEBUG -march=native -fopenmp -std=c++23
-DMDSPAN_USE_BRACKET_OPERATOR
-DIAI_EXPERIMENT_ENABLE_FOLDED_STENCIL=1
```

The explicit 512-bit build additionally uses:

```text
-DIAI_STENCIL_VECTOR_BITS=512 -mprefer-vector-width=512
```

No explicit fast-math, LTO or PGO flags are passed. Clang 22.1.8 was tested with
the same flags. The useful diagnostic additionally passes `-fno-vectorize`,
which disables its loop vectorizer while retaining SLP vectorization. This is a
whole-translation-unit experiment, not a recommended global library setting.
Compiler default floating-point contraction policies can differ; both generated
packed FMA arithmetic here and passed the independent oracle. No bitwise equality
between implementations is claimed.

The saved winning YASK library also uses GCC, `-O3 -march=native`, OpenMP and
explicit target enables, without fast-math. Its `USE_INTRIN512` implementation
expresses vector operations explicitly; the compiler flag difference does not
explain that advantage. The full command is retained in the original build log.

## Qualified measurements

AC power, existing Watt policy, performance governor/EPP, turbo off, min=max
2400 MHz; delivered APERF/MPERF clocks approximately 2399.5–2399.8 MHz and unchanged
throttle counters. Four physical workers, spread binding and explicit CPU places
0–3; active wait policy. N256, one immutable-input weighted 49-point update over
240³ outputs; unchanged 2×4×1 layout and automatic cache blocks.

Each changed Clang executable ran once: eleven nanobench epochs, at least 50 ms
per epoch and three warmups. Setup and scalar-oracle checks are excluded. All
three runs qualified under the existing 5% MdAPE limit, with zero out-of-tolerance
values and normalized maximum error 2.95e-16. The GCC and YASK AC controls are
reused, preserving their original provenance and protocols.

| Implementation | Median ms | MdAPE | Relative to saved YASK |
|---|---:|---:|---:|
| YASK spatial 512-bit, reused | 28.062 | Not recorded | 1.00× |
| GCC compact Iai 512-bit, reused | 47.800 | 1.41% | 1.70× |
| Clang Iai 256-bit, ordinary flags | 198.342 | 0.36% | 7.07× |
| Clang Iai 512-bit, ordinary flags | 96.109 | 0.42% | 3.42× |
| Clang Iai 512-bit, loop vectorizer disabled | **41.750** | **1.18%** | **1.488×** |

The best Clang median is 12.66% lower than the saved GCC wide control and 56.56%
lower than ordinary Clang wide. The 1.5× YASK threshold is 42.093 ms; the margin
is only 0.343 ms, below the run's dispersion. Treat this as approximately 1.49×,
not a robust strict threshold result. Clang links libomp, whereas GCC links
libgomp; the compiler comparison includes that runtime difference. The two
Clang wide configurations share their runtime. No unchanged control was rerun.

## Assembly: the vectorization axis matters

The ordinary Clang main loop computes across multiple physical tiles. For the
wide build, its gather indices include `[0,8,16,24,32,40,48,56]` doubles: 64-byte
spacing across tiles, rather than contiguous elements inside a physical tile.
It emits 104 gathers per 64 outputs and reserves 18,456 stack bytes. The ordinary
256-bit bulk loops emit 68 gathers per 16 outputs in each phase.

Disabling ordinary unrolling with `-fno-unroll-loops` leaves the same wide main
and tail loops, so that duplicate leaf was not timed. Disabling the loop
vectorizer instead preserves eight-output SLP arithmetic within the physical
tile, reduces the leaf to one four-double gather per eight outputs, and reserves
360 stack bytes. There are no calls in these hot loops.

| Wide main loop | Outputs/iteration | Instructions per 8 outputs | Operand bytes/output | Gathers per 8 outputs | Modeled shuffle cycles per 8 outputs |
|---|---:|---:|---:|---:|---:|
| GCC | 8 | 310 | 905 | 0 | 149 |
| Clang ordinary | 64 | 177.25 | 826.56 | 13 | 32.38 |
| Clang, loop vectorizer disabled | 8 | 231 | 311 | 1 | 52 |
| Saved YASK | 8 | 181 | 586 | 0 | 20 |

The large ordinary Clang loop has fewer normalized instructions and a lower
modeled shuffle demand than GCC, yet measures much slower. Those aggregate
metrics do not describe gather throughput, cache-line coverage or all memory
dependencies. Manual gather inspection was necessary. Memory-operand bytes are
not measured DRAM traffic or physical L1 bus transfers; stack reservations
exclude pushes, red-zone use and alignment adjustments. MAQAO model costs are
not elapsed cycles. All compared arithmetic still performs 97 FLOPs/output.

The best Clang leaf even has fewer instruction operand bytes than the saved
YASK leaf while remaining slower. The next profile should examine input-cache
latency, gather/control dependencies and reconstruction costs; total operand
bytes alone does not rank these kernels. No additive causal breakdown of the
remaining gap is established by this comparison.

The half-register carry policy bounds Iai's selected state, but cannot by itself
prevent the compiler from transforming several traversal iterations together.
An execution plan should communicate its intended vectorization unit to the
backend. A scoped hint on this fragment traversal is a much narrower next
experiment than globally disabling loop vectorization, which would affect
md_reduce and ordinary-storage loops as well. Light neighborhoods may benefit
from loop vectorization; this result does not justify disabling it universally.

## What the YASK source actually contributes

### Whole-vector reconstruction and arithmetic

YASK first derives aligned source vectors and lane selectors, analogous to Iai's
existing recipes. It then selects an explicit vector reconstruction operation.
The winning generated kernel uses 12 immediate alignments and eight two-source
permutations, with one shared permutation control. Identity taps consume a
source vector directly. Arithmetic remains vector-valued through `real_vec_t`;
YASK does not depend on SLP rediscovering a packet from scalar callbacks.

Sources: [vector recipe derivation](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/Vec.cpp#L34),
[reconstruction strategies](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/CppIntrin.cpp#L429),
[vector arithmetic and alignment implementation](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/kernel/lib/realv.hpp#L331).

Portable classifications—identity, contiguous two-source window, two-source
interleave and residual gather—fit Iai's internal plan. They only help performance
when the backend realizes them efficiently. The recent failed array-selector
probe and this compiler comparison demonstrate why metadata alone is
insufficient. A future portable SIMD implementation is a possible realization;
preserving efficient vector operations through the opaque scalar updater still
requires qualification. No updater/API change is needed for the measured Clang
improvement.

### Prefetch the entering source streams

YASK deduplicates source streams by their non-traversal offsets, tracks their
inner-axis frontier and prefetches beyond that frontier after computing the
current packet. In the winner there are 13 requests per cache level: eight x
planes, four y planes and one entering z vector. L1/L2 distances are one/two
physical packets; the entering z positions are z+9/z+10 because the active
stencil reaches z+8. It does not issue a request per scalar tap.

Sources: [frontier prefetch generation](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/Cpp.cpp#L603),
[actual prefetch wrapper](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/kernel/lib/realv.hpp#L961).

This is the strongest remaining runtime mechanism to test without changing the
opaque updater. Iai can derive entering streams from existing recipes and use
bounded integer lookahead offsets. Issuing a hint needs an optional execution-
resource/compiler hook, with a no-op fallback; ISO C++ has no standard prefetch
operation. YASK's intrinsic wrapper and unchecked pointer lookahead cannot be
copied literally. Iai must establish an admitted offset before forming a pointer,
and skip unsupported or out-of-bounds requests. Existing measurements have not
isolated the benefit of prefetching from padding and vector code generation.

### Buffering, arithmetic order and scheduling

YASK groups an inner-axis offset range into a rolling source buffer. Its winning
16-vector buffer fits the current 512-bit half-register budget and matches Iai's
selected carry count. The general YASK range rule has no equivalent cap; this is
not a missing reuse feature to transplant. Early loads are enabled, but simply
issue aligned reads before arithmetic; there is no general liveness-aware
register allocator in the generator.

Its arithmetic reorder heuristic greedily chooses the operand requiring the
fewest new aligned source vectors. CSE, algebraic combination and this reorder
operate on YASK's expression AST. Iai's opaque updater does not supply that AST,
so those transformations are outside the current contract. Both winning kernels
already execute the same 97 FLOPs/output here.

Sources: [buffer construction](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/Cpp.cpp#L449),
[greedy operand ordering](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/Vec.cpp#L134),
[expression passes](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/compiler/lib/Eqs.cpp#L1257).

The frozen runtime uses dynamic block assignment, four outer workers and one
inner worker. Its block/micro/nano/pico sizes all equal 80×16×44, so those names
do not imply extra blocking levels in this winner. Existing Iai ownership is
balanced and the saved profile gives team waits a small share of sampled
compute cycles; scheduling has lower priority. Matching block dimensions already
produced no resolved gain. One-step temporal blocking is inapplicable here.

### Storage and optimizations already present

YASK automatically reserves and rounds halo/vector safety padding even when
optional odd-vector padding is disabled. Its physical allocation is therefore
different from unpadded Iai. The previous matched Iai padding diagnostic already
showed about 5%; it does not account for the whole remaining gap. Iai can support
a nonowning padded mapping, with caller-provided storage, but cannot infer halo,
capacity or alignment guarantees from an arbitrary view.

Sources: [allocation padding rules](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/kernel/lib/yk_var.cpp#L247),
[block loop generation](https://github.com/intel/yask/blob/aa34aa56fa3d65257bb774cd4e90e0739cfd4492/src/kernel/Makefile#L495).

Iai already splits full interiors from clipped tiles and hoists invariant source
addresses. Inspection of the actual GCC loop finds precomputed stream bases,
64-byte induction and no repeated stride multiplication. The initial source-only
suggestion to add address hoisting was therefore demoted. YASK's old cache-model
header explicitly says its model is no longer functional; it is not an optimizer
to import. No evidence supports a broad new cache-shape search or unconditional
extra packet unrolling.

## Recommended order

1. Test a scoped compiler loop policy for the existing fragment leaf, preserving
   SLP and bounding cross-tile vectorization when it exceeds the plan's intended
   resource use. Qualify general neighborhoods and both compilers before changing
   a default. This is the immediate implementation lead supported by measurements.
2. Add an optional, bounded fresh-stream prefetch hook derived during preparation;
   measure one controlled variant using existing controls.
3. Use reconstruction classification and the remaining gather/control traffic to
   guide a portable packet realization if compiler control leaves a material gap.
   Keep the updater opaque for the first two steps.

Detailed agent findings, exact commands, compiler versions, ldd output, source
hashes, assembly, CQA CSVs, gather-index evidence and raw timing records are in
`results/stencil/yask-source-clang-2026-11-07/`. No production header, storage policy,
updater contract or benchmark source changed in this investigation.
