# Native packed panels on Tiger Lake

Staging had the larger effect in the GEMM pilot. At N=512 with
`(M,N,K)=(4,8,64)` physical tiles, changing the operand layout reduced
staged median time by 3.84%. The complete pair had a 2.56% nominal loss
with the packed layouts and about 2% dispersion on each row. That loss
remains unresolved. The batched follow-up and all three larger GEMM
pairs also remain unresolved because at least one row per pair
exceeded the dispersion limit.

## GEMM pilot

The control uses `layout_rtr` for A, B, and C. The packed-panel variant
uses `layout_rtl<4,64>` for A, `layout_ltr<64,8>` for B, and the same
`layout_rtr<4,8>` for C. Both variants use the same logical bindings,
FP64 values, `4×8` register fragment, and two-step K unroll. The driver
copies the same logical input values into the designated layouts before
timing the reduction.

| Executor | Control median | Packed median | Packed time change |
|---|---:|---:|---:|
| Complete | 3.838 ms / 69.94 GFLOP/s / 2.01% MdAPE | 3.936 ms / 68.20 GFLOP/s / 2.06% MdAPE | 2.56% higher, unresolved |
| Staged | 2.453 ms / 109.43 GFLOP/s / 0.49% MdAPE | 2.359 ms / 113.80 GFLOP/s / 1.07% MdAPE | 3.84% lower |

Complete execution assigns 8,192 output work items. Each keeps one
fragment live across eight K tiles and stores its result once. The
staged block `(4,4,2)` assigns 512 output work items, with four
128-step K stages under each. Its projected A+B+C footprint is 52 KiB
per stage. It binds each input tile for use by several output tiles and
stores partial output between stages. Staging reduced median time by
36% for the control and 40% for packed panels. Those comparisons hold
the layout fixed and change the execution scope. [GEMM driver](../../gemm.cpp)

### What the assembly shows

Both complete leaves use eight packed ZMM FMAs per two-step K loop.
Both staged layouts use the same eight per loop and two loop bodies per
leaf in the fixed two-tile first-stage and continuation specializations.
The inspected leaves have no vector stack accesses. B uses two
contiguous vector loads per two-step loop. A feeds the FMAs through
scalar memory broadcasts. For each K step, the four A row values are
512 bytes apart in the control and 8 bytes apart with the packed
layout. These changes leave the number of broadcasts the same.

For a fixed J tile, B's distance between consecutive K tiles drops from
256 KiB to 4 KiB. The complete leaf advances the B pointer using the
layout's tile stride. The staged leaves still load tile addresses from
their bound descriptors at K-tile boundaries. The measurements combine
the two operand-order changes. The separate costs of the A and B changes
remain open. [Complete leaf](../../../include/iai/detail/native_tiled_fragment_reduce.hpp)
[Staged leaf](../../../include/iai/detail/native_tiled_staged_fragment_reduce.hpp)

## Batched contraction check

The follow-up used `benchmarks/tensor_contraction.cpp` at
`B=M=N=K=128`, with physical tiles `(1,4,8,64)` and explicit
staged blocks `(1,4,4,2)`. Both rows use the same `B(k,b,j)` view
and `(Batch,J,I)` output ownership order. In this view, the packed B
mapping reduces the distance between K tiles from 8 MiB to 4 KiB at
fixed batch and J tile. The 4,096 output owners each execute one
stage spanning both K tiles. The timed path therefore uses the
first-stage leaf, which emits packed ZMM FMAs for both layouts.
Both rows match the reference bit for bit across 2,097,152 outputs.
[Contraction driver](../../tensor_contraction.cpp)

| Layout | Median ms | Nominal GFLOP/s | MdAPE | Epochs below 50 ms |
|---|---:|---:|---:|---:|
| Control | 7.351 | 73.04 | 5.50% | 2 |
| Packed | 5.633 | 95.31 | 5.68% | 3 |

Both rows failed the timing criteria. The control shifted to
5.21–5.44 ms/op in its final five epochs, overlapping the packed
row's 5.26–5.63 ms/op over the same epoch positions. That shift makes
the 23% median gap unreliable. Active per-core averages were
2.3991–2.3998 GHz, peak temperature was 60 °C, and throttle
counters stayed at zero. The timing variation remains unexplained.

Keep native packed layouts as a tuning candidate for staged GEMM.
The result covers one aligned shape, one compiler, and a specific
block schedule. To attribute the staged difference, a later experiment
can change A's inner order and B's outer order separately with the same
block. A batched recommendation requires a valid matched contraction
pair.

## Measurement protocol

The timed GEMM harness was a temporary copy of `benchmarks/gemm.cpp`.
It used the stock input initialization and elementwise reference method,
with concrete layouts and exact executor calls. All 262,144 result
elements per case matched the reference in the timed build's check mode.
The run verifies the axis projections, layout strides, output work
counts, and worker affinity. The timed scope includes worker
synchronization and excludes allocation, input copies, and validation.
GEMM throughput uses nominal work of `2N³`.

Clang 23.1.5 compiled FP64 kernels with `-O3 -march=native
-fopenmp -ffp-contract=fast -mprefer-vector-width=512`. Four libomp
workers occupied physical CPUs 0–3 on the Core i5-1135G7 on AC. The
effective Watt profile used performance settings, a fixed requested
2.4 GHz, and disabled turbo. GEMM active per-core averages were
2.3983–2.3997 GHz. Peak sampled temperature was 61 °C and throttle
counters stayed at zero.

The accepted runs used one process per case, four warmups and 31
nanobench epochs with a 65 ms configured target and a 3% MdAPE limit.
The shortest accepted GEMM epoch was 63.637 ms. The initial
control-complete invocation had built-in nanobench performance counters
active and three epochs shorter than 50 ms. Its raw results and binary
are archived. All four accepted GEMM rows use the same corrected build.
Both benchmark builds compile nanobench revision
`cecfe34774cbc9bcb9b4704824801ab573091a83` with those counters disabled.
The contraction pair used the same timing settings and nominal
work of `2N⁴`.
Raw JSON, assembly, scripts, build commands, hashes, reference checks,
and CPU records are in `local-artifacts/gemm-packed-pilot.9D7aSg/`.

## Staged GEMM beyond the last-level cache

The scale-up keeps the physical tiles `(4,8,64)`, fragment `4×8`,
two-step K unroll, and explicit staged block `(4,4,2)` from the N=512
pilot. It increases the square GEMM size. The larger cases use the
driver's ascending-K `naive_ikj` as a faster row-major reference.
Allocation, preparation, and validation remain outside the timed scope.

| N | Whole A+B+C | Output work items | K stages per work item | A+B over one owned I block and J block across all K |
|---:|---:|---:|---:|---:|
| 512 | 6 MiB | 512 | 4 | 192 KiB |
| 1024 | 24 MiB | 2,048 | 8 | 384 KiB |
| 2048 | 96 MiB | 8,192 | 16 | 768 KiB |
| 4096 | 384 MiB | 32,768 | 32 | 1,536 KiB |

The projected footprint of one stage is 52 KiB at every size.
The last column counts the distinct inputs for one 16-row A stripe
and one 32-column B stripe, across all K. The stage loop reads those
stripes in pieces. The output traversal reuses the B stripe across
consecutive I blocks. At N=4096, the combined stripe size exceeds the
core's 1.25 MiB L2. These are footprint estimates. They do not
determine how much data stays resident. Changing N also changes the
number of stages, output work, and tile strides, so cross-size changes
cannot be attributed to cache capacity alone.

| N | Row-major median / MdAPE | Packed median / MdAPE | Packed median time change |
|---:|---:|---:|---|
| 512 | 2.453 ms / 0.49% | 2.359 ms / 1.07% | −3.84%, reused |
| 1024 | 21.568 ms / 4.44% † | 21.208 ms / 1.69% | −1.67%, unresolved |
| 2048 | 208.992 ms / 6.28% † | 189.885 ms / 10.46% † | −9.14%, unresolved |
| 4096 | 1,706.108 ms / 3.93% † | 1,604.607 ms / 5.61% † | −5.95%, unresolved |

† marks runs that exceeded the predeclared 3% MdAPE limit.
The N=1024 control has a slow section around 24–26 ms/op between
sections around 21 ms/op, and the packed run begins with similar
slow epochs. At N=2048, both layouts have epochs around 167–175
ms/op and around 210–225 ms/op. The raw medians conflate these
runtime changes with the comparison of layouts.

All N=1024 and N=2048 outputs matched the reference exactly. All
epochs exceeded 50 ms. Core frequencies averaged 2.39982–2.39996
GHz per invocation, peak sampled temperature was 59 °C, and the
runs had unchanged AC power and zero throttle events. Their raw
records and assembly are in
`local-artifacts/gemm-packed-pilot.9D7aSg/larger.bxpyD1/`.

Both N=4096 layouts matched all 16,777,216 result elements. AC
disconnected during the first control window, before nanobench
emitted a timing. After AC stabilized, both layouts ran with the same
binary and settings. Each resumed invocation completed 31 epochs
above 50 ms, with active clocks at 2.39995–2.39999 GHz, a peak
temperature of 64 °C, and zero throttle events. Host snapshots show
activity on SMT siblings in both windows. They do not identify the
cause of within-run dispersion. The interrupted and resumed records
are in `local-artifacts/gemm-packed-pilot.9D7aSg/cache-crossing.GALsNw/`.

### Implementation conclusions

1. **Expose native packed layouts as storage candidates.** Return
   operand-specific inner and outer order as well as tile extents from
   `recommend_storage`. Keep the current general default. The reliable
   staged GEMM gain is specific to the N=512 pair. The layouts already
   work with the native executor, and reuse by a producer can avoid
   repacking on subsequent calls.
2. **Rank execution and storage together.** Prioritize output ownership
   and K stage length. Model the footprint of one stage and the data
   reused across work items separately. Include both K and free-axis
   tile strides in the traversal cost. For example, at N=4096 packed B
   lowers the K-tile step from 2 MiB to 4 KiB and raises the J-tile
   step from 4 KiB to 256 KiB. A capacity-only score assigns the same
   stage footprint to those layouts.
3. **Keep the current fragment kernel for this shape.** Both layouts
   retain packed ZMM FMAs and contiguous B vector loads at fixed
   physical extents. Attribute any stable large-size gain using A-only
   and B-only cases at a size with a resolved matched pair. A separate
   profile can establish whether addressing, binding, or memory
   locality is the next executor bottleneck.

Static extents and strides can feed these choices at compile time.
Dynamic extents can select a bounded schedule at the operation
boundary. [Iai tuning engine specification](../../../design/iai/tuning/engine.md)
