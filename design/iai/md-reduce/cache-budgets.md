# Manual Iai cache-budget tuning

For the proposed independent tuning module, compile-time storage recommendations,
and calibration workflow, see the [Iai tuning engine specification](../tuning/engine.md).
The controls below describe the current implementation.

The defaults live in `host_native_tiled_schedule_policy` in
`include/iai/detail/native_tiled_execution_policy.hpp`. They are usable
resource budgets, not detected hardware cache sizes:

```cpp
static constexpr std::size_t COMPLETE_REDUCTION_BUDGET_BYTES = 256 * 1024;
static constexpr std::size_t CACHE_BLOCK_BUDGET_BYTES = 256 * 1024;
static constexpr std::size_t REDUCTION_STAGE_BUDGET_BYTES = 256 * 1024;
static constexpr std::size_t REDUCTION_STAGE_TILES = 4;
```

For experiments, derive an internal policy and pass it as the third template
argument to `detail::dispatch_native_tiled_reduce<Axes, Override, Policy>`.
The public `md_reduce` expression is unchanged. Cache-only policies using the
two original budget fields still work; derive from the default policy to
override fragment/stage parameters individually.

`VECTOR_BYTES`, `FRAGMENT_ROWS`, `FRAGMENT_VECTORS`, and
`REGISTER_BUDGET_BYTES` independently describe accumulator shape. The default
uses 32-byte vectors on AVX targets and 16-byte vectors on SSE2/AArch64.
On AVX-512VL targets, Clang uses two vectors per row and other compilers use
four. This gives FP64 fragments of `4×8` and `4×16` respectively for outputs
with at least two axes. Targets without AVX-512VL use two vectors per row.
The accumulator must fit the register budget. The fragment policy sets the
accumulator shape independently of compiler options such as
`-mprefer-vector-width=512`. See the
[reduction tuning comparison](../../../benchmarks/reports/md-reduce/tuning-comparison-2026-11-18.md)
for the measured tradeoff.

The local reduction unroll, `REDUCTION_UNROLL`, defaults to two and must be
between one and eight. `MIN_OUTPUT_WORK_ITEMS` defaults to four. The bounded
search grows individual output axes and pairs of output axes. For each output
shape it considers independent stage lengths up to `REDUCTION_STAGE_TILES`
on the innermost mapping-ordered reduction axis. Stage lengths 1, 2, and 4
have static specializations. Other lengths use the generic stage path.

The selector checks the peak footprint of a stage against the cache budgets.
It ranks feasible schedules by projected input traffic and partial-output
loads and stores, including short final blocks. For staged execution it can
credit input reuse between adjacent output work items. This estimate requires
the two projected regions across the full reduction to fit the output reuse
budget, enough output work for pairs, and an input invariant along the
fastest-varying output axis. A target policy can provide
`OUTPUT_REUSE_BUDGET_BYTES` separately from the stage and cache-block
budgets. The field defaults to the policy's `CACHE_BLOCK_BUDGET_BYTES`
when omitted. Set it to zero to disable the reuse estimate.

The reuse budget describes data retained between work items on a worker.
Set it from the usable cache capacity at that scope, accounting for sharing
and concurrent activity. A larger reuse budget leaves stage admission
and the complete-path cutoff independent. The generic default uses 256 KiB
at all three scopes, so automatic staging receives no adjacent-block
reuse credit under that policy.

Fully static bindings select the schedule at compile time. Dynamic bindings
use the same bounded search at dispatch.

The executor caches at most 64 projected tile handles per operand. These
descriptors contain no copied operand elements. If even a single physical
tile set exceeds the cache budget, the policy falls back to the direct unit
executor. Native tiled mappings still require strictly positive, divisible
logical extents.

The GEMM benchmark accepts `iai-auto`, `iai-complete`, `iai-blocked`, and
`iai-staged` to compare schedules. `iai-blocked` remains input-stationary;
`iai-staged` keeps accumulators across a bounded group of reduction tiles.
Automatic execution retains complete fragments for small footprints, uses
stages for compatible multi-axis outputs with large footprints, and retains
the input-stationary choice for rank-one outputs. These deterministic defaults
remain tuning starting points, not universal performance guarantees.
