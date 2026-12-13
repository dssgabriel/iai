# Stencil Optimizations Unlocked by Pure Value-Returning Callables

Internal design and performance notes for the pure value-returning
`iai::stencil` executor. The public contract is in the
[stencil guide](../../../docs/src/api/stencil.md).

## 1. Contract and baseline

`iai::stencil` uses one-argument `iai::out<Axes...>(dst)` and
`iai::in<Axes...>(src)` bindings over disjoint storage. The pure updater
receives neighbors in descriptor order and returns a value assignable to the
destination reference. The updater may read immutable parameters. Only the
executor's assignment accesses destination storage. The single-step call
preserves the output halo.

For four-thread timings of the current workloads, see the
[M3 benchmark report](../../../benchmarks/reports/stencil/m3-cross-star-box.md).

## 2. Destination aliasing and portable traversal

- The outlined native packet and microtile kernels restrict their source and
  destination pointers. Clipped microtile fringe views derive their handles
  from those pointers as well. The affine kernel also
  receives restricted pointers at its outlined block boundary.
- For ordinary affine operands with `layout_stride` output, select a common
  unit-stride axis once per call. Size blocks along that axis and permute the
  local loop axes after binding tap origins in logical order.
- A single center tap can use a flat loop for ordinary operands with equal,
  exhaustive, unique mappings. This retains the stencil overlap contract and
  one-element neighbor array. Mismatched or nonexhaustive mappings keep their
  usual coordinate traversal.

A future device executor can use the same common-stride selection to assign
adjacent output addresses to adjacent threads. The flat path also fits a
one-thread-per-output traversal.

Measured traversal and code-generation results are in the
[M3 report](../../../benchmarks/reports/stencil/write-only-traversal-m3.md).

## 3. Experiment: decoupled evaluation and stores

Packet and rolling-fragment kernels can evaluate a bounded array of output
scalars before committing the lanes. Try this with nonvolatile default
accessors, built-in conversions, and nonthrowing evaluation and assignment.
Convert to the output scalar while each neighbor array is alive. Generic
assignments and potentially throwing evaluations use the direct expression.

Measure against the restricted direct-store path with GCC and Clang, including
`star` r=8 and `box` r=1 for register-pressure regressions. Use nonthrowing
benchmark equivalents to exercise the prototype. One output per GPU thread
allows contiguous stores across threads without requiring a per-thread array.
The [M3 experiment](../../../benchmarks/reports/stencil/write-only-traversal-m3.md#staging)
showed layout- and compiler-dependent tradeoffs. The production leaves use
direct assignment.

## 4. Experiment: non-temporal stores for large grids

A target-specific opt-in policy can stream full aligned cache lines from dense,
unit-stride scalar output spans when the input-plus-output footprint exceeds a
configured cache threshold. Ordinary stores handle the head and tail of each
worker's span. An x86-64 implementation must fence each worker that streams
before completion. Validate DRAM traffic and throughput on each target,
including in-cache and immediately reused outputs, before changing defaults.

---

## 5. Deferred experiment — Explicit SIMD Vectorization via EVE

This proposal applies to the write-only destination contract.

### Motivation

Today, `iai::stencil` relies entirely on compiler auto-vectorization and SLP
over scalar `std::array<T, P>` invocations. While compile-time halo splitting
and vector-folded microtiles already give GCC/Clang good SLP opportunities on
simple linear stencils, auto-vectorization remains fragile on:

- nonlinear stencils (divisions, `min`/`max`, `abs`, `sqrt`, conditionals),
- wider microtile fragments where compilers drop back to scalar or emit
  suboptimal shuffles, and
- mixed GCC vs. Clang SLP heuristics.

With the old mutating `[](double& out, auto neighbors)` API, the scalar output
type `double&` was baked into the user callback signature. With the new pure
generic lambda:

```cpp
[](auto neighbors) {
  auto [north, west, center, east, south] = neighbors;
  return 0.5 * center + 0.125 * (north + west + east + south);
}
```

the **exact same user callable** can be instantiated directly over SIMD wide
types without changing user code.

### Why [EVE](https://github.com/jfalcou/eve) (`jfalcou/eve`)

Instead of waiting on uneven compiler/stdlib availability of C++26 `std::simd`,
target **[EVE (Expressive Vector Engine)](https://github.com/jfalcou/eve)** for
explicit, portable SIMD codegen across x86-64 (AVX2, AVX-512) and AArch64
(NEON, SVE):

- Header-only C++20/23/26 library with mature GCC and Clang support.
- Provides fixed-width `eve::wide<T, eve::fixed<N>>` matching Iai's compile-time
  packet and microtile lane widths (`Width`, `plan.lanes`), aligned/unaligned
  `eve::load` / `eve::store` (including `eve::masked` / `eve::keep_first` for
  clipped tile tails and non-temporal `eve::stream` store decorators!), and
  full SIMD math functions (`eve::fma`, `eve::abs`, `eve::sqrt`,
  `eve::if_else`, etc.).

### Integration architecture (optional dependency, zero breakage)

1. **Opt-in CMake dependency:**
   - Add `option(IAI_ENABLE_EVE "Enable explicit SIMD backend via EVE" OFF)` in
     `CMakeLists.txt` (define `IAI_HAS_EVE` on `iai` when enabled; keep Iai
     zero-dependency by default).
2. **Compile-time callable probe with automatic scalar fallback:**
   - Define a `consteval` trait `detail::eve_vectorizable_stencil<Output, Input, Points, Updater, Lanes>()`:
     - Requires `std::default_accessor` on both operands and EVE-supported
       scalar `Input::value_type` / `Output::value_type`.
     - For `iai::out`: checks
       `std::is_invocable_v<Updater&, std::array<eve::wide<InT, eve::fixed<Lanes>>, Points::size>>`
       and that the return type is `eve::wide<OutT, eve::fixed<Lanes>>` (or
       convertible to it).
   - **Zero API breakage:** If a user passes a scalar-typed lambda (e.g.
     `[](std::array<double, 5> n) -> double`) or calls non-EVE scalar functions
     inside the lambda, the probe evaluates to `false` and Iai **silently falls
     back** to the existing scalar/SLP packet and microtile paths.
3. **Three direct lowering sites:**
   - **Vector-folded microtile fragments (`include/iai/detail/stencil_microtile.hpp`):**
     `stencil_fragment_update` and `stencil_microtile_update_fragment` already
     materialize contiguous `plan.width`-lane chunks into `cache` and `fresh`!
     When `eve_vectorizable_stencil` holds for `Lanes = plan.width` (or native
     `eve::expected_cardinal_v<T>`):
     - Load each tap directly as `eve::wide<InT, eve::fixed<Lanes>>` from the
       chunk slots (no per-lane scatter into scalar `std::array`s).
     - Invoke `updater` **once** per fragment phase instead of `plan.lanes`
       times.
     - Store the returned `eve::wide<OutT, eve::fixed<Lanes>>` directly to
       `destination + base + plan.offset` (using `eve::keep_first(plan.lanes)`
       on short final phases, and optionally `eve::stream` when Optimization 3
       triggers!).
   - **Row-packet interior spans (`include/iai/detail/stencil.hpp`):**
     In `stencil_segment_loop` (`Simd == true`) and `stencil_packet_loop`,
     process full `eve::expected_cardinal_v<OutT>` chunks with `eve::load` /
     `eve::store` and handle the short tail with either `eve::keep_first(rem)`
     or the existing scalar loop.
   - **Extension to `iai::md_map` (`include/iai/detail/md_map.hpp`):**
     The exact same `eve::wide` probe applies to `flat_dense`,
     `affine_strided`, and `tiled_aligned` paths in `iai::md_map` (broadcasting
     omitted-axis scalars automatically into `eve::wide` operands).

### Risks & guardrails

- **Compile time & preprocessed size:** Isolate EVE headers behind
  `#if defined(IAI_HAS_EVE)` in a dedicated internal detail header (e.g.,
  `include/iai/detail/stencil_eve.hpp`) so non-EVE builds incur zero compile
  cost.
- **Mixed value types (`float` input → `double` output):** Ensure
  `eve::wide<InT, eve::fixed<N>>` and `eve::wide<OutT, eve::fixed<N>>` use the
  same lane count `N` (`eve::fixed<N>`), not mismatched native cardinals.
- **Floating-point rounding / FMA contraction:** Document that EVE evaluation
  matches IEEE-754 lane-wise semantics while permitting hardware FMA where
  enabled by compiler flags, consistent with existing SIMD tests.

---

## 6. Downstream Architectural Synergies

Beyond single-step CPU stencils, the pure value-returning contract also
simplifies two tracked RFCs:

- **Multi-step temporal blocking (`design/iai/stencil/api-proposal.md`, `#53`):**
  Pure `fn(neighbors) -> value` callables with no output-initialization state
  can be evaluated directly into scratch tiles / diamond-tiled buffers across
  time steps `t -> t + 1 -> ... -> t + k` without altering the user callable.
- **GPU / accelerator offload (`design/iai/accelerator-offload.md`, `#28`):**
  Each device thread evaluates a pure expression in registers from shared-memory
  or cached neighbor loads and performs a single coalesced store to global
  memory.

---

## 7. Verification

- Run GCC and Clang Debug and Release tests, the Kokkos mdspan configuration,
  ASan/UBSan, and OpenMP TSan where supported.
- Compare each performance change against a matching write-only baseline.
  Verify dispatch with the intended layout and neighborhood, inspect generated
  code, and report interleaved timing runs under `benchmarks/reports/stencil/`.
