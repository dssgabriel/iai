# `iai::md_reduce`

Include `<iai/md_reduce.hpp>` and link `iai::iai`. The current header-only host
implementation reduces operands stored in the native tiled layouts.

```cpp
#include <iai/md_reduce.hpp>

enum : std::size_t { I, J, K };

iai::md_reduce<K>(
    iai::out<I, J>(C, 0.0),
    iai::in<I, K>(A),
    iai::in<K, J>(B),
    [](auto& result, auto lhs, auto rhs) { result += lhs * rhs; });
```

Each binding lists axes in its mdspan dimension order. In this example `K` is
reduced and `I,J` identify the output coordinates. One eager call completes
before returning.

## Bindings and updater

- `iai::in<Axes...>(view)` binds a read-only input.
- `iai::out<Axes...>(view, identity)` initializes each output accumulator from
  the supplied identity.
- `iai::inout<Axes...>(view)` initializes each accumulator from its current value.

The first argument is the sole output binding, followed by one or more input
bindings and the updater. Bindings do not allocate or access elements when
constructed. The updater receives a mutable accumulator reference followed by
input values in binding order, mutates the accumulator and returns `void`.

For accumulation into an existing result, use the same expression with
`iai::inout<I,J>(C)` in place of `iai::out<I,J>(C, 0.0)`.

## Shape and storage contracts

Axis IDs are compile-time `std::size_t` values whose union is dense from zero.
Axes within a binding and reduction axes are unique. Output axes are exactly
the non-reduction axes, and every reduction axis occurs in an input. Scalar
outputs are not currently supported.

All views sharing an axis must agree on its logical extent and physical tile
extent. Bindings retain their operands' dimension order, including when an
operand projects over only a subset of the problem axes. The current reducer
requires native tiled mappings; ordinary `layout_right`, `layout_left` and
`layout_stride` operands are supported by the stencil API, not this reducer.

The [tiled-layout preconditions](layout-tiled.md) apply. Output storage must not
overlap input storage. Static shape conflicts are diagnosed at compile time;
dynamic conflicts and detectable overlap are asserted in Debug builds.

## Execution and numerical behavior

Iai derives traversal, blocking, vector direction and output ownership from the
bindings and mappings. Builds with OpenMP enabled parallelize independent output
work; reduction axes are not split across workers. The implementation chooses
an eligible optimized executor or its general fallback.

Reduction evaluation may reassociate according to layout and backend. Results
are not guaranteed to be bitwise reproducible across builds, targets or thread
counts. Updaters must support the selected concurrent execution.

The [reduction design strategy](../design/iai/md-reduce/strategy.md) describes
implementation architecture and internal schedule policies.
The [canonical Iai vocabulary](../design/iai/architecture.md#canonical-vocabulary-and-normative-language)
describes physical tiles, output blocks, K stages, and output fragments.

Use [compile-time storage recommendations](tuning.md) when allocating operands
for a known workload and selecting a compatible schedule.
