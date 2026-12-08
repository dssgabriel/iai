# Reductions

Use `iai::md_reduce` to combine contributions along named axes, as in a matrix product or tensor contraction.
The call computes one result per coordinate of the remaining axes and writes it through the output binding.

## Interface

### `iai::md_reduce`

Include `<iai/md_reduce.hpp>` and link `iai::iai`.
Include `<iai/tuning.hpp>` for the overload that takes a storage configuration.

```cpp
namespace iai {
template <std::size_t... ReductionAxes, class... Arguments>
void md_reduce(Arguments&&... arguments);

template <std::size_t... ReductionAxes, auto Config, class... Arguments>
void md_reduce(tuning::configuration_tag<Config> config, Arguments&&... arguments);
}
```

**Arguments**

- `ReductionAxes...` is a nonempty pack of distinct compile-time `std::size_t` axis IDs.
- `config`, in the tagged overload, is a `tuning::configuration_tag<Config>` produced by `iai::tuning::use<Config>()`.
- `arguments...` is a forwarding pack.
  Supply its arguments in this order:
    - `output` is the sole 2-argument `iai::out(view, identity)` or `iai::inout(view)` binding.
      Its view has one dimension per free axis, meaning every axis outside the reduction pack.
      A scalar output is unsupported.
    - `inputs...` is one or more `iai::in` bindings, in updater argument order.
      Every reduction axis must appear in at least one input.
    - `updater` is a callable invoked with an `OutputView::value_type&` accumulator and one `const InputView::value_type&` per input.
      It returns `void`, updates the accumulator, and must support concurrent calls when built with OpenMP.

**Returns**

- `void`

Both overloads execute eagerly and store the results in the output view before returning.
The untagged overload selects a schedule for the operand mappings.
The tagged overload uses the schedule in a valid [experimental storage recommendation](tuning.md) for this workload.

Together the [operand bindings](axes-bindings.md) must cover a dense axis set starting at zero.
Views sharing an axis must agree on its logical extent, and tiled views sharing an axis must agree on its physical tile extent.
Supported mappings for the untagged overload are the four [base tiled layouts](layout-tiled.md), [`layout_tiled_strided`](submdspan.md) views produced by `std::submdspan` (both tile-aligned and unaligned peel/body/remainder subdomains), and `std::layout_stride` mixed with tiled or sliced tiled operands.
The tagged `iai::tuning::use<Config>()` overload requires the exact base tiled layouts selected by `Config`.
Output storage must be disjoint from all input storage.
Static shape conflicts are rejected at compile time.
Debug builds check dynamic shape conflicts and detectable overlap.

## What the call computes

For each coordinate of the free axes, Iai initializes an accumulator from the output binding.
It visits the contributions along the reduction axes and uses the projections to fetch each input value.
The updater defines how to combine those inputs into the accumulator.

Iai chooses traversal and blocking from the operation and operand mappings.
OpenMP builds can give independent output regions to different workers.
Contribution order may vary with the schedule, so it can affect the rounding of a floating-point accumulator.
See the [reduction design strategy](../../../design/iai/md-reduce/strategy.md) for the scheduling details.

## Example

For `c[i, j] = Σₖ a[i, k] × b[k, j]`, bind the free axes `I, J` to the output and reduce over `K`.
The output binding initializes each sum to zero.

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:reduction"
```
