# Storage tuning (experimental)

!!! warning "Experimental API"
    `iai::tuning` is experimental. Its descriptor types, cost model, and recommendation interface currently cover exact-shape `md_reduce` workloads only and are expected to evolve as the [tuning engine RFC](../../../design/iai/tuning/engine.md) matures.

`iai::tuning` compares candidate storage layouts and reduction schedules at compile time for a known workload.
Use the recommendation to allocate operands in the selected layouts and pass its tag to `iai::md_reduce` to execute the selected schedule.

## Interface

Include `<iai/tuning.hpp>` and link `iai::iai` for the recommendation query and tagged reduction overload.
The standalone `iai::tuning` target exposes the descriptor and schedule types in `<iai/tuning/storage.hpp>`.

### `iai::tuning::recommend_storage`

```cpp
namespace iai::tuning {
template <class Workload, class Candidates, class Target = host_target>
[[nodiscard]] consteval auto recommend_storage();
}
```

**Arguments**

- `Workload` is a `reduction_workload` type describing the exact logical shape, the reduction axes, and the operands.
- `Candidates` is a `storage_candidates` type containing the physical layouts to compare.
- `Target` is an optional native scheduler policy type.
  The default `host_target` uses the policy for the current compilation target.

**Returns**

- A recommended configuration with `status == storage_status::recommended` and `valid() == true` if a candidate is selected.
- `unavailable_storage_configuration`, with `status == storage_status::no_legal_configuration` and `valid() == false`, if no candidate is legal.

The query evaluates the candidates at compile time.
It performs no runtime work or allocation.
A valid configuration exposes `tile_extents`, `layouts`, and `schedule`.
The schedule reports the execution path, block extents in physical tiles, working-set bytes, fragment dimensions, and reduction unroll.
The scalar path reports zero block extents and bytes.
Use `layout_type<Index>` and `extents_type<Index>` to declare each operand's view, with the output at index zero.

### Workload and candidate descriptors

```cpp
namespace iai::tuning {
template <auto Extents, class ReductionAxes, class Output, class... Inputs>
struct reduction_workload;

template <class Value, std::size_t... Axes> struct operand;
template <class Value, std::size_t... Axes> struct inout_operand;

template <std::size_t Rank, std::size_t Operands>
struct storage_candidate {
  std::array<std::size_t, Rank> tile_extents;
  std::array<layout_order, Operands> layouts;
};

template <auto... Candidates> struct storage_candidates;
}
```

**Arguments**

- `Extents` is a compile-time array of exact positive logical extents in problem-axis order.
- `ReductionAxes` is a `tuning::axes<Axes...>` pack specifying which axes to reduce.
- `Output` and `Inputs...` are operand descriptor types in call order.
  Supply one output and at least one input.
- `Value` is an arithmetic value type.
  `Axes...` lists axis IDs in view dimension order.
  Use `inout_operand<Value, Axes...>` for an output to be bound with `iai::inout`.
- `Rank` and `Operands` are the problem rank and the number of operands.
  `tile_extents` lists sizes in problem-axis order.
  `layouts` lists one `layout_order` per operand in call order, beginning with the output.
  The available orders are `rtr`, `rtl`, `ltr`, and `ltl`.
- `Candidates...` contains up to 32 compile-time candidate values in preference order for ties.

The descriptors provide the compile-time inputs for `recommend_storage`.
A shared axis uses one tile extent across all operands, and every tile extent must divide that axis's logical extent.
The [reduction axis and storage contracts](md-reduce.md) also apply.

### `iai::tuning::use` and the tagged reduction

```cpp
namespace iai::tuning {
template <auto Config>
  requires (Config.valid())
[[nodiscard]] constexpr auto use() noexcept -> configuration_tag<Config>;
}

namespace iai {
template <std::size_t... ReductionAxes, auto Config, class... Arguments>
void md_reduce(tuning::configuration_tag<Config> config, Arguments&&... arguments);
}
```

**Arguments**

- `Config` is a valid recommendation passed as a compile-time value to `use`.
- `config` is the resulting tag passed as the first argument to `md_reduce`.
- `ReductionAxes...` and `arguments...` follow the [reduction interface](md-reduce.md).

**Returns**

- `use<Config>()` returns `configuration_tag<Config>`.
- `md_reduce` returns `void`.

Constructing the tag selects a schedule without executing it.
The reduction applies that schedule eagerly and stores the result in the output view.
It checks axes, element types, layout types, and default accessors at compile time.
Dynamic views are supported if their runtime extents match the workload.
A mismatch throws `std::invalid_argument` before execution.

## What the query selects

Use the query before allocating views for a reduction with a known shape.
It compares the supplied storage candidates along with their executable schedules.
It prefers eligible fragment schedules and uses estimated input and partial-output traffic to rank them.
Allocate the operands with the selected layouts and pass the tag to run the corresponding schedule.
See the [internal cache policy](../../../design/iai/md-reduce/cache-budgets.md) for the scheduling model.

## Example

Describe a $32 \times 32 \times 32$ `double` matrix product, compare three candidate layouts at compile time, and use the resulting view types and schedule tag in the call.

```cpp
--8<-- "doc_examples.test.cpp:axes"
--8<-- "doc_examples.test.cpp:tuning"
```
