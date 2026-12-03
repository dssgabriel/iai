# Compile-time storage recommendations for reductions

Include `<iai/tuning.hpp>` and link `iai::iai`. The query selects
physical tile extents, an inner and outer layout order for each operand,
and a compatible reduction schedule. Call it before allocating the views.

```cpp
#include <array>
#include <cstddef>
#include <vector>

#include <iai/tuning.hpp>

namespace tune = iai::tuning;
enum : std::size_t { I, J, K };

using workload = tune::reduction_workload<
    std::array<std::size_t, 3>{64, 64, 128},
    tune::axes<K>,
    tune::operand<double, I, J>,  // output
    tune::operand<double, I, K>,  // A
    tune::operand<double, K, J>>; // B

constexpr auto row_major = tune::storage_candidate{
    std::array<std::size_t, 3>{4, 8, 64},
    std::array{tune::layout_order::rtr, tune::layout_order::rtr, tune::layout_order::rtr}};
constexpr auto native_packed = tune::storage_candidate{
    std::array<std::size_t, 3>{8, 16, 64},
    std::array{tune::layout_order::rtr, tune::layout_order::rtl, tune::layout_order::ltr}};

using candidates = tune::storage_candidates<row_major, native_packed>;
constexpr auto config = tune::recommend_storage<workload, candidates>();
static_assert(config.valid());

using selected = decltype(config);
using c_view = std::mdspan<double, selected::extents_type<0>, selected::layout_type<0>>;
using a_view = std::mdspan<double, selected::extents_type<1>, selected::layout_type<1>>;
using b_view = std::mdspan<double, selected::extents_type<2>, selected::layout_type<2>>;

void example() {
    std::vector<double> a_storage(64 * 128, 1.0);
    std::vector<double> b_storage(128 * 64, 2.0);
    std::vector<double> c_storage(64 * 64);
    a_view a(a_storage.data());
    b_view b(b_storage.data());
    c_view c(c_storage.data());
    iai::md_reduce<K>(
        tune::use<config>(),
        iai::out<I, J>(c, 0.0),
        iai::in<I, K>(a),
        iai::in<K, J>(b),
        [](auto& value, double x, double y) { value += x * y; });
}
```

## Workload and storage candidates

Specify logical and physical extents in problem-axis order. List operands
in call order, starting with the output. Each operand lists its axes in
view dimension order. Use `inout_operand` as the output descriptor for
an `iai::inout` binding. The query supports arithmetic values, exact
positive extents, and up to 32 candidates. A shared axis has one physical
tile extent across all its operands. [Native layout orders](layout-tiled.md)

The default `host_target` uses the current compilation target and native
scheduler policy. Supply a policy as the third template argument to
`recommend_storage` to use explicit resource budgets. The query skips
illegal candidates, prefers native fragment execution over the scalar
fallback, and ranks the selected schedules by estimated input and
partial-output traffic using reuse within each work item. Candidate order
breaks ties. If all candidates are invalid, `config.valid()` is false
and its status is `storage_status::no_legal_configuration`. For implementation
details, see the [internal cache policy](../design/iai/md-reduce/cache-budgets.md).

## Apply the result

The recommendation exposes `tile_extents`, `layouts`, and `schedule`.
The schedule includes the executor, block extents in physical tiles,
working-set bytes, and the configured fragment and local unroll.
The scalar fallback uses one accumulator and reports zero block extents
and bytes. `layout_type<I>` and `extents_type<I>` give the existing
layout and mdspan extents types for operand index `I`.

Allocate and fill the views in the selected layouts. Pass
`use<config>()` to execute the recommended schedule. The tagged call
checks the axis bindings, value types, layout types, and default accessor
at compile time. Dynamic views can use the exact recommended shape.
The call checks their extents once at the operation boundary and throws
`std::invalid_argument` if they differ. [Reduction contracts](md-reduce.md)

The standalone `iai::tuning` target provides the standard C++ workload,
candidate, and schedule types in `<iai/tuning/storage.hpp>`.
See the [tuning engine design](../design/iai/tuning/engine.md) for implementation
plans and open questions.
