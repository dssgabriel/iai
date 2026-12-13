# RFC 53: Stencil API ergonomics and multi-step execution

- **Tracking issue:** [#53](https://github.com/dssgabriel/iai/issues/53)
- **Status:** Partial implementation, 2026-11-03. The `cross`, `star` and `box`
  shortcuts in section 2, compact brace/tuple-like declarations and
  `stencil<points>` are implemented. Multi-step execution remains proposed. The
  brace-deduction mechanism has been checked with GCC and Clang in C++23 mode.
  The current API is documented in [stencil.md](../../../docs/src/api/stencil.md).

## 1. Compact neighborhoods

Support the requested spelling without a fixed arity limit:

```cpp
enum Axes { I, J, K };

constexpr auto points = iai::neighborhood<I, J>(
    {-1, 0}, {0, -1}, {0, 0}, {0, 1}, {1, 0});

iai::stencil<I, J>(output, input, points, update);
```

Bare braces are not `std::tuple` objects. Here they can bind to a pack of
array references, allowing deduction of the number of points and checking the
dimension of each point:

```cpp
template<std::size_t... Axes, std::size_t... Dimensions>
  requires (sizeof...(Dimensions) > 0
            && ((Dimensions == sizeof...(Axes)) && ...))
constexpr auto neighborhood(
    const std::ptrdiff_t (&... points)[Dimensions]);
```

The production overload also applies the current valid-axis checks.
It copies the values into the fixed-size value descriptor; references
to the argument arrays do not escape. No heap storage or initializer-list-based
runtime point count is needed. Preserve the existing array-of-points spelling
and typed-offset overload. Actual `std::array`/`std::tuple`/`std::pair` points are also admitted through
constrained tuple-like overloads, with exact rank and integral coordinate types
whose entire range fits `std::ptrdiff_t`. Wider integer types require explicit
validated conversion; brace points retain C++ narrowing diagnostics.

There are two separate notions of compile-time knowledge:

- This `constexpr` object has constant values and a statically known rank/count.
  Passing it as an ordinary function argument does not make its values template
  arguments. Inlining may expose those values, but cannot guarantee the static
  executor path across outlined helpers.
- For guaranteed custom-footprint specialization, use the value-template overload:

  ```cpp
  iai::stencil<points>(output, input, update);
  ```

The latter infers axes from the descriptor and promotes its structural constant
value into the existing static analysis. It does not need a different kernel
contract. The original `stencil<I,J>(..., points, ...)` remains supported for
runtime offsets and existing callers. The old `offsets<offset<...>...>` spelling
stays compatible but ceases to be the primary introductory example.

## 2. Common patterns

Implemented: `iai::cross<Rank, Order>`, `iai::star<Rank, Order>` and
`iai::box<Rank, Order>`, with order defaulting to one. Their agreed geometry,
lexicographic ordering, point counts, axes and defining diagrams are maintained
in the public [pattern reference](../../../docs/src/api/stencil.md#defining-point-sets).

These descriptors already preserve static metadata through the existing
single-step executor. Axis rebinding for a different valid permutation remains
future work; relabeling must not silently transpose coordinates.

The current 3D benchmark declares center-first, distance-major offsets, while
helpers use lexicographic order. Geometry equivalence is not an unchanged
array-index substitution for its weighted callback. Any migration must adapt
coefficients/order explicitly and rebuild all comparison binaries from identical
benchmark source, preserving each callback's chosen arithmetic order.

## 3. Multi-step temporal blocking

Use explicit execution state, a reusable plan and caller-visible workspace:

```cpp
constexpr auto points = iai::cross<3, 8>;

auto state = iai::ping_pong(a, b); // a contains the initial field
auto plan = iai::make_stencil_plan<points>(
    state,
    iai::boundary::fixed,
    iai::temporal{.max_depth = 4});

auto workspace = iai::make_stencil_workspace(plan); // explicit allocation

state = plan.run(state, 100, update, workspace);
auto final = state.current();
```

This performs exactly 100 logical Jacobi steps. `max_depth` is a ceiling on
steps processed locally before publishing a block; the planner can select one
when deeper blocking is unsupported or unprofitable. It never changes the
number of requested logical steps. Expose selected depth, work shape, workspace
requirements and fallback reason as inspectable plan metadata.

The plan records neighborhood, mappings, extents, execution policy and boundary
semantics. It does not own field storage or retain field addresses. It can be
reused with compatible execution states. `run` validates state/workspace
compatibility and capacity before execution and does not allocate. Workspace
creation is the explicit allocating convenience; also allow caller-provided
storage with queryable size/alignment and worker-capacity requirements. Ordinary
single-step `stencil` remains allocation-free.

### State and numerical contract

- Initially require two non-overlapping views of the same type, mappings and
  extents, with arithmetic elements/default accessors for the fused path.
  The initial current buffer is `a`; `b` may be uninitialized workspace.
  More general accessors/types use a semantically compatible repeated-step
  fallback or are rejected explicitly if no such fallback is available.
- State carries the current buffer, alternate buffer and completed logical step
  count. Return an updated state rather than promising parity from the number
  of logical steps. A four-step temporal batch can publish into the alternate
  global buffer once; assuming ordinary per-step parity would be incorrect.
- `fixed` preserves the initial current field's boundary bands outside the
  one-step valid interior. Initialize corresponding bands in the alternate
  buffer before use and pin them at every local time level. Count this work in
  end-to-end execution time. It is explicit new multi-step semantics, not a
  change to the existing single-step untouched-output-boundary contract.
- Zero steps return the input state without touching either field. One step
  matches a Jacobi update plus the selected boundary policy. Repeated calls
  continue from the returned current buffer and logical step count.
- Only the returned current field is a complete resulting time level. Do not
  promise that the alternate global field contains the previous logical step.
  Unused scratch/intermediate storage has no public field-value guarantee.
- The existing `updater(neighbors)` form remains valid. Also allow an updater
  with a second `iai::step_context` argument whose `step` is the absolute zero-based
  step being evaluated. Immutable context is identical for redundant evaluations
  of the same logical update.
- Updates must be deterministic functions of declared neighbor values, logical
  context and immutable parameters. No hidden reads/writes through captured
  evolving field views, observable invocation counts or per-step I/O hooks.
  Redundant halo computation can call an update more than once. Each evaluation
  retains the updater's arithmetic order; scheduling is not permission to
  reassociate floating-point expressions.
- Boundary policies with global synchronization or externally observable hooks
  cannot silently enter a fused path. Periodic and time-dependent boundary
  policies require separately specified semantics; `fixed` is the first case.

### Initial executor architecture

First implement a repeated-step reference with an OpenMP team/barrier per time
level, or a persistent team preserving those barriers. Then implement independent
time-blocked output cores with expanded dependency halos in per-worker scratch:

1. Read the batch's global current field into local scratch over the dependency
   cone of an owned output core. For depth `d`, the exact support is a repeated
   Minkowski sum of offsets; asymmetric bounding halos are a legal conservative
   implementation. A physical tile fringe still changes addressing, not domain
   validity.
2. Evaluate `d` local time levels over shrinking valid regions, maintaining fixed
   global boundaries at every level. Adjacent cores may recompute halo values.
3. Publish only each worker's disjoint core into the alternate global buffer.
   Keep global input/output distinct for the whole batch, even for even depths.
   A barrier completes all readers/writers before swapping global roles.
4. Process the remaining logical steps with a shortened batch and return the
   actual current state.

```mermaid
flowchart TD
    Read["Read the core and its dependency halo"]
    Read --> Advance["Advance local time levels over shrinking regions"]
    Advance --> Store["Publish the owned core"]
    Store --> Swap["Synchronize workers and swap buffers"]
```

The cost model must include scratch copies, enlarged halos, redundant arithmetic,
stores and barriers. A depth of four can be unattractive for a wide neighborhood;
deeper blocking is not presumed faster. A future wavefront/trapezoidal backend
can reduce redundant work under the same state/result contract.

Temporal fusion works with nonlinear callbacks satisfying this contract; a new
linear-stencil API is not a prerequisite. An optional linear operator descriptor
would address different algebraic opportunities and is outside this proposal.

## Verification of the proposed syntax

The standalone probe in `results/stencil/design-2026-11-03/neighborhood-syntax.cpp`
checks the exact separate-brace call, structural constant template arguments,
typed promotion and lexicographic static pattern generation. Both commands pass:

```sh
g++ -std=c++23 -Iinclude -fsyntax-only results/stencil/design-2026-11-03/neighborhood-syntax.cpp
clang++ -std=c++23 -Iinclude -fsyntax-only results/stencil/design-2026-11-03/neighborhood-syntax.cpp
```

This probe proves the construction mechanisms. The pattern shortcuts, compact factory and
constant-value stencil overload are covered by library tests. The multi-step
executor remains unimplemented.
