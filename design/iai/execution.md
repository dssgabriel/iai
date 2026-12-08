# RFC 29: Composable execution with `std::execution`

- **Tracking issue:** [#29](https://github.com/dssgabriel/iai/issues/29)
- **Status:** Proposal

Because operand bindings and operation descriptors are already lazy, Iai's
model extends naturally to C++26 sender/receiver execution (`std::execution`,
prototyped against NVIDIA [stdexec](https://github.com/NVIDIA/stdexec) and
[beman::execution](https://github.com/bemanproject/execution)):

- **Eager vs. deferred entry points:** `iai::md_reduce` (and peers) remain
  eager terminal convenience functions; deferred factories such as
  `iai::make_md_reduce` return a cold sender that performs no element access,
  scheduling, or allocation until connected and started.
- **Shared provider-independent descriptor:** Both eager and sender APIs lower
  through one concrete operation descriptor (e.g., `md_reduce_operation`) that
  holds the bindings and updater by value without depending on any execution
  provider namespace:

```mermaid
flowchart TD
    Inputs["Projected bindings, identity, and updater"] --> Descriptor["md_reduce_operation"]
    Descriptor --> Host["Eager host execution"]
    Descriptor --> Sender["Sender or provider adapter"]
```

- **Sender semantics:**
  - *Completion channels:* `set_value()` on success (no returned value; the
    caller owns the output `mdspan`), `set_error(error)` on scheduling or host
    execution failure (output may be partially modified—non-transactional), and
    `set_stopped()` when cancellation wins before mutation begins (unstoppable
    once mutation starts).
  - *Lifetime:* Senders store lightweight non-owning descriptors; the caller
    must keep operand allocations, custom accessor state, and execution
    contexts alive through completion.

## Three integration levels

1. **Level 1 — Opaque leaf sender:** Connects and runs the blocking host
   executor inside `start`, then signals `set_value`. Enables task-graph
   composition (`then`, `when_all`, `let_value`, coroutines, `sync_wait`), but
   hides internal parallelism from the scheduler.
2. **Level 2 — Scheduler-aware block execution:** Lowers the flattened set of
   disjoint output blocks through the provider's `bulk(output_block_count)`
   algorithm. The scheduler owns worker assignment (without nested OpenMP); Iai
   owns block geometry, traversal, residual layouts, and local reduction
   schedules.
3. **Level 3 — Domain-transformable Iai sender:** Preserves the structured Iai
   operation tag and descriptor so an active execution domain can transform the
   node at `connect` time into host inline/bulk execution, a device kernel
   launch (see [accelerator offload](accelerator-offload.md)), or a fused Iai
   operation.

## Fusion boundaries

Sender composition expresses dependencies, not unconditional fusion. Iai fusion
is scoped to adjacent structured Iai nodes under an Iai-aware domain (e.g.,
fusing a single-consumer `md_map` into a downstream `md_reduce` input access, or
fusing pointwise epilogues into an output store) only when index spaces and
mappings are compatible, aliasing does not require materialization, numerical
and exception contracts hold, and the fused register/cache footprint stays
within policy. Foreign senders act as valid composition partners and fusion
boundaries.

Provider adapters belong in optional targets (e.g., `iai::execution_stdexec`,
`iai::execution_beman`) so the core `iai::iai` library stays free of execution
provider dependencies.

## External references

- [P2300R10: `std::execution`](https://wg21.link/P2300R10)
- [NVIDIA stdexec](https://nvidia.github.io/stdexec/) and
  [domain customization guide](https://nvidia.github.io/stdexec/developer/)
- [beman::execution](https://github.com/bemanproject/execution)
