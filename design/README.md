# Design documentation

Living architecture, computational model, RFCs, and internal implementation
notes for `layout_tiled` and `iai`, mirroring `include/`. User-facing API
guides live in [`docs/src/`](../docs/src/README.md); benchmark and assembly reports
live in [`benchmarks/reports/`](../benchmarks/reports/README.md).

## `layout_tiled` (`include/layout_tiled/`)

- [Indexing codegen and compile-time optimizations](layout-tiled/indexing-codegen.md):
  division-free indexing codegen (`#18`/`!22`), preprocessed-size impact, and
  AArch64 inner-loop analysis.

## `iai` (`include/iai/`)

### Core model and architecture

- [Computational model](iai/computational_model.md): conceptual backbone uniting
  data locality, operand bindings/projections, work distribution, YASK folding
  as physical tiling, and future `std::execution` sender/receiver integration.
- [Architecture and canonical vocabulary](iai/architecture.md): realization of
  the computational model in C++, unified component terminology, lowering,
  contracts, and invariants.
- [Composable execution](iai/execution.md): proposed sender/receiver integration.
- [Accelerator offload](iai/accelerator-offload.md): future GPU/device backend
  architecture and execution boundaries.

### Components

| Component | Documents | Scope |
| --- | --- | --- |
| `md_reduce` | [strategy.md](iai/md-reduce/strategy.md), [cache-budgets.md](iai/md-reduce/cache-budgets.md) | Axis graph, tiled views, staged/blocked/complete fragment executors, internal cache policies |
| `stencil` | [execution.md](iai/stencil/execution.md), [value-returning-optimizations.md](iai/stencil/value-returning-optimizations.md), [api-proposal.md](iai/stencil/api-proposal.md) | Single-step partition, address recipes, fringe/microtile internals, value-returning backend optimizations, and API ergonomics/multi-step proposals |
| `md_map` / `md_copy` | [exploration.md](iai/md-map/exploration.md) | Pointwise/broadcast mapping and layout-aware copy design rationale (implemented; see [`docs/src/api/md-map.md`](../docs/src/api/md-map.md)) |
| `tuning` | [engine.md](iai/tuning/engine.md) | Compile-time storage recommendations (implemented for exact-shape reductions) and proposed calibration/tuning engine |

## Maintaining these notes

- Keep `docs/src/` for current public API contracts and usage guides.
- Keep `design/` for durable architecture, model, RFC, and internal design
  notes; avoid committing ephemeral session plans or intermediate debugging
  logs.
- Put benchmark and performance studies in `benchmarks/reports/` and link them
  from [`benchmarks/reports/README.md`](../benchmarks/reports/README.md).
- Proposals and future-work sections describe intended designs, not implemented
  public APIs; verify current behavior against `include/`, `tests/`, and
  `docs/src/`.
