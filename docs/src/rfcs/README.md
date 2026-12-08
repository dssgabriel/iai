# Design and RFCs

This section collects Iai's architecture specification, active RFCs tracked via GitHub issues, and archived design notes.
Use the [Programming model](../model/motivation.md) for a reader-friendly introduction and the [API reference](../api/index.md) for shipped interfaces and contracts.

## Architecture specification

- [Architecture specification](../../../design/iai/architecture.md) — model-to-realization map, canonical C++ vocabulary, and invariants.

## Active RFCs

- [RFC 28 — Accelerator offload](../../../design/iai/accelerator-offload.md) ([issue #28](https://github.com/dssgabriel/iai/issues/28)) — proposed GPU execution backend and architectural boundaries.
- [RFC 29 — Composable execution](../../../design/iai/execution.md) ([issue #29](https://github.com/dssgabriel/iai/issues/29)) — proposed C++26 `std::execution` sender/receiver integration.
- [RFC 53 — Stencil ergonomics and multi-step execution](../../../design/iai/stencil/api-proposal.md) ([issue #53](https://github.com/dssgabriel/iai/issues/53)) — neighborhood shortcuts (implemented) and proposed multi-step stencil execution.
- [RFC 54 — Tuning engine](../../../design/iai/tuning/engine.md) ([issue #54](https://github.com/dssgabriel/iai/issues/54)) — compile-time storage recommendations (initial query implemented; related: [issue #24](https://github.com/dssgabriel/iai/issues/24)).

## Archived design notes

- [RFC 30 — Pointwise operations and `md_map`](../../../design/iai/md-map/exploration.md) ([issue #30](https://github.com/dssgabriel/iai/issues/30), closed) — initial exploration for [`iai::md_map`](../api/md-map.md#iaimd_map), [`iai::md_copy`](../api/md-map.md#iaimd_copy), and 1-argument [`iai::out`](../api/axes-bindings.md) (now shipped).
