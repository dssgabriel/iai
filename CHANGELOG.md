# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking (`iai::stencil`):** Aligned `iai::stencil` with `iai::md_map`'s non-mutating, binding-only interface:
  - Output and input operands must be passed as bindings (`iai::out<Axes...>(dst)` or `iai::inout<Axes...>(dst)` with `iai::in<Axes...>(src)`), with strictly disjoint storage.
  - Callables must be pure and value-returning (`fn(neighbors) -> value` for `iai::out`, `fn(current_out, neighbors) -> value` for `iai::inout`); `void`-returning mutating callables and 2-argument `iai::out(view, identity)` are statically rejected, and `iai::out` no longer requires a default-constructible output value type.

### Removed

- **Breaking (`iai::stencil`):** Removed the `iai::md_stencil` alias overloads and the raw `std::mdspan` overloads of `iai::stencil`.

## [0.1.0] - 2026-12-09

### Added

- **Physical tiled `std::mdspan` layouts (`layout_tiled`)**:
  - Rank-generic tiled layout mappings (`layout_rtr`, `layout_rtl`, `layout_ltr`, `layout_ltl`) built on `basic_tiled_mapping`, usable standalone or alongside standard `std::mdspan` layouts.
  - Full `std::submdspan` slicing support via piecewise-affine `layout_tiled_strided`.
- **Declarative, locality-aware execution (`iai`)**:
  - Named axis projections and operand bindings (`iai::in`, `iai::out`, `iai::inout`).
  - Layout-aware multidimensional primitives over caller-owned `std::mdspan` views: pointwise mapping (`iai::md_map`), layout-converting copy (`iai::md_copy`), projected reductions (`iai::md_reduce`), and N-dimensional stencils (`iai::stencil`) with built-in (`cross`, `star`, `box`) and custom neighborhoods.
  - Experimental compile-time storage tuning (`iai::tuning`) for analytical layout and tile-shape recommendations.
- **Build, testing, and documentation**:
  - Header-only CMake targets (`layout_tiled::layout_tiled`, `iai::iai`, `iai::tuning`) supporting standard C++26 `<mdspan>` and Kokkos `mdspan`, with CMake workflow presets (`CMakePresets.json`).
  - GoogleTest test suite (including CTest-backed documentation examples) and microbenchmark suite (`gemm`, `gemv`, `tensor_contraction`, `md_copy`, `md_map`, `stencil_2d`, `stencil_3d`).
  - Published documentation site at [dssgabriel.github.io/iai](https://dssgabriel.github.io/iai/) covering the programming model, API reference, tutorials, and design RFCs.

[Unreleased]: https://github.com/dssgabriel/iai/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/dssgabriel/iai/releases/tag/v0.1.0
