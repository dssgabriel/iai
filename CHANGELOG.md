# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Configure host stencil work-block cache budgets through `IAI_PLC_BUDGET` and `IAI_SLC_BUDGET`.

### Changed

- **Breaking (packaging)** Iai requires CMake 4.5 and installs only CPS package metadata.
  Replace `find_package(layout-tiled CONFIG REQUIRED)` with `find_package(iai CONFIG REQUIRED)`
  for execution or tuning, or `find_package(layout_tiled CONFIG REQUIRED)` for layouts alone.
  The three public target names are unchanged.
- **Breaking (`iai::stencil`):** Pass disjoint views as `iai::out<Axes...>(dst)` and `iai::in<Axes...>(src)`.
  The pure updater takes `fn(neighbors)` and returns a value assignable to the destination reference.
  This replaces the raw-view, initialized-output, and mutating call forms and removes the `iai::md_stencil` alias.
- **Stencil execution:** Partition affine work into balanced slabs, favor contiguous rows within each slab, and expose disjoint storage to the affine SIMD kernel.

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
